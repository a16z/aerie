//! Standalone Falcon PCS verification over the four manifest groups.

use std::sync::Arc;

use akita_config::{proof_optimized::fp64::DenseBounded, CommitmentConfig, TrustedScheduleCatalog};
use akita_error::AkitaError;
use akita_params::zk::{
    AdmittedZkSchedule, AkitaZkConfig, AkitaZkL2Input, AkitaZkL2Plan, ResidualGeometry,
    DEFAULT_BOX_CAP_FAILURE_BITS, DEFAULT_CHALLENGE_OP_NORM, DEFAULT_PROJECTION_HONEST_ABORT_BITS,
    DEFAULT_WEAK_OPENING_FACTOR,
};
use akita_params::{
    BasisMode, ChunkedWitnessCfg, GroupCommitPhaseParams, OpeningScheduleSelection,
    PolynomialGroupLayout,
};
use akita_types::{
    AkitaVerifierSetup, Commitment, CommittedGroup, GroupBatchStatement, OpeningClaims,
    PolynomialGroupClaims, RingVec,
};
use akita_verifier::{AkitaVerifier, SetupMode};
use akita_zk_common::{
    AkitaCompletionCommitment, AkitaCompletionProof, AkitaZkProfile, AkitaZkSetup,
    CompletionFp64Aux2, CompletionFp64Z26, PadCommitmentParams, Q64Ext2Profile, SigmaParams,
    StandaloneZkOpeningProof, TwoLevelBinaryCompression, CHALLENGE_RING_DIM, PAD_DIGITS_PER_SCALAR,
};
use akita_zk_verifier::{verify_standalone_zk_opening, AkitaCompletionVerifier};
use jolt_field::{CanonicalEncoding, ExtField, Ring, Zero};
use jolt_zk::masking::{AffineRow, CommittedPadsView, OperandShapeDomain, PadIndex, PadLayout};

use crate::protocol::manifest::{CommitmentManifest, GROUP_COUNT};
use crate::protocol::zero_extension::pcs_length;
use crate::protocol::FalconDegree;
use crate::substrate::{BaseField, OpeningField};
use crate::AggregationError as Error;

pub const CHUNKING: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();
const ALPHA: u32 = 13;
const RESIDUAL_DIM: usize = 128;
const RESPONSE_DIGITS: u32 = 7;
const CLAIMS: usize = 9;

pub type FalconZkProof = StandaloneZkOpeningProof<
    BaseField,
    AkitaCompletionCommitment,
    AkitaCompletionProof,
    OpeningField,
>;
pub type FalconZkCommitments = [CommittedGroup<BaseField>; GROUP_COUNT];
pub type FalconZkPoints = [Vec<OpeningField>; GROUP_COUNT];
pub type FalconZkCompletionVerifier = AkitaCompletionVerifier<CompletionFp64Aux2>;

/// Hiding versions of the signed Falcon source contracts, using Lane A's
/// `DenseBounded` search policy.
#[derive(Clone, Copy, Debug)]
pub struct FalconZkSource<const WIDTH: u32>;

impl<const WIDTH: u32> CommitmentConfig for FalconZkSource<WIDTH> {
    type Field = BaseField;
    type ExtField = OpeningField;
    const IS_ZK: bool = true;
    const RING_DIMENSION_SCHEDULE: akita_config::RingDimensionSchedule =
        DenseBounded::RING_DIMENSION_SCHEDULE;

    fn schedule_family_name() -> &'static str {
        "aerie_falcon_q64_ext2"
    }

    fn decomposition() -> akita_params::DecompositionParams {
        akita_params::DecompositionParams {
            log_commit_bound: WIDTH,
            ..DenseBounded::decomposition()
        }
    }

    fn ring_challenge_config(
        d: usize,
    ) -> Result<akita_challenges::SparseChallengeConfig, AkitaError> {
        DenseBounded::ring_challenge_config(d)
    }

    fn sis_modulus_profile() -> akita_params::SisModulusProfileId {
        Q64Ext2Profile::MODULUS_PROFILE
    }

    fn opening_basis_range() -> (u32, u32) {
        DenseBounded::opening_basis_range()
    }

    fn inner_basis_range() -> (u32, u32) {
        DenseBounded::inner_basis_range()
    }

    fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
        DenseBounded::committed_source_class()
    }
}

#[doc(hidden)]
pub use aerie_pcs_config::aggregate_zk_catalog;

pub type MainSource = FalconZkSource<14>;
pub type BudgetSource = FalconZkSource<4>;

/// Certified opening parameters for the supported standalone PCS shapes.
pub fn opening_config(degree: FalconDegree, records: usize) -> Result<AkitaZkConfig, AkitaError> {
    let cut = match (degree, records) {
        (FalconDegree::Falcon512, 16 | 256 | 1024) | (FalconDegree::Falcon1024, 16) => 3,
        (FalconDegree::Falcon512, 4096) | (FalconDegree::Falcon1024, 1024) => 4,
        (FalconDegree::Falcon512, 32768) | (FalconDegree::Falcon1024, 65536) => 5,
        (FalconDegree::Falcon512, 65536) => 6,
        _ => {
            return Err(AkitaError::UnsupportedSchedule(
                "unsupported Falcon ZK PCS batch".into(),
            ))
        }
    };
    AkitaZkConfig::new(cut, RESPONSE_DIGITS, ALPHA, RESIDUAL_DIM)
}

/// Opening geometry for the five-group aggregate, including intermediate
/// padded shapes between the standalone benchmark points.
#[doc(hidden)]
pub fn aggregate_opening_config(
    degree: FalconDegree,
    records: usize,
) -> Result<AkitaZkConfig, AkitaError> {
    let cut = match (degree, records) {
        (FalconDegree::Falcon512, 1..=1024) | (FalconDegree::Falcon1024, 1..=256) => 3,
        (FalconDegree::Falcon512, 1025..=4096) | (FalconDegree::Falcon1024, 257..=4096) => 4,
        (FalconDegree::Falcon512, 4097..=32768) | (FalconDegree::Falcon1024, 4097..=65536) => 5,
        (FalconDegree::Falcon512, 32769..=65536) => 6,
        _ => {
            return Err(AkitaError::UnsupportedSchedule(
                "unsupported Falcon ZK batch".into(),
            ))
        }
    };
    AkitaZkConfig::new(cut, RESPONSE_DIGITS, ALPHA, RESIDUAL_DIM)
}

#[must_use]
pub fn group_layouts(manifest: &CommitmentManifest) -> [PolynomialGroupLayout; GROUP_COUNT] {
    std::array::from_fn(|i| {
        let group = &manifest.groups()[i];
        PolynomialGroupLayout::new(
            pcs_length(group.logical_cells).ilog2() as usize,
            group.logical_polynomials,
        )
    })
}

/// Shape-dependent masked prefix and certified residual parameters. Catalogs
/// and setup are trusted deployment inputs. Proofs only supply opening data.
pub struct AkitaZkContext<Cfg: CommitmentConfig = BudgetSource, const GROUPS: usize = GROUP_COUNT> {
    pub verifier: AkitaVerifier<Cfg>,
    pub pad_layout: PadLayout,
    selection: OpeningScheduleSelection,
    profiles: [GroupCommitPhaseParams; GROUPS],
    geometry: ResidualGeometry,
    witness_len: usize,
    pad_params: PadCommitmentParams,
    sigma: SigmaParams,
    domain_prefix: Vec<u8>,
}

impl AkitaZkContext {
    pub fn new(
        degree: FalconDegree,
        records: usize,
        catalog: TrustedScheduleCatalog<BudgetSource>,
        setup: AkitaVerifierSetup<BaseField>,
    ) -> Result<Self, Error> {
        let manifest = CommitmentManifest::for_batch_of(degree, records)?;
        let mut domain_prefix = b"aerie/falcon/standalone-zk-pcs/v1".to_vec();
        domain_prefix.extend_from_slice(&manifest.binding_bytes());
        AkitaZkContext::new_with_layouts(
            group_layouts(&manifest),
            opening_config(degree, records)?,
            catalog,
            setup,
            domain_prefix,
            0,
            &[],
            &[],
        )
    }
}

impl<Cfg, const GROUPS: usize> AkitaZkContext<Cfg, GROUPS>
where
    Cfg: CommitmentConfig<Field = BaseField, ExtField = OpeningField>,
{
    /// Reserve the continuation's message and product operand slots before
    /// counting the masked opening.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_layouts(
        layouts: [PolynomialGroupLayout; GROUPS],
        cfg: AkitaZkConfig,
        catalog: TrustedScheduleCatalog<Cfg>,
        setup: AkitaVerifierSetup<BaseField>,
        domain_prefix: Vec<u8>,
        continuation_messages: usize,
        continuation_operands: &[PadIndex],
        opening_slots: &[usize],
    ) -> Result<Self, Error> {
        if catalog.catalog().rows().len() != 1 {
            return Err(invalid_setup("expected one Falcon ZK row").into());
        }
        let row = catalog
            .catalog()
            .rows()
            .next()
            .ok_or_else(|| invalid_setup("missing Falcon ZK row"))?;
        let schedule = row.schedule();
        if schedule.zk.map(akita_params::ZkOpeningSchedule::config) != Some(cfg)
            || !row
                .profiles()
                .precommitteds
                .iter()
                .map(|profile| profile.group)
                .chain([row.profiles().final_group.group])
                .eq(layouts)
        {
            return Err(
                invalid_setup("Falcon ZK row has incorrect group shapes or alpha/cut").into(),
            );
        }
        let geometry = ResidualGeometry::new(
            AdmittedZkSchedule::new(schedule, Cfg::committed_source_contract()?, 2)?,
            BaseField::MODULUS_BITS,
        )?;
        let witness_len = schedule.recursive_folds[cfg.cut_level() as usize - 1].output_witness_len;
        let selection = row.selection();
        let profiles: [GroupCommitPhaseParams; GROUPS] = row
            .profiles()
            .precommitteds
            .iter()
            .copied()
            .chain([row.profiles().final_group])
            .collect::<Vec<_>>()
            .try_into()
            .map_err(|_| invalid_setup("incorrect Falcon commitment profile count"))?;
        let commitments = profiles
            .iter()
            .map(|profile| -> Result<_, Error> {
                let len = profile.outer_compression_plan()?.terminal_coefficients();
                CommittedGroup::new(
                    *profile,
                    Commitment::new(RingVec::from_coeffs(vec![BaseField::zero(); len])),
                )
                .map_err(Error::backend)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let seed = setup.expanded().descriptor().setup_seed.clone();
        let verifier =
            AkitaVerifier::for_selection(setup, catalog, selection, None, SetupMode::Check)?;
        let points = layouts.map(|layout| {
            (0..layout.num_vars())
                .map(|i| {
                    OpeningField::from_base_fn(|j| BaseField::from_u64((i + 2 * j + 2) as u64))
                })
                .collect()
        });
        let compression = TwoLevelBinaryCompression::<BaseField, 64, 32, 3>::new(
            seed.seed,
            geometry.commitment_len()?,
        )?;
        let mut count = CommittedPadsView::counting();
        let claims: usize = layouts.iter().map(|layout| layout.num_polynomials()).sum();
        count.take(continuation_messages).map_err(Error::backend)?;
        let slots: Vec<_> = if opening_slots.is_empty() {
            let slots = count.take(claims).map_err(Error::backend)?;
            (slots.start..slots.start + claims).collect()
        } else {
            if opening_slots.len() != claims
                || opening_slots
                    .iter()
                    .any(|&slot| slot >= continuation_messages)
            {
                return Err(invalid_setup("invalid continuation opening slots").into());
            }
            opening_slots.to_vec()
        };
        let openings = slots
            .into_iter()
            .map(|i| AffineRow::masked(OpeningField::zero(), PadIndex(i)))
            .collect();
        let prefix = verifier.count_masked_prefix(
            &mut count,
            statement(selection, &points, &commitments)?,
            openings,
            &compression,
            BasisMode::Lagrange,
        )?;
        let mut operands = OperandShapeDomain::new(count.used());
        prefix.shape(&mut operands).map_err(Error::backend)?;
        let mut pad_layout = operands.layout().map_err(Error::backend)?;
        if continuation_operands
            .iter()
            .any(|slot| slot.0 >= continuation_messages)
        {
            return Err(
                invalid_setup("continuation operand lies outside its message slots").into(),
            );
        }
        pad_layout
            .operand_pads
            .extend_from_slice(continuation_operands);
        let (sigma, pad_params) = response_plan(&geometry, &pad_layout)?;

        Ok(Self {
            verifier,
            pad_layout,
            selection,
            profiles,
            geometry,
            witness_len,
            pad_params,
            sigma,
            domain_prefix,
        })
    }

    /// The standalone proof binds the caller's 32-byte session and the Falcon
    /// manifest. The parent protocol is responsible for deriving that session.
    #[must_use]
    pub fn domain(&self, session: &[u8; 32]) -> Vec<u8> {
        let mut domain = self.domain_prefix.clone();
        domain.extend_from_slice(session);
        domain
    }

    #[must_use]
    pub fn binding(&self) -> &[u8; 32] {
        self.selection.row_digest.as_bytes()
    }

    pub fn statement<'a>(
        &self,
        points: &'a [Vec<OpeningField>; GROUPS],
        commitments: &'a [CommittedGroup<BaseField>; GROUPS],
    ) -> Result<GroupBatchStatement<'a, OpeningField, BaseField>, AkitaError> {
        self.check_commitments(commitments)?;
        statement(self.selection, points, commitments)
    }

    pub(super) fn check_commitments(
        &self,
        commitments: &[CommittedGroup<BaseField>; GROUPS],
    ) -> Result<(), AkitaError> {
        if commitments
            .iter()
            .map(CommittedGroup::profile)
            .eq(&self.profiles)
        {
            Ok(())
        } else {
            Err(AkitaError::InvalidProof)
        }
    }

    pub fn tail<Pcs>(
        &self,
        completion: Pcs,
    ) -> Result<AkitaZkSetup<Q64Ext2Profile, Pcs>, AkitaError> {
        AkitaZkSetup::<Q64Ext2Profile, Pcs>::new_verifier_only(
            self.verifier
                .setup()
                .expanded()
                .descriptor()
                .setup_seed
                .clone(),
            self.pad_params,
            &self.pad_layout,
            Some((self.geometry.clone(), self.witness_len)),
            self.sigma.clone(),
            completion,
        )
    }
}

/// Reusable verifier of the standalone proof. The typed proof carries masked
/// evaluations; the API takes the public points and commitments.
pub struct FalconZkVerifier {
    context: Arc<AkitaZkContext>,
    tail: AkitaZkSetup<Q64Ext2Profile, FalconZkCompletionVerifier>,
}

impl FalconZkVerifier {
    pub fn new(
        context: Arc<AkitaZkContext>,
        completion: FalconZkCompletionVerifier,
    ) -> Result<Self, AkitaError> {
        let tail = context.tail(completion)?;
        Ok(Self { context, tail })
    }

    pub fn verify(
        &self,
        session: &[u8; 32],
        points: &FalconZkPoints,
        commitments: &FalconZkCommitments,
        proof: &FalconZkProof,
    ) -> Result<(), Error> {
        let statement = self.context.statement(points, commitments)?;
        verify_standalone_zk_opening(
            &self.context.domain(session),
            &self.context.verifier,
            statement,
            CLAIMS,
            &self.context.pad_layout,
            &self.tail,
            proof,
            BasisMode::Lagrange,
        )
        .map_err(Error::backend)
    }
}

fn statement<'a>(
    selection: OpeningScheduleSelection,
    points: &'a [Vec<OpeningField>],
    commitments: &'a [CommittedGroup<BaseField>],
) -> Result<GroupBatchStatement<'a, OpeningField, BaseField>, AkitaError> {
    let groups = points
        .iter()
        .zip(commitments)
        .map(|(point, cm)| {
            PolynomialGroupClaims::new(
                point.clone(),
                vec![OpeningField::zero(); cm.profile().group.num_polynomials()],
                cm,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    GroupBatchStatement::new(selection, OpeningClaims::from_groups(groups)?)
}

fn invalid_setup(message: &str) -> AkitaError {
    AkitaError::InvalidSetup(message.into())
}

fn response_plan(
    geometry: &ResidualGeometry,
    pads: &PadLayout,
) -> Result<(SigmaParams, PadCommitmentParams), AkitaError> {
    let profile = &geometry.profile;
    let d = geometry.config.residual_ring_dimension();
    let a = profile.inner.matrix.output_rank();
    let b = profile.outer.matrix.output_rank();
    let block_cells = profile.inner.matrix.input_width() * d;
    let modulus = Q64Ext2Profile::MODULUS_PROFILE;
    let ext = Q64Ext2Profile::EXT_DEGREE;
    let pad_shape = PadCommitmentParams::new(modulus, d, ext, pads)?;
    let pad_cells = (pad_shape.pad_ring_cols + pad_shape.mask_g_ring_cols) * d;
    let mut input = AkitaZkL2Input {
        modulus,
        claim_extension_degree: ext,
        rej1_alpha: geometry.config.rej1_alpha(),
        ring_dimension: Some(d),
        residual_witness_priv_len: profile.blocks.live_blocks * block_cells,
        residual_witness_pub_len: 0,
        residual_witness_abs_bound: 1 << (geometry.witness_log_basis - 1),
        residual_block_count: profile.blocks.live_blocks,
        residual_block_cells: block_cells,
        residual_pub_block_count: 0,
        min_inner_rows: a * d,
        outer_slices: 1,
        outer_digits: profile.outer.digits.num_digits,
        outer_digit_abs_bound: 1 << (profile.outer.digits.log_basis - 1),
        pad_cells,
        const_ops_cells: pad_shape.const_op_ring_cols * d,
        const_ops_l2_sq: (pads.operand_pads.len() * PAD_DIGITS_PER_SCALAR * CHALLENGE_RING_DIM)
            as u128,
        challenge_op_norm: DEFAULT_CHALLENGE_OP_NORM,
        weak_opening_factor: DEFAULT_WEAK_OPENING_FACTOR,
        projection_honest_abort_bits: DEFAULT_PROJECTION_HONEST_ABORT_BITS,
        box_cap_failure_bits: DEFAULT_BOX_CAP_FAILURE_BITS,
    };
    let initial = AkitaZkL2Plan::select(&input)?;
    // Charge any extra salt in the admitted anchor as pad digits.
    input.pad_cells += profile
        .randomness_columns
        .saturating_sub(initial.anchor_salt_columns)
        * d;
    let plan = AkitaZkL2Plan::select(&input)?;
    if plan.rank_a > a
        || plan.rank_b > b
        || plan.anchor_salt_columns * d + input.pad_cells
            < profile.randomness_columns * d + pad_cells
    {
        return Err(invalid_setup(
            "Falcon ZK anchor exceeds the certified response geometry",
        ));
    }
    let sigma = SigmaParams::from_l2_plan(&plan, f64::from(ALPHA))?;
    let (lower, upper) = CompletionFp64Z26::committed_source_contract()?.declared_bounds();
    let cap = u128::from(sigma.l_box);
    if lower.is_none_or(|bound| bound < cap) || upper.is_none_or(|bound| bound < cap) {
        return Err(invalid_setup(
            "Falcon ZK response exceeds the completion source bounds",
        ));
    }
    Ok((sigma, PadCommitmentParams::from_l2_plan(&plan, pads)?))
}
