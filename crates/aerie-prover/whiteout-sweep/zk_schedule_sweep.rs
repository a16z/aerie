//! Offline Falcon-512 Whiteout cut and tail feasibility measurements.

use aerie_falcon::protocol::{
    manifest::{CommitmentManifest, PcsFamily},
    zero_extension::pcs_length,
    FalconDegree,
};
use aerie_falcon::substrate::{BaseField, OpeningField};
use aerie_pcs_config::configs::{Fp64SignedWidth14, Fp64SignedWidth4};
use akita_config::CommitmentConfig as ClearCommitmentConfig;
use akita_whiteout_config::{
    policy_of, proof_optimized::fp64::Dense, CommitmentConfig, TrustedScheduleCatalog,
};
use akita_whiteout_error::AkitaError;
use akita_whiteout_params::{
    sis::{sis_role_dimension_supported, CommittedSourceContract, SisMatrixRole},
    zk::{
        AdmittedZkSchedule, AkitaZkConfig, AkitaZkL2Input, AkitaZkL2Plan, ResidualGeometry,
        ZkOpeningSchedule, DEFAULT_BOX_CAP_FAILURE_BITS, DEFAULT_CHALLENGE_OP_NORM,
        DEFAULT_PROJECTION_HONEST_ABORT_BITS, DEFAULT_WEAK_OPENING_FACTOR,
    },
    BasisMode, ChunkedWitnessCfg, CommittedGroupBatchProfile, FoldSchedule, PolynomialGroupLayout,
    ScheduleLookupKey, SisModulusProfileId,
};
use akita_whiteout_pcs::AkitaCommitmentScheme;
use akita_whiteout_planner::find_zk_schedule;
use akita_whiteout_types::{
    Commitment, CommittedGroup, GroupBatchStatement, OpeningClaims, PolynomialGroupClaims, RingVec,
};
use akita_zk_common::{
    AkitaZkSetup, CompletionFp64Z26, PadCommitmentParams, Q64Ext2Profile, SigmaParams,
    TwoLevelBinaryCompression,
};
use jolt_field::{CanonicalEncoding, ExtField, Ring, Zero};
use jolt_zk::masking::{AffineRow, CommittedPadsView, OperandShapeDomain, PadIndex, PadLayout};
use rayon::prelude::*;
use std::time::Instant;

// These presets use the clear families' source bounds and the same Dense
// ring policy through the separate, Keccak-enabled Akita dependency graph.
macro_rules! hiding_preset {
    ($name:ident, $clear:ty) => {
        #[derive(Clone, Copy, Debug)]
        struct $name;

        impl CommitmentConfig for $name {
            type Field = BaseField;
            type ExtField = OpeningField;

            const IS_ZK: bool = true;
            const RING_DIMENSION_SCHEDULE: akita_whiteout_config::RingDimensionSchedule =
                Dense::RING_DIMENSION_SCHEDULE;

            fn schedule_family_name() -> &'static str {
                stringify!($name)
            }

            fn decomposition() -> akita_whiteout_params::DecompositionParams {
                let clear = <$clear as ClearCommitmentConfig>::decomposition();
                akita_whiteout_params::DecompositionParams {
                    log_basis: clear.log_basis,
                    log_commit_bound: clear.log_commit_bound,
                    log_open_bound: clear.log_open_bound,
                }
            }

            fn ring_challenge_config(
                d: usize,
            ) -> Result<akita_whiteout_challenges::SparseChallengeConfig, AkitaError> {
                Dense::ring_challenge_config(d)
            }

            fn sis_modulus_profile() -> SisModulusProfileId {
                SisModulusProfileId::Q64Offset59
            }

            fn opening_basis_range() -> (u32, u32) {
                <$clear as ClearCommitmentConfig>::opening_basis_range()
            }

            fn inner_basis_range() -> (u32, u32) {
                <$clear as ClearCommitmentConfig>::inner_basis_range()
            }

            fn committed_source_class() -> akita_whiteout_params::sis::CommittedSourceClass {
                akita_whiteout_params::sis::CommittedSourceClass::BalancedSignedDigit
            }
        }
    };
}

hiding_preset!(Fp64ZkWidth14, Fp64SignedWidth14);
hiding_preset!(Fp64ZkWidth4, Fp64SignedWidth4);

const CHUNKING: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();

fn plan<Cfg: CommitmentConfig>(
    key: &ScheduleLookupKey,
    precommitted: &[CommittedSourceContract],
    config: AkitaZkConfig,
) -> Result<FoldSchedule, AkitaError> {
    Ok(find_zk_schedule(
        key,
        Cfg::committed_source_contract()?,
        precommitted,
        &policy_of::<Cfg>(CHUNKING),
        Cfg::ring_challenge_config,
        ZkOpeningSchedule::from_config(config),
    )?
    .schedule)
}

fn grouped_schedule(
    records: usize,
    config: AkitaZkConfig,
) -> Result<(CommittedGroupBatchProfile, FoldSchedule), AkitaError> {
    let manifest = CommitmentManifest::for_batch_of(FalconDegree::Falcon512, records)
        .map_err(|error| AkitaError::InvalidInput(error.to_string()))?;
    let layouts: Vec<_> = manifest
        .groups()
        .iter()
        .map(|group| {
            PolynomialGroupLayout::new(
                pcs_length(group.logical_cells).ilog2() as usize,
                group.logical_polynomials,
            )
        })
        .collect();
    let producer_config = AkitaZkConfig::new(config.cut_level(), 7, 8, 256)?;
    let mut precommitteds = Vec::new();
    let mut contracts = Vec::new();
    for (descriptor, layout) in manifest.groups()[..3].iter().zip(&layouts) {
        let key = ScheduleLookupKey::single(*layout);
        let (schedule, contract) = match descriptor.family {
            PcsFamily::Width14 => (
                plan::<Fp64ZkWidth14>(&key, &[], producer_config),
                Fp64ZkWidth14::committed_source_contract()?,
            ),
            PcsFamily::Width4 => (
                plan::<Fp64ZkWidth4>(&key, &[], producer_config),
                Fp64ZkWidth4::committed_source_contract()?,
            ),
        };
        let schedule = schedule.map_err(|error| {
            AkitaError::InvalidSetup(format!("{:?} producer row: {error}", descriptor.role))
        })?;
        precommitteds.push(schedule.root.params.own_group().profile);
        contracts.push(contract);
    }
    let key = ScheduleLookupKey {
        root_accumulated_setup_prefix_len: 0,
        final_group: layouts[3],
        precommitteds,
    };
    let grouped = plan::<Fp64ZkWidth4>(&key, &contracts, config)?;
    let profiles = CommittedGroupBatchProfile {
        final_group: grouped.root.params.own_group().profile,
        precommitteds: key.precommitteds,
    };
    Ok((profiles, grouped))
}

fn count_pads(
    profiles: CommittedGroupBatchProfile,
    schedule: FoldSchedule,
    geometry: &ResidualGeometry,
) -> Result<PadLayout, AkitaError> {
    let layout = profiles.opening_layout()?;
    let key = ScheduleLookupKey {
        root_accumulated_setup_prefix_len: 0,
        final_group: profiles.final_group.group,
        precommitteds: profiles.precommitteds.clone(),
    };
    let groups = profiles
        .precommitteds
        .iter()
        .chain(std::iter::once(&profiles.final_group))
        .map(|profile| {
            let len = profile.outer_compression_plan()?.terminal_coefficients();
            CommittedGroup::new(
                *profile,
                Commitment::new(RingVec::from_coeffs(vec![BaseField::zero(); len])),
            )
            .map_err(|error| AkitaError::InvalidSetup(error.to_string()))
        })
        .collect::<Result<Vec<_>, AkitaError>>()?;
    let catalog =
        TrustedScheduleCatalog::<Fp64ZkWidth4>::try_from_rows([(profiles, schedule)], CHUNKING)?;
    let selection = catalog.resolve_key(&key)?.selection();
    let scheme = AkitaCommitmentScheme::new(catalog);
    let max_vars = groups
        .iter()
        .map(|group| group.profile().group.num_vars())
        .max()
        .unwrap();
    let polys = layout.num_total_polynomials();
    let setup = scheme.setup_prover(max_vars, polys)?;
    let verifier = scheme.verifier(scheme.setup_verifier(&setup)?)?;
    let claims = groups
        .iter()
        .map(|group| {
            let layout = group.profile().group;
            PolynomialGroupClaims::new(
                (0..layout.num_vars())
                    .map(|i| {
                        OpeningField::from_base_fn(|j| BaseField::from_u64((i + j + 2) as u64))
                    })
                    .collect::<Vec<_>>(),
                vec![OpeningField::zero(); layout.num_polynomials()],
                group,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let statement = GroupBatchStatement::new(selection, OpeningClaims::from_groups(claims)?)?;
    let mut pads = CommittedPadsView::counting();
    pads.take(polys)?;
    let openings = (0..polys)
        .map(|i| AffineRow::masked(OpeningField::zero(), PadIndex(i)))
        .collect();
    let compression = TwoLevelBinaryCompression::<BaseField, 64, 32, 3>::from_expanded(
        setup.expanded,
        geometry.commitment_len()?,
    )?;
    let prefix = verifier.count_masked_prefix(
        &mut pads,
        statement,
        openings,
        &compression,
        BasisMode::Lagrange,
    )?;
    let mut shape = OperandShapeDomain::new(pads.used());
    prefix.shape(&mut shape)?;
    Ok(shape.layout()?)
}

fn measure(
    geometry: &ResidualGeometry,
    w_k: usize,
    pads: &PadLayout,
) -> Result<String, AkitaError> {
    let d = geometry.config.residual_ring_dimension();
    let alpha = geometry.config.rej1_alpha();
    let anchor = &geometry.profile;
    let a = anchor.inner.matrix.output_rank();
    let b = anchor.outer.matrix.output_rank();
    let dimensions = PadCommitmentParams::new(SisModulusProfileId::Q64Offset59, d, 2, pads)?;
    let block_cells = anchor.inner.matrix.input_width() * d;
    let outer_digits = anchor.outer.digits.num_digits;
    let blocks = anchor.blocks.live_blocks;
    let pad_cells = (dimensions.pad_ring_cols + dimensions.mask_g_ring_cols) * d;
    let const_ops_cells = dimensions.const_op_ring_cols * d;
    let mut input = AkitaZkL2Input {
        modulus: SisModulusProfileId::Q64Offset59,
        claim_extension_degree: 2,
        rej1_alpha: alpha,
        ring_dimension: Some(d),
        residual_witness_priv_len: blocks * block_cells,
        residual_witness_pub_len: 0,
        residual_witness_abs_bound: 1 << (geometry.witness_log_basis - 1),
        residual_block_count: blocks,
        residual_block_cells: block_cells,
        residual_pub_block_count: 0,
        min_inner_rows: a * d,
        outer_slices: 1,
        outer_digits,
        outer_digit_abs_bound: 1 << (anchor.outer.digits.log_basis - 1),
        pad_cells,
        const_ops_cells,
        // Each Ext2 operand uses 32 radix-16 digits at stride 64.
        const_ops_l2_sq: pads.operand_pads.len() as u128 * 32 * 64,
        challenge_op_norm: DEFAULT_CHALLENGE_OP_NORM,
        weak_opening_factor: DEFAULT_WEAK_OPENING_FACTOR,
        projection_honest_abort_bits: DEFAULT_PROJECTION_HONEST_ABORT_BITS,
        box_cap_failure_bits: DEFAULT_BOX_CAP_FAILURE_BITS,
    };
    let t_hat = blocks * a * d * outer_digits;
    let r_a = anchor.randomness_columns * d;
    // The schedule prices B_a at the worst Q64 collision bucket. If that
    // rank is higher than the L2 minimum, include its extra radix-16 salt in
    // the bound. Charging it to pad_cells also overbounds the A_p SIS width.
    let plan = AkitaZkL2Plan::select(&input).and_then(|plan| {
        let extra_salt = r_a.saturating_sub(plan.anchor_salt_columns * d);
        if extra_salt == 0 {
            return Ok(plan);
        }
        input.pad_cells += extra_salt;
        AkitaZkL2Plan::select(&input)
    });
    let plan = match plan {
        Ok(plan) => plan,
        Err(error) => {
            return Ok(format!(
                "fail: w_k={w_k}, t_hat_a={t_hat}, r_a={r_a}, A_a={a}, B_a={b}: {error}"
            ))
        }
    };
    let pad_params = PadCommitmentParams::from_l2_plan(&plan, pads)?;
    let sp = pad_params.total_digits();
    let setup = SigmaParams::from_l2_plan(&plan, f64::from(alpha)).and_then(|sigma| {
        let max_response = CompletionFp64Z26::committed_source_contract()?
            .declared_bounds()
            .1;
        if max_response.is_none_or(|max| u128::from(sigma.l_box) > max) {
            return Err(AkitaError::InvalidSetup(
                "response exceeds CompletionFp64Z26".into(),
            ));
        }
        AkitaZkSetup::<Q64Ext2Profile, _>::new_verifier_only(
            [0x42; 32].into(),
            pad_params,
            pads,
            Some((geometry.clone(), w_k)),
            sigma,
            (),
        )
    });
    let (status, n_priv) = match setup {
        Ok(setup) => ("pass".to_owned(), setup.layout().n_priv),
        Err(error) => (
            format!("fail setup: {error}"),
            blocks * block_cells + t_hat + r_a + sp,
        ),
    };
    Ok(format!(
        "{status}: w_k={w_k}, t_hat_a={t_hat}, r_a={r_a}, s_p={sp}, N_priv={n_priv}, H_z={}, L_box={}, projection={}g {:?} radices {:?}, SIS ranks=({a},{b},{}), L2 minimum ranks=({},{},{})",
        plan.h_z_bound, plan.l_box_cap, plan.projection.groups(),
        plan.projection.widths(), plan.projection.radices(), plan.rank_p, plan.rank_a, plan.rank_b, plan.rank_p,
    ))
}

fn measure_cut(records: usize, cut: u32, d: usize) -> Result<Vec<String>, AkitaError> {
    // The residual successor requires uniform A/B/D dimensions. Akita can
    // solve the tail L2 problem at d=512, but its Q64 PCS cannot build the B
    // matrix at that dimension.
    if !sis_role_dimension_supported(
        SisMatrixRole::Outer,
        SisModulusProfileId::Q64Offset59,
        d as u32,
    ) {
        return Err(AkitaError::UnsupportedSchedule(format!(
            "Q64 PCS outer SIS role does not admit d={d}"
        )));
    }
    let (profiles, mut schedule) = grouped_schedule(records, AkitaZkConfig::new(cut, 7, 8, d)?)?;
    let source = Fp64ZkWidth4::committed_source_contract()?;
    let admitted = AdmittedZkSchedule::new(&schedule, source, 2)?;
    let geometry = ResidualGeometry::new(admitted, BaseField::MODULUS_BITS)?;
    let w_k = schedule.recursive_folds[cut as usize - 1].output_witness_len;
    let pads = count_pads(profiles, schedule.clone(), &geometry)?;

    // Akita's fold search and pad shape depend on the cut, ring dimension,
    // and response digits. Alpha only changes the bound descriptor and L2 plan.
    [8, 13, 16]
        .into_iter()
        .map(|alpha| {
            schedule.zk = Some(ZkOpeningSchedule::from_config(AkitaZkConfig::new(
                cut, 7, alpha, d,
            )?));
            let admitted = AdmittedZkSchedule::new(&schedule, source, 2)?;
            let geometry = ResidualGeometry::new(admitted, BaseField::MODULUS_BITS)?;
            measure(&geometry, w_k, &pads)
        })
        .collect()
}

#[test]
#[ignore = "offline planner sweep"]
fn falcon512_whiteout_sweep() {
    let cases: Vec<_> = [16, 64, 256, 1024, 4096]
        .into_iter()
        .flat_map(|records| {
            [2, 3, 4]
                .into_iter()
                .flat_map(move |cut| [256, 512].into_iter().map(move |d| (records, cut, d)))
        })
        .collect();
    let run = |&(records, cut, d): &(usize, u32, usize)| {
        let start = Instant::now();
        let results =
            measure_cut(records, cut, d).unwrap_or_else(|error| vec![format!("fail: {error}"); 3]);
        for (alpha, result) in [8, 13, 16].into_iter().zip(results) {
            println!(
                "{records} {cut} {d} {alpha}: {result} ({:.2?})",
                start.elapsed()
            );
        }
    };
    cases.par_iter().for_each(run);
}
