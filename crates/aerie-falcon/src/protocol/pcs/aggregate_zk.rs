//! Verification of the five-group Balanced Falcon aggregate.

use std::marker::PhantomData;
use std::sync::Arc;

use aerie_falcon_native::preprocess::PrehashedHashToPointBatch;
use aerie_falcon_statement::AggregationStatement;
use akita_config::{SetupRequirements, TrustedScheduleCatalog};
use akita_error::AkitaError;
use akita_params::zk::AkitaZkConfig;
use akita_params::{
    BasisMode, PolynomialGroupLayout, PrecommittedGroupProfiles, ScheduleLookupKey,
};
use akita_transcript::{new_verifier_channel, public_extensions, ProtocolSiteId, VerifierChannel};
use akita_types::{AkitaVerifierSetup, CommittedGroup, Stage2OracleWeights};
use akita_zk_common::{
    AkitaCompletionCommitment, AkitaCompletionProof, AkitaZkPadCommitment, AkitaZkProof,
    AkitaZkSetup, Q64Ext2Profile, ResidualCommitment,
};
use akita_zk_verifier::{
    receive_pad_commitment, residual_commitment_from_claim, AkitaZkVerifierBackend,
};
use jolt_transcript::Transcript as _;
use jolt_zk::masking::{ResidualRelation, ResidualRows as _};

use super::serialized_commitment;
use super::setup::derive_seed_only_setup;
use super::zk::{
    aggregate_opening_config, catalogs, completion_verifier, group_layouts, AkitaZkContext,
    BudgetSource, FalconZkCompletionVerifier, MainSource,
};
use crate::protocol::manifest::CommitmentManifest;
use crate::protocol::projection::balanced::{
    BalancedCores, BalancedOutputs, BalancedProfile, MASK_VARS, NONCE_BYTES,
};
use crate::protocol::projection::geometry;
use crate::protocol::public_inputs::PublicInputs;
use crate::protocol::public_records_binding::{hashed_keys, public_records_binding_from_view};
use crate::protocol::wire::{SaltFrame, SaltMode, SaltView};
use crate::protocol::zero_extension::physical_point;
use crate::protocol::zk_stages::{self, Continuation, ZkTranscript, MASK_LIMBS};
use crate::protocol::{AggregationParams, FalconDegree};
use crate::substrate::{BaseField as F, OpeningField as E};
use crate::{AggregationError, MalformedProof, StatementMismatch, UnsupportedBatch};

pub const ZK_GROUPS: usize = 5;
pub type AggregateContext = AkitaZkContext<MainSource, ZK_GROUPS>;
pub type Commitments = [CommittedGroup<F>; ZK_GROUPS];
pub type AggregateAkitaZkProof =
    AkitaZkProof<F, AkitaCompletionCommitment, AkitaCompletionProof, E>;

/// An aggregate proof with a distinct, typed ZK protocol API.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FalconAggregateZkProof {
    pub salts: SaltFrame,
    pub commitments: Commitments,
    pub nonce: [u8; NONCE_BYTES],
    pub projection: Vec<u8>,
    pub masked_aerie: Vec<E>,
    pub pad_commitment: AkitaZkPadCommitment<F>,
    pub masked_prefix: Vec<u8>,
    pub masked_auxiliary: Vec<E>,
    pub akita_zk: AggregateAkitaZkProof,
}

/// Reusable trusted verifier material for the ZK aggregate's live batch size.
pub struct FalconAggregateZkVerifier<P: AggregationParams> {
    context: Arc<AggregateContext>,
    tail: AkitaZkSetup<Q64Ext2Profile, FalconZkCompletionVerifier>,
    records: usize,
    completion_binding: [u8; 32],
    phantom: PhantomData<fn() -> P>,
}

impl<P: AggregationParams> FalconAggregateZkVerifier<P> {
    /// Derive verifier material for this live batch from the embedded catalogs.
    pub fn from_catalogs(records: usize) -> Result<Self, AggregationError> {
        let degree = P::DEGREE_ID;
        let manifest = CommitmentManifest::for_batch_of(degree, records)?;
        let layouts = layouts(&manifest);
        let cfg = aggregate_opening_config(degree, manifest.padded_records())?;
        let schedules = SourceSchedules::from_catalogs(layouts)?;
        let setup = derive_seed_only_setup(&schedules.requirements(layouts[0].num_vars())?)?;
        let context = Arc::new(aggregate_context(
            degree,
            &manifest,
            layouts,
            cfg,
            schedules.batch,
            setup,
        )?);
        let completion = completion_verifier(context.completion_dimensions()?)?;
        Self::new(context, completion, records)
    }

    #[doc(hidden)]
    pub fn new(
        context: Arc<AggregateContext>,
        completion: FalconZkCompletionVerifier,
        records: usize,
    ) -> Result<Self, AggregationError> {
        let completion_binding = completion_binding(&completion)?;
        let tail = context.tail(completion)?;
        Ok(Self {
            context,
            tail,
            records,
            completion_binding,
            phantom: PhantomData,
        })
    }
}

#[doc(hidden)]
pub struct SourceSchedules {
    pub s1: TrustedScheduleCatalog<MainSource>,
    pub slack: TrustedScheduleCatalog<MainSource>,
    pub s2: TrustedScheduleCatalog<BudgetSource>,
    pub budget: TrustedScheduleCatalog<BudgetSource>,
    pub batch: TrustedScheduleCatalog<MainSource>,
}

impl SourceSchedules {
    pub fn from_catalogs(layouts: [PolynomialGroupLayout; 5]) -> Result<Self, AkitaError> {
        let [s1, slack, s2, budget, mask] = layouts.map(ScheduleLookupKey::single);
        let wide = catalogs::width14()?;
        let narrow = catalogs::width4()?;
        let key = ScheduleLookupKey {
            precommitteds: vec![
                wide.resolve_key(&s1)?.profiles().final_group,
                wide.resolve_key(&slack)?.profiles().final_group,
                narrow.resolve_key(&s2)?.profiles().final_group,
                narrow.resolve_key(&budget)?.profiles().final_group,
            ],
            ..mask
        };
        Ok(Self {
            s1: catalogs::selected_row(wide, &s1)?,
            slack: catalogs::selected_row(wide, &slack)?,
            s2: catalogs::selected_row(narrow, &s2)?,
            budget: catalogs::selected_row(narrow, &budget)?,
            batch: catalogs::selected_row(catalogs::aggregate()?, &key)?,
        })
    }

    pub fn precommitted(
        &self,
        [s1, slack, s2, budget, mask]: [PolynomialGroupLayout; 5],
    ) -> Result<PrecommittedGroupProfiles, AkitaError> {
        let profiles = vec![
            self.s1
                .resolve_key(&ScheduleLookupKey::single(s1))?
                .profiles()
                .final_group,
            self.slack
                .resolve_key(&ScheduleLookupKey::single(slack))?
                .profiles()
                .final_group,
            self.s2
                .resolve_key(&ScheduleLookupKey::single(s2))?
                .profiles()
                .final_group,
            self.budget
                .resolve_key(&ScheduleLookupKey::single(budget))?
                .profiles()
                .final_group,
        ];
        self.batch.resolve_key(&ScheduleLookupKey {
            precommitteds: profiles.clone(),
            ..ScheduleLookupKey::single(mask)
        })?;
        PrecommittedGroupProfiles::from_profiles(profiles)
    }

    pub fn requirements(&self, max_vars: usize) -> Result<SetupRequirements<F>, AkitaError> {
        let max_polys = 9 + MASK_LIMBS;
        SetupRequirements::from_catalog(&self.batch, max_vars, max_polys)?
            .union(SetupRequirements::from_catalog(
                &self.s1, max_vars, max_polys,
            )?)?
            .union(SetupRequirements::from_catalog(
                &self.slack,
                max_vars,
                max_polys,
            )?)?
            .union(SetupRequirements::from_catalog(
                &self.s2, max_vars, max_polys,
            )?)?
            .union(SetupRequirements::from_catalog(
                &self.budget,
                max_vars,
                max_polys,
            )?)
    }
}

#[doc(hidden)]
pub fn aggregate_context(
    degree: FalconDegree,
    manifest: &CommitmentManifest,
    layouts: [PolynomialGroupLayout; 5],
    cfg: AkitaZkConfig,
    batch: TrustedScheduleCatalog<MainSource>,
    verifier: AkitaVerifierSetup<F>,
) -> Result<AggregateContext, AggregationError> {
    let (messages, operands) = zk_stages::continuation_layout(degree, manifest.padded_records());
    let mask_terminal = messages - MASK_LIMBS;
    let stage3_terminal = mask_terminal - MASK_VARS * 2 - 9;
    let openings: Vec<_> = (stage3_terminal..stage3_terminal + 9)
        .chain(mask_terminal..messages)
        .collect();
    AggregateContext::new_with_layouts(
        layouts,
        cfg,
        batch,
        verifier,
        b"aerie/falcon/zk/v1/grouped-pcs".to_vec(),
        messages,
        &operands,
        &openings,
    )
}

#[doc(hidden)]
#[must_use]
pub fn layouts(manifest: &CommitmentManifest) -> [PolynomialGroupLayout; ZK_GROUPS] {
    let [s1, slack, s2, budget] = group_layouts(manifest);
    [
        s1,
        slack,
        s2,
        budget,
        PolynomialGroupLayout::new(MASK_VARS, MASK_LIMBS),
    ]
}

#[doc(hidden)]
#[must_use]
pub fn points(
    manifest: &CommitmentManifest,
    logn: usize,
    stage3: &[E],
    mask: &[E],
) -> [Vec<E>; ZK_GROUPS] {
    let groups = manifest.groups();
    [
        physical_point(stage3, groups[0].logical_cells),
        physical_point(&stage3[logn - 2..], groups[1].logical_cells),
        physical_point(stage3, groups[2].logical_cells),
        physical_point(&stage3[logn..], groups[3].logical_cells),
        mask.to_vec(),
    ]
}

#[doc(hidden)]
pub fn completion_binding(
    completion: &FalconZkCompletionVerifier,
) -> Result<[u8; 32], AggregationError> {
    let verifier = completion.verifier();
    let mut transcript = ZkTranscript::new();
    let seed = &verifier.setup().expanded().descriptor().setup_seed;
    transcript.bind(
        "completion-seed",
        &akita_types::setup_seed_digest(seed).map_err(AggregationError::backend)?,
    );
    transcript.bind(
        "completion-catalog",
        &verifier.schedules().catalog().catalog_digest(),
    );
    for row in verifier.admitted_rows() {
        transcript.bind("completion-row", row.as_bytes());
    }
    Ok(transcript.squeeze("completion-setup"))
}

#[doc(hidden)]
pub fn checkpoint(
    manifest: &CommitmentManifest,
    context: &AggregateContext,
    profile: BalancedProfile,
    completion_binding: &[u8; 32],
    binding: &[u8],
    mode: SaltMode,
    roots: &[CommittedGroup<F>],
) -> Result<ZkTranscript, AggregationError> {
    let mut transcript = ZkTranscript::new();
    transcript.bind("manifest", &manifest.binding_bytes());
    transcript.bind("balanced", &profile.binding_bytes());
    transcript.bind(
        "mask-shape",
        &[
            MASK_VARS as u8,
            MASK_LIMBS as u8,
            zk_stages::LIMB_BITS as u8,
        ],
    );
    let seed = &context.verifier.setup().expanded().descriptor().setup_seed;
    transcript.bind(
        "grouped-setup",
        &akita_types::setup_seed_digest(seed).map_err(AggregationError::backend)?,
    );
    transcript.bind("grouped-schedule", context.binding());
    transcript.bind("completion-setup", completion_binding);
    transcript.bind("salt-mode", &[mode as u8]);
    transcript.bind("records", binding);
    for commitment in roots {
        transcript.bind(
            "witness-commitment",
            &serialized_commitment(commitment.commitment())?,
        );
    }
    Ok(transcript)
}

#[doc(hidden)]
pub fn projection_seed(
    transcript: &mut ZkTranscript,
    nonce: &[u8; NONCE_BYTES],
    mask: &CommittedGroup<F>,
) -> Result<[u8; NONCE_BYTES], AggregationError> {
    transcript.bind("projection-nonce", nonce);
    transcript.bind(
        "mask-commitment",
        &serialized_commitment(mask.commitment())?,
    );
    Ok(transcript.squeeze("projection-seed"))
}

/// Verify a typed Balanced aggregate from public keys, messages, and salts.
pub fn verify_aggregate_zk<P: AggregationParams>(
    setup: &FalconAggregateZkVerifier<P>,
    statement: &AggregationStatement<P>,
    proof: &FalconAggregateZkProof,
) -> Result<(), AggregationError> {
    verify_aggregate_zk_impl::<P, false>(setup, statement, proof).map(|_| ())
}

/// Wall time in each part of aggregate verification, in nanoseconds.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct AggregateZkVerifyMetrics {
    pub aerie: u128,
    pub masked_prefix: u128,
    pub residual_and_completion: u128,
}

#[doc(hidden)]
pub fn verify_aggregate_zk_measured<P: AggregationParams>(
    setup: &FalconAggregateZkVerifier<P>,
    statement: &AggregationStatement<P>,
    proof: &FalconAggregateZkProof,
) -> Result<AggregateZkVerifyMetrics, AggregationError> {
    verify_aggregate_zk_impl::<P, true>(setup, statement, proof)
}

fn verify_aggregate_zk_impl<P: AggregationParams, const MEASURE: bool>(
    setup: &FalconAggregateZkVerifier<P>,
    statement: &AggregationStatement<P>,
    proof: &FalconAggregateZkProof,
) -> Result<AggregateZkVerifyMetrics, AggregationError> {
    let start = MEASURE.then(std::time::Instant::now);
    let records = statement.len();
    if records != setup.records {
        return Err(UnsupportedBatch::SetupSize {
            expected: setup.records,
            actual: records,
        }
        .into());
    }
    let degree = P::DEGREE_ID;
    let manifest = CommitmentManifest::for_batch_of(degree, records)?;
    let geometry = geometry(degree, manifest.padded_records(), records)?;
    setup
        .context
        .check_commitments(&proof.commitments)
        .map_err(|_| MalformedProof::CommitmentShape)?;
    let (messages, _) = zk_stages::continuation_layout(degree, geometry.records);
    if proof.masked_aerie.len() != messages {
        return Err(MalformedProof::StageShape.into());
    }
    let profile = BalancedProfile::new(degree, geometry.records)?;
    let mut reader = proof.projection.as_slice();
    let output = BalancedOutputs::decode(&mut reader, profile)?;
    if !reader.is_empty() {
        return Err(MalformedProof::TrailingBytes.into());
    }
    let keys = hashed_keys(statement.public_keys());
    let salts = proof.salts.view();
    let binding = public_records_binding_from_view(&keys, salts, statement.messages())?;
    let targets = match salts {
        SaltView::Common(salt) => {
            PrehashedHashToPointBatch::new_common(&keys, salt, statement.messages())
        }
        SaltView::PerRecord(salts) => {
            PrehashedHashToPointBatch::new(&keys, salts, statement.messages())
        }
    }
    .map_err(|_| StatementMismatch::PublicInputShape)?;
    let public = PublicInputs {
        degree,
        records,
        salt_mode: salts.mode(),
        public_records: &binding,
        h: P::ring_keys(statement.public_keys()),
        t: crate::protocol::ring::PublicTargets::SourceBound(targets),
    };
    let mut transcript = checkpoint(
        &manifest,
        &setup.context,
        profile,
        &setup.completion_binding,
        &binding,
        salts.mode(),
        &proof.commitments[..4],
    )?;
    let seed = projection_seed(&mut transcript, &proof.nonce, &proof.commitments[4])?;
    transcript.bind("projection-output", &proof.projection);
    let domain = setup.context.domain(&transcript.squeeze("opening-prefix"));
    transcript.bind("pad-commitment", &pad_bytes(&proof.pad_commitment));
    let cores = BalancedCores::derive(&seed, &geometry, records, profile);
    let continuation = zk_stages::replay(
        transcript,
        &geometry,
        profile,
        &cores,
        &output,
        &public,
        &setup.context.pad_layout,
        &proof.masked_aerie,
    )?;
    let aerie = start.map_or(0, |start| start.elapsed().as_nanos());
    let start = MEASURE.then(std::time::Instant::now);
    let mut verifier = new_verifier_channel(&domain, &proof.masked_prefix);
    let (relation, residual) = lower_opening(
        &setup.context,
        &setup.tail,
        &manifest,
        &proof.commitments,
        &proof.pad_commitment,
        &proof.masked_auxiliary,
        continuation,
        proof.masked_aerie.len(),
        &mut verifier,
        &[],
    )?;
    let masked_prefix = start.map_or(0, |start| start.elapsed().as_nanos());
    let start = MEASURE.then(std::time::Instant::now);
    AkitaZkVerifierBackend::<Q64Ext2Profile, _>::verify_residual_inner(
        &setup.tail,
        &relation,
        &setup.context.pad_layout,
        &proof.pad_commitment.payload,
        Some(&residual),
        &proof.akita_zk,
        &mut verifier,
    )
    .map_err(AggregationError::backend)?;
    verifier
        .check_eof()
        .map_err(|_| MalformedProof::TrailingBytes)?;
    Ok(AggregateZkVerifyMetrics {
        aerie,
        masked_prefix,
        residual_and_completion: start.map_or(0, |start| start.elapsed().as_nanos()),
    })
}

#[doc(hidden)]
#[must_use]
pub fn pad_bytes(pads: &AkitaZkPadCommitment<F>) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(pads.run_salt.len() + 8 * pads.payload.len());
    bytes.extend_from_slice(&pads.run_salt);
    for value in &pads.payload {
        bytes.extend_from_slice(&value.to_canonical_u64().to_le_bytes());
    }
    bytes
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn lower_opening<Pcs>(
    context: &AggregateContext,
    tail: &AkitaZkSetup<Q64Ext2Profile, Pcs>,
    manifest: &CommitmentManifest,
    commitments: &Commitments,
    pad_commitment: &AkitaZkPadCommitment<F>,
    auxiliary: &[E],
    mut continuation: Continuation,
    message_count: usize,
    transcript: &mut VerifierChannel<'_>,
    proved_stage2: &[Stage2OracleWeights<E>],
) -> Result<(ResidualRelation<E>, ResidualCommitment<F, E>), AggregationError> {
    let layout = &context.pad_layout;
    let mut pads =
        receive_pad_commitment(tail.pad_setup(), layout, pad_commitment.clone(), transcript)
            .map_err(AggregationError::backend)?;
    pads.take(message_count)
        .map_err(AggregationError::backend)?;
    transcript.append_bytes(&continuation.session);
    let logn = (manifest.groups()[0].logical_cells / manifest.padded_records()).ilog2() as usize;
    let points = points(
        manifest,
        logn,
        &continuation.stage3_point,
        &continuation.mask_point,
    );
    let statement = context.statement(&points, commitments)?;
    let residual_setup = tail
        .residual_setup()
        .ok_or_else(|| AggregationError::internal("missing aggregate residual setup"))?;
    // Only the local prover supplies weights. An empty slice checks Stage 2 from setup.
    let prefix = context.verifier.lower_proved_masked_prefix(
        transcript,
        &mut pads,
        statement,
        continuation.opening_claims,
        residual_setup.u_res_compression(),
        BasisMode::Lagrange,
        proved_stage2,
    )?;
    let slots = pads
        .take(auxiliary.len())
        .map_err(AggregationError::backend)?;
    public_extensions::<F, E, _>(transcript, ProtocolSiteId::default(), auxiliary)?;
    pads.finish().map_err(AggregationError::backend)?;
    prefix
        .rows(auxiliary, slots)
        .append_rows(&mut continuation.relation)
        .map_err(AggregationError::backend)?;
    Ok((
        continuation.relation,
        residual_commitment_from_claim(prefix.residual_claim()),
    ))
}
