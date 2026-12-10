//! Verification of the five-group Balanced Falcon aggregate.

use std::marker::PhantomData;
use std::sync::Arc;

use aerie_falcon_native::preprocess::PrehashedHashToPointBatch;
use aerie_falcon_statement::AggregationStatement;
use akita_params::{BasisMode, PolynomialGroupLayout};
use akita_transcript::{new_verifier_channel, public_extensions, ProtocolSiteId, VerifierChannel};
use akita_types::CommittedGroup;
use akita_zk_common::{
    AkitaCompletionCommitment, AkitaCompletionProof, AkitaZkPadCommitment, AkitaZkProof,
    AkitaZkResidualCommitment, AkitaZkSetup, Q64Ext2Profile,
};
use akita_zk_verifier::{
    receive_pad_commitment, residual_commitment_from_claim, AkitaZkVerifierBackend,
};
use jolt_transcript::Transcript as _;
use jolt_zk::masking::{ResidualRelation, ResidualRows as _};

use super::serialized_commitment;
use super::zk::{group_layouts, AkitaZkContext, FalconZkCompletionVerifier, MainSource};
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
use crate::protocol::AggregationParams;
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
    let mut verifier = new_verifier_channel(&domain, &proof.masked_prefix);
    let (relation, residual) = replay_opening(
        &setup.context,
        &setup.tail,
        &manifest,
        &proof.commitments,
        &proof.pad_commitment,
        &proof.masked_auxiliary,
        continuation,
        proof.masked_aerie.len(),
        &mut verifier,
    )?;
    AkitaZkVerifierBackend::<Q64Ext2Profile, _>::verify_residual_inner(
        &setup.tail,
        &relation,
        &setup.context.pad_layout,
        &proof.pad_commitment,
        &residual,
        &proof.akita_zk,
        &mut verifier,
    )
    .map_err(AggregationError::backend)?;
    verifier
        .check_eof()
        .map_err(|_| MalformedProof::TrailingBytes.into())
}

#[doc(hidden)]
#[must_use]
pub fn pad_bytes(pads: &AkitaZkPadCommitment<F>) -> Vec<u8> {
    pads.payload
        .iter()
        .flat_map(|value| value.to_canonical_u64().to_le_bytes())
        .collect()
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn replay_opening<Pcs>(
    context: &AggregateContext,
    tail: &AkitaZkSetup<Q64Ext2Profile, Pcs>,
    manifest: &CommitmentManifest,
    commitments: &Commitments,
    pad_commitment: &AkitaZkPadCommitment<F>,
    auxiliary: &[E],
    mut continuation: Continuation,
    message_count: usize,
    transcript: &mut VerifierChannel<'_>,
) -> Result<(ResidualRelation<E>, AkitaZkResidualCommitment<F, E>), AggregationError> {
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
    let anchor = tail
        .anchor_setup()
        .ok_or_else(|| AggregationError::internal("missing aggregate residual anchor"))?;
    let prefix = context.verifier.verify_masked_prefix(
        transcript,
        &mut pads,
        statement,
        continuation.opening_claims,
        anchor.u_a_compression(),
        BasisMode::Lagrange,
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
