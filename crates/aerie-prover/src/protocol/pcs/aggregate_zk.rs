//! Full five-group Falcon ZK aggregate proving.

use std::marker::PhantomData;
use std::sync::Arc;
use std::time::Instant;

use aerie_falcon::protocol::pcs::aggregate_zk::{
    self, checkpoint, pad_bytes, projection_seed, AggregateContext, Commitments,
    FalconAggregateZkProof, FalconAggregateZkVerifier,
};
use aerie_falcon::protocol::pcs::zk::{
    aggregate_opening_config, aggregate_zk_catalog, BudgetSource, MainSource, CHUNKING,
};
use aerie_falcon::protocol::projection::balanced::{
    BalancedProfile, MASK_CELLS, MASK_VARS, NORM_SIGN, RESIDUAL_SIGN,
};
use aerie_falcon::protocol::zk_stages::{
    self, ZkTranscript, LIMB_BITS, MASK_GAMMA_SITE, MASK_LIMBS, MASK_TERMINAL_SITE,
};
use aerie_falcon_statement::AggregationStatement;
use aerie_falcon_witness::AggregationWitness;
use akita_config::{
    required_setup_prefix_slot_ids_for_schedule, CommitmentConfig, SetupRequirements,
    TrustedScheduleCatalog,
};
use akita_error::AkitaError;
use akita_params::zk::{AkitaZkConfig, ZkOpeningSchedule};
use akita_params::{
    BasisMode, PolynomialGroupLayout, PrecommittedGroupProfiles, ScheduleLookupKey,
};
use akita_pcs::custom_source::SignedBlockPoly;
use akita_pcs::{
    new_prover_setup, AkitaCommitmentScheme, AkitaProverSetup, GroupContext,
    SelectedProverOpeningData,
};
use akita_transcript::{
    new_prover_channel, new_verifier_channel, public_extensions, ProtocolSiteId,
};
use akita_types::{OpeningClaims, PolynomialGroupClaims};
use akita_zk_common::{AkitaZkSetup, Q64Ext2Profile};
use akita_zk_prover::{
    commit_pads, prove_with_timings, AkitaZkResidualWitness, PreparedCompression,
};
use jolt_field::{ExtField as _, Ring as _, Zero as _};
use jolt_transcript::Transcript as _;
use jolt_zk::masking::{CommittedPads, ZkError};
use rand_core::OsRng;

use super::commit::signed_group;
use super::grouped::{catalog, own_profile, plan};
use super::zk::{Backend, CachedCompletion, CompletionProver};
use crate::protocol::algebra::eq_table;
use crate::protocol::manifest::{CommitmentManifest, GroupRole};
#[cfg(test)]
use crate::protocol::projection::masked::MaskFault;
use crate::protocol::projection::{geometry, masked::project_masked};
use crate::protocol::public_records_binding::{hashed_keys, public_records_binding_from_view};
use crate::protocol::source_tables::{PreparedCoefficients, SourceTables};
use crate::protocol::stage::evaluate_compressed;
use crate::protocol::stage1::zk::Product;
use crate::protocol::transcript::{ChallengeSource, PioTranscript, TranscriptOrderError, MU_SITE};
use crate::protocol::wire::{SaltFrame, SaltMode};
use crate::protocol::{pad_witness, stage1, stage2, stage3, AggregationParams};
use crate::substrate::{BaseField as F, OpeningField as E};
use crate::{AggregationError as Error, UnsupportedBatch};

/// Reusable proving material for a Balanced aggregate of a fixed live size.
pub struct FalconAggregateZkSetup<P: AggregationParams> {
    records: usize,
    manifest: CommitmentManifest,
    s1: TrustedScheduleCatalog<MainSource>,
    slack: TrustedScheduleCatalog<MainSource>,
    s2: TrustedScheduleCatalog<BudgetSource>,
    budget: TrustedScheduleCatalog<BudgetSource>,
    batch: TrustedScheduleCatalog<MainSource>,
    precommitted: PrecommittedGroupProfiles,
    setup: AkitaProverSetup<F>,
    backend: Backend,
    context: Arc<AggregateContext>,
    tail: AkitaZkSetup<Q64Ext2Profile, CachedCompletion>,
    completion_binding: [u8; 32],
    phantom: PhantomData<fn() -> P>,
}

struct SourceSchedules {
    s1: TrustedScheduleCatalog<MainSource>,
    slack: TrustedScheduleCatalog<MainSource>,
    s2: TrustedScheduleCatalog<BudgetSource>,
    budget: TrustedScheduleCatalog<BudgetSource>,
    batch: TrustedScheduleCatalog<MainSource>,
}

impl SourceSchedules {
    fn from_artifacts(
        [s1, slack, s2, budget, batch, _, _]: [&[u8]; 7],
    ) -> Result<Self, AkitaError> {
        Ok(Self {
            s1: TrustedScheduleCatalog::from_artifact_bytes(s1, CHUNKING)?,
            slack: TrustedScheduleCatalog::from_artifact_bytes(slack, CHUNKING)?,
            s2: TrustedScheduleCatalog::from_artifact_bytes(s2, CHUNKING)?,
            budget: TrustedScheduleCatalog::from_artifact_bytes(budget, CHUNKING)?,
            batch: TrustedScheduleCatalog::from_artifact_bytes(batch, CHUNKING)?,
        })
    }

    fn precommitted(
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

    fn plan(layouts: [PolynomialGroupLayout; 5], cfg: AkitaZkConfig) -> Result<Self, AkitaError> {
        let [s1, slack, s2, budget, mask] = layouts.map(ScheduleLookupKey::single);
        let producer = Some(ZkOpeningSchedule::from_config(AkitaZkConfig::new(
            3, 7, 13, 256,
        )?));
        let s1 = plan::<MainSource>(&s1, &[], producer)?;
        let slack = plan::<MainSource>(&slack, &[], producer)?;
        let s2 = plan::<BudgetSource>(&s2, &[], producer)?;
        let budget = plan::<BudgetSource>(&budget, &[], producer)?;
        let pre = vec![
            own_profile(&s1),
            own_profile(&slack),
            own_profile(&s2),
            own_profile(&budget),
        ];
        let key = ScheduleLookupKey {
            precommitteds: pre.clone(),
            ..mask
        };
        let main = MainSource::committed_source_contract()?;
        let narrow = BudgetSource::committed_source_contract()?;
        let batch = plan::<MainSource>(
            &key,
            &[main, main, narrow, narrow],
            Some(ZkOpeningSchedule::from_config(cfg)),
        )?;
        Ok(Self {
            s1: catalog(vec![], s1)?,
            slack: catalog(vec![], slack)?,
            s2: catalog(vec![], s2)?,
            budget: catalog(vec![], budget)?,
            batch: catalog(pre, batch)?,
        })
    }
}

impl<P: AggregationParams> FalconAggregateZkSetup<P> {
    pub fn new(records: usize) -> Result<Self, Error> {
        Self::build(records, true)
    }

    fn build(records: usize, use_catalog: bool) -> Result<Self, Error> {
        let degree = P::DEGREE_ID;
        let manifest = CommitmentManifest::for_batch_of(degree, records)?;
        let layouts = aggregate_zk::layouts(&manifest);
        let cfg = aggregate_opening_config(degree, manifest.padded_records())?;
        let embedded = if use_catalog {
            aggregate_zk_catalog(degree.degree(), manifest.padded_records())?
        } else {
            None
        };
        let schedules = if let Some(artifacts) = embedded {
            SourceSchedules::from_artifacts(artifacts)?
        } else {
            SourceSchedules::plan(layouts, cfg)?
        };
        let precommitted = schedules.precommitted(layouts)?;
        let SourceSchedules {
            s1,
            slack,
            s2,
            budget,
            batch,
        } = schedules;
        let max_vars = layouts[0].num_vars();
        let max_polys = 9 + MASK_LIMBS;
        let requirements = SetupRequirements::from_catalog(&batch, max_vars, max_polys)?
            .union(SetupRequirements::from_catalog(&s1, max_vars, max_polys)?)?
            .union(SetupRequirements::from_catalog(
                &slack, max_vars, max_polys,
            )?)?
            .union(SetupRequirements::from_catalog(&s2, max_vars, max_polys)?)?
            .union(SetupRequirements::from_catalog(
                &budget, max_vars, max_polys,
            )?)?;
        let setup = new_prover_setup(&requirements)?;
        let backend = Backend::new(Arc::clone(&setup.expanded))?;
        let verifier = AkitaCommitmentScheme::new(batch.clone()).setup_verifier(&setup)?;
        let (messages, operands) =
            zk_stages::continuation_layout(degree, manifest.padded_records());
        let mask_terminal = messages - MASK_LIMBS;
        let stage3_terminal = mask_terminal - MASK_VARS * 2 - 9;
        let openings: Vec<_> = (stage3_terminal..stage3_terminal + 9)
            .chain(mask_terminal..messages)
            .collect();
        let context = Arc::new(AggregateContext::new_with_layouts(
            layouts,
            cfg,
            batch.clone(),
            verifier,
            b"aerie/falcon/zk/v1/grouped-pcs".to_vec(),
            messages,
            &operands,
            &openings,
        )?);
        let (nu_z, nu_aux) = {
            let shape = context.tail(())?;
            (
                shape.sigma_params().projection_plan.nu_z() as usize,
                shape.layout().nu_aux,
            )
        };
        let completion = if let Some([_, _, _, _, _, z, aux]) = embedded {
            CompletionProver::from_catalogs(
                nu_z,
                nu_aux,
                TrustedScheduleCatalog::from_artifact_bytes(z, CHUNKING)?,
                TrustedScheduleCatalog::from_artifact_bytes(aux, CHUNKING)?,
            )?
        } else {
            CompletionProver::new(nu_z, nu_aux)?
        };
        let completion_binding = aggregate_zk::completion_binding(&completion.verifier)?;
        let tail = context.tail(CachedCompletion::new(completion)?)?;
        akita_zk_prover::prepare_prover(&tail);
        Ok(Self {
            records,
            manifest,
            s1,
            slack,
            s2,
            budget,
            batch,
            precommitted,
            setup,
            backend,
            context,
            tail,
            completion_binding,
            phantom: PhantomData,
        })
    }

    pub fn verifier(&self) -> Result<FalconAggregateZkVerifier<P>, Error> {
        FalconAggregateZkVerifier::new(
            self.context.clone(),
            self.tail.completion_pcs().inner.verifier.clone(),
            self.records,
        )
    }
}

/// Timings of the live proving path, in nanoseconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct AggregateZkMetrics {
    pub witness: u128,
    pub commit: u128,
    pub projection: u128,
    pub attempts: usize,
    pub pad: u128,
    pub stage1: u128,
    pub stage2: u128,
    pub stage3: u128,
    pub mask_reduction: u128,
    pub prefix: u128,
    pub completion: u128,
    pub akita_zk: akita_zk_prover::AkitaZkProveTimingsNs,
}

/// Prove a Balanced ZK aggregate with per-record public salts.
pub fn prove_aggregate_zk<P: AggregationParams>(
    setup: &FalconAggregateZkSetup<P>,
    statement: &AggregationStatement<P>,
    witness: &AggregationWitness<P>,
) -> Result<FalconAggregateZkProof, Error> {
    prove_aggregate_zk_measured(setup, statement, witness).map(|(proof, _)| proof)
}

pub fn prove_aggregate_zk_measured<P: AggregationParams>(
    setup: &FalconAggregateZkSetup<P>,
    statement: &AggregationStatement<P>,
    witness: &AggregationWitness<P>,
) -> Result<(FalconAggregateZkProof, AggregateZkMetrics), Error> {
    prove_impl(
        setup,
        statement,
        witness,
        #[cfg(test)]
        MaskFault::None,
    )
}

fn prove_impl<P: AggregationParams>(
    setup: &FalconAggregateZkSetup<P>,
    statement: &AggregationStatement<P>,
    witness: &AggregationWitness<P>,
    #[cfg(test)] fault: MaskFault,
) -> Result<(FalconAggregateZkProof, AggregateZkMetrics), Error> {
    let records = statement.len();
    if records != setup.records {
        return Err(UnsupportedBatch::SetupSize {
            expected: setup.records,
            actual: records,
        }
        .into());
    }
    let start = Instant::now();
    let production = crate::protocol::transport::prepare_witness(statement, witness)?;
    let mut batch = production.into_witness();
    pad_witness(&mut batch)?;
    let salts = SaltFrame::PerRecord(
        witness
            .signatures()
            .iter()
            .map(|signature| *signature.salt())
            .collect(),
    );
    let keys = hashed_keys(statement.public_keys());
    let binding = public_records_binding_from_view(&keys, salts.view(), statement.messages())?;
    let degree = P::DEGREE_ID;
    let tables = SourceTables::build(&batch)?;
    let mut metrics = AggregateZkMetrics {
        witness: start.elapsed().as_nanos(),
        ..AggregateZkMetrics::default()
    };
    let geometry = geometry(degree, batch.padded_rows, records)?;
    let profile = BalancedProfile::new(degree, geometry.records)?;

    let start = Instant::now();
    let mut commitments = Vec::with_capacity(5);
    let mut handles = Vec::with_capacity(5);
    for group in setup.manifest.groups() {
        let source = setup
            .backend
            .import_source(signed_group(group.role, &batch, &tables).signed_block_polynomials()?)?;
        let context = GroupContext::scheduler_without_precommitted_groups();
        let out = match group.role {
            GroupRole::S1 => setup.backend.commit(&setup.s1, &source, context),
            GroupRole::Slack => setup.backend.commit(&setup.slack, &source, context),
            GroupRole::S2Sources => setup.backend.commit(&setup.s2, &source, context),
            GroupRole::Budget => setup.backend.commit(&setup.budget, &source, context),
        }?;
        commitments.push(out.committed_group);
        handles.push(out.private_handle);
    }
    metrics.commit = start.elapsed().as_nanos();
    let checkpoint = checkpoint(
        &setup.manifest,
        &setup.context,
        profile,
        &setup.completion_binding,
        &binding,
        SaltMode::PerRecord,
        &commitments,
    )?;
    let start = Instant::now();
    let mut rng = OsRng;
    let attempt = project_masked(
        &batch,
        &mut rng,
        #[cfg(test)]
        fault,
        |mask, nonce| {
            let limbs = limbs(mask);
            let polynomials = limbs
                .into_iter()
                .map(|values| SignedBlockPoly::i16(values.to_vec(), MASK_VARS))
                .collect::<Result<Vec<_>, _>>()?;
            let source = setup.backend.import_source(polynomials)?;
            let out = setup.backend.commit(
                &setup.batch,
                &source,
                GroupContext::scheduler_with_precommitted_groups(&setup.precommitted),
            )?;
            let seed = projection_seed(&mut checkpoint.clone(), nonce, &out.committed_group)?;
            Ok((out, seed))
        },
    )?;
    metrics.projection = start.elapsed().as_nanos();
    metrics.attempts = attempt.attempts;
    let mut transcript = checkpoint;
    projection_seed(
        &mut transcript,
        &attempt.nonce,
        &attempt.commitment.committed_group,
    )?;
    let projection = attempt.outputs.encode(profile)?;
    transcript.bind("projection-output", &projection);
    let domain = setup.context.domain(&transcript.squeeze("opening-prefix"));

    let start = Instant::now();
    let tail = &setup.tail;
    let anchor = tail
        .anchor_setup()
        .ok_or_else(|| Error::internal("missing aggregate residual anchor"))?;
    let compressor = PreparedCompression(anchor.u_a_compression());
    let mut prover = new_prover_channel(&domain);
    let (mut pads, pad_commitment) = commit_pads(
        tail.pad_setup(),
        &setup.context.pad_layout,
        &mut prover,
        &mut rng,
    )
    .map_err(Error::backend)?;
    transcript.bind("pad-commitment", &pad_bytes(&pad_commitment));
    metrics.pad = start.elapsed().as_nanos();
    let mut tape = Tape {
        transcript,
        challenges: Vec::new(),
        pads: &mut pads,
        masked: Vec::new(),
    };
    let mu = tape.challenge_extensions(MU_SITE, MASK_VARS)?;
    let lambda: [E; MASK_CELLS] = eq_table(&mu).try_into().expect("eight-bit equality table");
    let mask_value = attempt
        .mask
        .iter()
        .zip(lambda)
        .fold(E::zero(), |sum, (&v, w)| sum + w.mul_base(v));
    let start = Instant::now();
    let prepared = PreparedCoefficients::new(&tables)?;
    let (out1, projection_weights) = stage1::zk::prove(
        &batch,
        &tables,
        &prepared,
        &attempt,
        &geometry,
        &lambda,
        mask_value,
        &mut tape,
        #[cfg(test)]
        matches!(fault, MaskFault::Padding),
    )?;
    metrics.stage1 = start.elapsed().as_nanos();
    let start = Instant::now();
    let (_, out2) = stage2::prove_prepared(degree, &tables, &prepared, &out1, &mut tape)?;
    metrics.stage2 = start.elapsed().as_nanos();
    let start = Instant::now();
    let stage3_prepared = stage3::prepare(&batch, &tables, &out1)?;
    let (_, out3, target, ring) = stage3::prove_prepared_with_endpoints(
        &batch,
        &tables,
        &prepared,
        &out1,
        &out2,
        stage3_prepared,
        &mut tape,
    )?;
    metrics.stage3 = start.elapsed().as_nanos();
    drop(prepared);
    drop(tables);
    drop(batch);
    let start = Instant::now();
    let (mask_point, evaluations) = reduce_mask(&attempt.mask, &lambda, mask_value, &mut tape)?;
    metrics.mask_reduction = start.elapsed().as_nanos();
    let masked_aerie = tape.masked;
    let continuation = zk_stages::continuation_from_prover(
        &geometry,
        &attempt.outputs,
        records,
        &setup.context.pad_layout,
        &masked_aerie,
        &tape.challenges,
        tape.transcript.squeeze("pcs/session"),
        projection_weights,
        target,
        ring,
    )?;
    debug_assert_eq!(continuation.stage3_point, out3.point);
    debug_assert_eq!(continuation.mask_point, mask_point);
    prover.append_bytes(&continuation.session);
    let attempt_commitment = attempt.commitment;
    let nonce = attempt.nonce;
    drop(attempt.quotient);
    drop(attempt.signed_channels);
    drop(attempt.cores);

    let start = Instant::now();
    handles.push(attempt_commitment.private_handle);
    commitments.push(attempt_commitment.committed_group);
    let commitments: Commitments = commitments
        .try_into()
        .map_err(|_| Error::internal("expected five committed groups"))?;
    let points = aggregate_zk::points(&setup.manifest, degree.logn(), &out3.point, &mask_point);
    let values = &out3.terminal_evaluations;
    let grouped = [
        &values[..1],
        &values[1..2],
        &values[2..6],
        &values[6..],
        &evaluations,
    ];
    let claims = points
        .into_iter()
        .zip(grouped)
        .zip(&commitments)
        .map(|((point, values), cm)| PolynomialGroupClaims::new(point, values.to_vec(), cm.clone()))
        .collect::<Result<Vec<_>, _>>()?;
    let opening = SelectedProverOpeningData::from_committed_claims::<MainSource>(
        OpeningClaims::from_groups(claims)?,
        handles,
        &setup.batch,
    )?;
    let row = setup
        .batch
        .catalog()
        .rows()
        .next()
        .ok_or(AkitaError::InvalidProof)?;
    let ids =
        required_setup_prefix_slot_ids_for_schedule(row.schedule(), opening.opening_layout())?;
    let prefixes = setup
        .backend
        .import_setup_prefixes(&setup.setup.prefix_slots, &ids)?;
    let (residual_opening, auxiliary) = akita_prover::prove_masked_prefix::<MainSource, _, _>(
        setup.setup.expanded.descriptor(),
        &setup.batch,
        &setup.backend,
        &prefixes,
        opening,
        &continuation.opening_claims,
        &mut pads,
        &mut prover,
        &compressor,
        BasisMode::Lagrange,
    )
    .map_err(Error::backend)?;
    let (_, masked_auxiliary) = pads.mask(&auxiliary).map_err(Error::backend)?;
    public_extensions::<F, E, _>(&mut prover, ProtocolSiteId::default(), &masked_auxiliary)?;
    let masked_prefix = prover.narg_string().to_vec();
    let mut verifier = new_verifier_channel(&domain, &masked_prefix);
    let (relation, residual) = aggregate_zk::replay_opening(
        &setup.context,
        tail,
        &setup.manifest,
        &commitments,
        &pad_commitment,
        &masked_auxiliary,
        continuation,
        masked_aerie.len(),
        &mut verifier,
    )?;
    verifier
        .check_eof()
        .map_err(|_| ZkError::TranscriptRejected)
        .map_err(Error::backend)?;
    metrics.prefix = start.elapsed().as_nanos();
    let start = Instant::now();
    let (akita_zk, akita_zk_timings) = prove_with_timings(
        tail,
        &relation,
        pads,
        &residual,
        &AkitaZkResidualWitness::from_residual_opening(residual_opening),
        &mut prover,
        &mut rng,
    )
    .map_err(Error::backend)?;
    metrics.completion = start.elapsed().as_nanos();
    metrics.akita_zk = akita_zk_timings;
    Ok((
        FalconAggregateZkProof {
            salts,
            commitments,
            nonce,
            projection,
            masked_aerie,
            pad_commitment,
            masked_prefix,
            masked_auxiliary,
            akita_zk,
        },
        metrics,
    ))
}

struct Tape<'a, O> {
    transcript: ZkTranscript,
    pads: &'a mut CommittedPads<E, O>,
    masked: Vec<E>,
    challenges: Vec<(String, Vec<E>)>,
}

impl<O> ChallengeSource for Tape<'_, O> {
    fn challenge_extensions(
        &mut self,
        site: &str,
        count: usize,
    ) -> Result<Vec<E>, TranscriptOrderError> {
        let challenges = self.transcript.challenge_extensions(site, count)?;
        self.challenges.push((site.to_owned(), challenges.clone()));
        Ok(challenges)
    }
}

impl<O> PioTranscript for Tape<'_, O> {
    fn absorb_proof(&mut self, _: &str, _: usize, _: &[u8]) -> Result<(), TranscriptOrderError> {
        Err(TranscriptOrderError::EventShape)
    }

    fn absorb_extensions(&mut self, site: &str, values: &[E]) -> Result<(), TranscriptOrderError> {
        let squares;
        let values = if site == stage2::TERMINAL_SITE {
            squares = values
                .iter()
                .copied()
                .chain(values.iter().map(|&v| v * v))
                .collect::<Vec<_>>();
            squares.as_slice()
        } else {
            values
        };
        let (_, masked) = self
            .pads
            .mask(values)
            .map_err(|_| TranscriptOrderError::EventShape)?;
        self.transcript.absorb_extensions(site, &masked)?;
        self.masked.extend(masked);
        Ok(())
    }
}

fn limbs(mask: &[F; MASK_CELLS]) -> [[i16; MASK_CELLS]; MASK_LIMBS] {
    let radix = 1 << LIMB_BITS;
    let half = radix / 2;
    let mut limbs = [[0; MASK_CELLS]; MASK_LIMBS];
    for (cell, value) in mask.iter().enumerate() {
        let mut value = u128::from(value.to_canonical_u64());
        for limb in &mut limbs {
            let digit = (value + half) % radix;
            limb[cell] = digit as i16 - half as i16;
            value = (value + half) / radix;
        }
        debug_assert_eq!(value, 0);
    }
    limbs
}

fn reduce_mask(
    mask: &[F; MASK_CELLS],
    lambda: &[E; MASK_CELLS],
    mask_value: E,
    transcript: &mut impl PioTranscript,
) -> Result<(Vec<E>, [E; MASK_LIMBS]), Error> {
    let alpha = transcript.challenge_extensions(MASK_GAMMA_SITE, 2)?;
    let mut weights = lambda.to_vec();
    weights[NORM_SIGN] += alpha[0];
    weights[RESIDUAL_SIGN] += alpha[1];
    let mut claim =
        mask_value + alpha[0].mul_base(mask[NORM_SIGN]) + alpha[1].mul_base(mask[RESIDUAL_SIGN]);
    let mut product = Product::new(weights, |i| E::from_u64(1).mul_base(mask[i]));
    let mut point = Vec::with_capacity(MASK_VARS);
    for round in 0..MASK_VARS {
        let message = product.message();
        transcript.absorb_extensions(
            &format!("aerie/falcon/v1/mask/round/{round}/message"),
            &message[..2],
        )?;
        let x = transcript
            .challenge_extensions(&format!("aerie/falcon/v1/mask/round/{round}/challenge"), 1)?[0];
        claim = evaluate_compressed(message, claim, x);
        product.bind(x);
        point.push(x);
    }
    debug_assert_eq!(product.sum(), claim);
    let weights = eq_table(&point);
    let evaluations = limbs(mask).map(|limb| {
        limb.into_iter()
            .zip(&weights)
            .fold(E::zero(), |sum, (digit, &weight)| {
                sum + weight * E::from_i64(i64::from(digit))
            })
    });
    transcript.absorb_extensions(MASK_TERMINAL_SITE, &evaluations)?;
    Ok((point, evaluations))
}

#[cfg(test)]
mod tests {
    use aerie_falcon::protocol::pcs::aggregate_zk::verify_aggregate_zk;
    use aerie_falcon_native::{Falcon1024, Falcon512};
    use aerie_falcon_statement::AggregationRecord;
    use aerie_falcon_witness::honest::{honest_aggregation, HonestParams};
    use jolt_field::One as _;

    use super::*;

    const SIZES_512: &[usize] = &[16, 256, 1024, 4096, 32768, 65536];
    const SIZES_1024: &[usize] = &[16, 1024, 32768, 65536];

    #[test]
    fn aggregate_zk_catalogs_admit_standard_shapes() {
        use crate::protocol::FalconDegree;
        use akita_zk_common::{CompletionFp64Aux2, CompletionFp64Z26};

        for (degree, sizes) in [
            (FalconDegree::Falcon512, SIZES_512),
            (FalconDegree::Falcon1024, SIZES_1024),
        ] {
            for &size in sizes {
                let manifest = CommitmentManifest::for_batch_of(degree, size).unwrap();
                let start = Instant::now();
                let artifacts = aggregate_zk_catalog(degree.degree(), size)
                    .unwrap()
                    .unwrap();
                let schedules = SourceSchedules::from_artifacts(artifacts).unwrap();
                schedules
                    .precommitted(aggregate_zk::layouts(&manifest))
                    .unwrap();
                TrustedScheduleCatalog::<CompletionFp64Z26>::from_artifact_bytes(
                    artifacts[5],
                    CHUNKING,
                )
                .unwrap();
                TrustedScheduleCatalog::<CompletionFp64Aux2>::from_artifact_bytes(
                    artifacts[6],
                    CHUNKING,
                )
                .unwrap();
                eprintln!(
                    "catalog_load degree={} records={size} ms={:.3}",
                    degree.degree(),
                    start.elapsed().as_secs_f64() * 1e3
                );
            }
        }
    }

    // Run this ignored test in release with AERIE_ZK_CATALOG_OUTPUT pointing
    // at the destination directory for the regenerated .bin files.
    #[test]
    #[ignore = "offline regeneration of the trusted aggregate schedules"]
    fn regenerate_aggregate_zk_schedules() {
        use std::path::Path;

        fn append<C: CommitmentConfig>(output: &mut Vec<u8>, table: &TrustedScheduleCatalog<C>) {
            let bytes = table.catalog().to_artifact_bytes().unwrap();
            output.extend_from_slice(&u32::try_from(bytes.len()).unwrap().to_le_bytes());
            output.extend(bytes);
        }

        fn write<P: AggregationParams>(sizes: &[usize], output: &Path) {
            for &size in sizes {
                let stem = format!("{}-{size}", P::DEGREE_ID.degree());
                eprintln!("planning {stem}");
                let setup = FalconAggregateZkSetup::<P>::build(size, false).unwrap();
                let completion = &setup.tail.completion_pcs().inner;
                let mut bytes = Vec::new();
                append(&mut bytes, &setup.s1);
                append(&mut bytes, &setup.slack);
                append(&mut bytes, &setup.s2);
                append(&mut bytes, &setup.budget);
                append(&mut bytes, &setup.batch);
                append(&mut bytes, &completion.z);
                append(&mut bytes, &completion.aux);
                std::fs::write(output.join(format!("aggregate-zk-{stem}.bin")), bytes).unwrap();
            }
        }
        let output = std::env::var_os("AERIE_ZK_CATALOG_OUTPUT").unwrap();
        let output = Path::new(&output);
        std::fs::create_dir_all(output).unwrap();
        write::<Falcon512>(SIZES_512, output);
        write::<Falcon1024>(SIZES_1024, output);
    }

    fn check<P: AggregationParams + HonestParams>(records: usize, mutate: bool) {
        let (statement, witness) = honest_aggregation::<P>(
            records,
            0xcaaa,
            aerie_falcon_witness::honest::SaltMode::PerRecord,
        )
        .unwrap();
        let setup = FalconAggregateZkSetup::<P>::new(records).unwrap();
        let verifier = setup.verifier().unwrap();
        let (proof, metrics) = prove_aggregate_zk_measured(&setup, &statement, &witness).unwrap();
        eprintln!("{:?} {records}: {metrics:?}", P::DEGREE_ID);
        verify_aggregate_zk(&verifier, &statement, &proof).unwrap();
        if !mutate {
            return;
        }
        let rejects = |proof| assert!(verify_aggregate_zk(&verifier, &statement, &proof).is_err());
        for fault in [
            MaskFault::NormSign,
            MaskFault::ResidualSign,
            MaskFault::Padding,
        ] {
            match prove_impl(&setup, &statement, &witness, fault) {
                Ok((proof, _)) => rejects(proof),
                Err(error) => assert!(matches!(error, Error::Backend(_)), "{fault:?}: {error:?}"),
            }
        }
        let mut changed = proof.clone();
        let profile = BalancedProfile::new(P::DEGREE_ID, setup.manifest.padded_records()).unwrap();
        let mut outputs = aerie_falcon::protocol::projection::balanced::BalancedOutputs::decode(
            &mut proof.projection.as_slice(),
            profile,
        )
        .unwrap();
        outputs.y[0] = -outputs.y[0];
        changed.projection = outputs.encode(profile).unwrap();
        rejects(changed);
        let mut changed = proof.clone();
        outputs.z[0] = -outputs.z[0];
        changed.projection = outputs.encode(profile).unwrap();
        rejects(changed);
        let mut changed = proof.clone();
        let SaltFrame::PerRecord(salts) = &mut changed.salts else {
            unreachable!()
        };
        salts[0][0] ^= 1;
        rejects(changed);
        let mut changed = proof.clone();
        changed.masked_prefix[0] ^= 1;
        rejects(changed);
        let mut changed = proof.clone();
        changed.akita_zk.completion.opening_proof.proof_bytes[0] ^= 1;
        rejects(changed);
        let rounds = P::DEGREE_ID.logn() + setup.manifest.padded_records().ilog2() as usize;
        let sources = crate::protocol::stage::StageShapes::for_degree(P::DEGREE_ID).basis16_sources;
        let terminal1 = 3 + 3 * rounds;
        let start2 = terminal1 + 2 * sources + 3;
        let terminal2 = start2 + 4 * rounds;
        let start3 = terminal2 + 12;
        let terminal3 = start3 + 3 * rounds;
        for i in [1, 2, 3, terminal1, start2, terminal2, start3, terminal3] {
            let mut changed = proof.clone();
            changed.masked_aerie[i] += E::one();
            rejects(changed);
        }
        let mut altered = statement.to_records();
        let mut message = altered[0].message().to_vec();
        message.push(0);
        altered[0] = AggregationRecord::new(altered[0].public_key().clone(), message).unwrap();
        let altered = AggregationStatement::new(altered).unwrap();
        assert!(verify_aggregate_zk(&verifier, &altered, &proof).is_err());
        let mut altered = statement.to_records();
        altered[0] = AggregationRecord::new(
            altered[1].public_key().clone(),
            altered[0].message().to_vec(),
        )
        .unwrap();
        let altered = AggregationStatement::new(altered).unwrap();
        assert!(verify_aggregate_zk(&verifier, &altered, &proof).is_err());
    }

    fn large_stack(f: impl FnOnce() + Send + 'static) {
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(f)
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn full_zk_falcon512_single() {
        large_stack(|| check::<Falcon512>(1, false));
    }

    #[test]
    fn full_zk_falcon1024_single() {
        large_stack(|| check::<Falcon1024>(1, false));
    }

    #[test]
    fn full_zk_falcon512_batch() {
        large_stack(|| check::<Falcon512>(16, true));
    }

    #[test]
    fn full_zk_falcon1024_batch() {
        large_stack(|| check::<Falcon1024>(16, true));
    }
}
