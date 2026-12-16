//! Standalone Q64 + Ext2 Falcon PCS prover.

use std::sync::Arc;

use aerie_falcon::protocol::pcs::zk::{
    catalogs, group_layouts, opening_config, AkitaZkContext, BudgetSource, FalconZkCommitments,
    FalconZkCompletionVerifier, FalconZkPoints, FalconZkProof, FalconZkVerifier, MainSource,
};
use akita_config::{required_setup_prefix_slot_ids_for_schedule, TrustedScheduleCatalog};
use akita_error::AkitaError;
#[cfg(test)]
use akita_params::zk::{AkitaZkConfig, ZkOpeningSchedule};
use akita_params::{
    BasisMode, PolynomialGroupLayout, PrecommittedGroupProfiles, ScheduleLookupKey,
};
use akita_pcs::custom_source::SignedBlockPoly;
use akita_pcs::{AkitaCommitmentScheme, GroupContext, SelectedProverOpeningData};
use akita_types::{OpeningClaims, PolynomialGroupClaims};
use akita_verifier::{AkitaVerifier, SetupMode};
use akita_zk_common::{
    AkitaCompletionCommitment, AkitaCompletionProof, CompletionFp64Aux2, CompletionFp64Z26,
    CompletionPcsVerifier, TailSetupQueries,
};
use akita_zk_prover::{
    prove_standalone_zk_opening, AkitaCompletionHint, AkitaCompletionProver, CompletionPcsProver,
    SharedCompletionCoordinates, StandaloneZkOpeningTimingsNs,
};
use akita_zk_verifier::{lower_proved_standalone_prefix, AkitaCompletionVerifier};
use jolt_transcript::Transcript;
use rand_core::OsRng;

use crate::protocol::manifest::{CommitmentManifest, GROUP_COUNT};
use crate::protocol::source_tables::SourceTables;
use crate::protocol::{FalconDegree, FalconWitness};
use crate::substrate::{BaseField, OpeningField};
use crate::AggregationError as Error;

use super::grouped::GroupedProver;
#[cfg(test)]
use super::grouped::{own_profile, plan};
use super::GroupHandle;
#[cfg(test)]
use akita_config::CommitmentConfig;

#[cfg(test)]
#[test]
#[ignore = "checks aggregate schedule search outside ordinary unit tests"]
fn balanced_group_schedule() {
    use aerie_falcon::protocol::projection::balanced::MASK_VARS;

    for (degree, records) in [
        (FalconDegree::Falcon512, 16),
        (FalconDegree::Falcon1024, 16),
        (FalconDegree::Falcon512, 65536),
        (FalconDegree::Falcon1024, 65536),
    ] {
        let manifest = CommitmentManifest::for_batch_of(degree, records).unwrap();
        let [s1, slack, s2, budget] = aerie_falcon::protocol::pcs::zk::group_layouts(&manifest)
            .map(ScheduleLookupKey::single);
        let producer = ZkOpeningSchedule::from_config(AkitaZkConfig::new(3, 7, 256).unwrap());
        let s1 = plan::<MainSource>(&s1, &[], Some(producer)).unwrap();
        let slack = plan::<MainSource>(&slack, &[], Some(producer)).unwrap();
        let s2 = plan::<BudgetSource>(&s2, &[], Some(producer)).unwrap();
        let budget = plan::<BudgetSource>(&budget, &[], Some(producer)).unwrap();
        let pre = vec![
            own_profile(&s1),
            own_profile(&slack),
            own_profile(&s2),
            own_profile(&budget),
        ];
        let key = ScheduleLookupKey {
            precommitteds: pre,
            ..ScheduleLookupKey::single(PolynomialGroupLayout::new(MASK_VARS, 5))
        };
        let main = MainSource::committed_source_contract().unwrap();
        let budget = BudgetSource::committed_source_contract().unwrap();
        let opening = ZkOpeningSchedule::from_config(opening_config(degree, records).unwrap());
        plan::<MainSource>(&key, &[main, main, budget, budget], Some(opening)).unwrap();
        eprintln!("admitted Balanced five-group schedule for {degree:?} at {records}");
    }
}

/// Hiding root commitments plus the private backend handles needed to open.
pub struct FalconZkCommitted {
    pub commitments: FalconZkCommitments,
    handles: [GroupHandle; GROUP_COUNT],
}

pub struct FalconZkProver {
    degree: FalconDegree,
    groups: GroupedProver<MainSource, BudgetSource>,
    context: Arc<AkitaZkContext>,
    completion: CompletionProver,
}

impl FalconZkProver {
    pub fn new(degree: FalconDegree, records: usize) -> Result<Self, Error> {
        let manifest = CommitmentManifest::for_batch_of(degree, records)?;
        opening_config(degree, records)?;
        let [s1, slack, s2, budget] = group_layouts(&manifest).map(ScheduleLookupKey::single);
        let wide = catalogs::width14()?;
        let narrow = catalogs::width4()?;
        let batch = ScheduleLookupKey {
            precommitteds: vec![
                wide.resolve_key(&s1)?.profiles().final_group,
                wide.resolve_key(&slack)?.profiles().final_group,
                narrow.resolve_key(&s2)?.profiles().final_group,
            ],
            ..budget
        };
        let groups = GroupedProver::new(
            &manifest,
            catalogs::selected_row(wide, &s1)?,
            catalogs::selected_row(wide, &slack)?,
            catalogs::selected_row(narrow, &s2)?,
            catalogs::selected_row(catalogs::standalone()?, &batch)?,
        )?;
        let scheme = AkitaCommitmentScheme::new(groups.batch.clone());
        let context = Arc::new(AkitaZkContext::new(
            degree,
            records,
            groups.batch.clone(),
            scheme.setup_verifier(&groups.setup)?,
        )?);
        let (nu_z, nu_aux) = context.completion_dimensions()?;
        let (z, aux) = catalogs::completion_rows(nu_z, nu_aux)?;
        let completion = CompletionProver::from_catalogs(nu_z, nu_aux, z, aux)?;
        Ok(Self {
            degree,
            groups,
            context,
            completion,
        })
    }

    pub fn verifier(&self) -> Result<FalconZkVerifier, AkitaError> {
        FalconZkVerifier::new(Arc::clone(&self.context), self.completion.verifier.clone())
    }

    pub fn commit(
        &self,
        batch: &FalconWitness,
        tables: &SourceTables,
    ) -> Result<FalconZkCommitted, Error> {
        crate::protocol::validate_witness_shape(batch)?;
        if FalconDegree::from_degree(batch.degree())? != self.degree
            || batch.padded_rows != self.groups.manifest.padded_records()
            || batch.live_rows != batch.padded_rows
        {
            return Err(Error::internal(
                "witness batch differs from the standalone Falcon ZK shape",
            ));
        }
        let (commitments, handles) = self.groups.commit(batch, tables)?;
        Ok(FalconZkCommitted {
            commitments,
            handles,
        })
    }

    /// Open all nine Ext2 evaluations in manifest order. The verifier sees
    /// their masked forms, the four commitments, and the four physical points.
    pub fn open(
        &self,
        committed: FalconZkCommitted,
        points: &FalconZkPoints,
        values: &[Vec<OpeningField>; GROUP_COUNT],
        session: &[u8; 32],
    ) -> Result<(FalconZkProof, StandaloneZkOpeningTimingsNs), Error> {
        let claims = points
            .iter()
            .zip(values)
            .zip(&committed.commitments)
            .map(|((point, values), cm)| {
                PolynomialGroupClaims::new(point.clone(), values.clone(), cm.clone())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let opening = SelectedProverOpeningData::from_committed_claims::<BudgetSource>(
            OpeningClaims::from_groups(claims)?,
            committed.handles.into(),
            &self.groups.batch,
        )?;
        let row = self
            .groups
            .batch
            .catalog()
            .rows()
            .next()
            .ok_or(AkitaError::InvalidProof)?;
        let ids =
            required_setup_prefix_slot_ids_for_schedule(row.schedule(), opening.opening_layout())?;
        let prefixes = self
            .groups
            .backend
            .import_setup_prefixes(&self.groups.setup.prefix_slots, &ids)?;
        let descriptor = self.groups.setup.expanded.descriptor();
        let domain = self.context.domain(session);
        let evaluations: Vec<_> = values.iter().flatten().copied().collect();
        let aux_row = self
            .completion
            .aux
            .catalog()
            .rows()
            .next()
            .ok_or(AkitaError::InvalidProof)?;
        let ids = required_setup_prefix_slot_ids_for_schedule(
            aux_row.schedule(),
            &aux_row.profiles().opening_layout()?,
        )?;
        let aux_prefixes = self
            .completion
            .backend
            .import_setup_prefixes(&self.completion.setup.prefix_slots, &ids)?;
        let tail = self.context.tail(self.completion.pcs(&aux_prefixes))?;
        let public_statement = self.context.statement(points, &committed.commitments)?;
        prove_standalone_zk_opening(
            &domain,
            descriptor,
            &self.groups.batch,
            &descriptor.setup_seed,
            &self.groups.backend,
            &prefixes,
            opening,
            &evaluations,
            &self.context.pad_layout,
            &tail,
            BasisMode::Lagrange,
            &mut OsRng,
            |prefix, proved_stage2| {
                let mut transcript =
                    akita_transcript::new_verifier_channel(&domain, prefix.masked_prefix_narg);
                let residual = lower_proved_standalone_prefix(
                    &self.context.verifier,
                    public_statement,
                    evaluations.len(),
                    &self.context.pad_layout,
                    &tail,
                    prefix,
                    BasisMode::Lagrange,
                    &mut transcript,
                    proved_stage2,
                )?;
                transcript
                    .check_eof()
                    .map_err(|_| jolt_zk::masking::ZkError::TranscriptRejected)?;
                Ok(residual)
            },
        )
        .map_err(Error::backend)
    }
}

pub(super) type Backend = akita_pcs::CpuBackend<BaseField, OpeningField>;

pub(super) struct CompletionProver {
    pub(super) z: TrustedScheduleCatalog<CompletionFp64Z26>,
    pub(super) aux: TrustedScheduleCatalog<CompletionFp64Aux2>,
    setup: akita_pcs::AkitaProverSetup<BaseField>,
    backend: Backend,
    pub(super) verifier: FalconZkCompletionVerifier,
}

impl CompletionProver {
    pub(super) fn from_catalogs(
        nu_z: usize,
        nu_aux: usize,
        z: TrustedScheduleCatalog<CompletionFp64Z26>,
        aux: TrustedScheduleCatalog<CompletionFp64Aux2>,
    ) -> Result<Self, AkitaError> {
        let z_profile = z
            .resolve_key(&ScheduleLookupKey::single(PolynomialGroupLayout::new(
                nu_z, 1,
            )))?
            .profiles()
            .final_group;
        let selection = aux
            .resolve_key(&ScheduleLookupKey {
                precommitteds: vec![z_profile],
                ..ScheduleLookupKey::single(PolynomialGroupLayout::new(nu_aux, 1))
            })?
            .selection();
        let scheme = AkitaCommitmentScheme::new(aux.clone());
        let setup = scheme.setup_prover(nu_z.max(nu_aux), 2)?;
        let backend = Backend::new(Arc::clone(&setup.expanded))?;
        let verifier = AkitaCompletionVerifier::new(Arc::new(AkitaVerifier::for_selection(
            scheme.setup_verifier(&setup)?,
            aux.clone(),
            selection,
            None,
            SetupMode::Check,
        )?));
        Ok(Self {
            z,
            aux,
            setup,
            backend,
            verifier,
        })
    }

    pub(super) fn prefixes(
        &self,
    ) -> Result<akita_prover::SetupPrefixProverRegistry<BaseField, GroupHandle>, AkitaError> {
        let row = self
            .aux
            .catalog()
            .rows()
            .next()
            .ok_or(AkitaError::InvalidProof)?;
        let ids = required_setup_prefix_slot_ids_for_schedule(
            row.schedule(),
            &row.profiles().opening_layout()?,
        )?;
        self.backend
            .import_setup_prefixes(&self.setup.prefix_slots, &ids)
    }

    pub(super) fn pcs<'a>(
        &'a self,
        prefixes: &'a akita_prover::SetupPrefixProverRegistry<BaseField, GroupHandle>,
    ) -> impl CompletionPcsProver<
        BaseField,
        OpeningField,
        Commitment = AkitaCompletionCommitment,
        OpeningProof = AkitaCompletionProof,
        OpeningHint = AkitaCompletionHint<BaseField, GroupHandle>,
    > + 'a {
        AkitaCompletionProver::new(
            self.verifier.clone(),
            self.setup.expanded.descriptor().clone(),
            self.aux.clone(),
            &self.backend,
            prefixes,
            |z: SharedCompletionCoordinates<i32>,
             aux: SharedCompletionCoordinates<i8>,
             nu_z,
             nu_aux| {
                let source_z = self
                    .backend
                    .import_source(vec![SignedBlockPoly::shared_i32(z.into_shared(), nu_z)?])?;
                let out_z = self.backend.commit(
                    &self.z,
                    &source_z,
                    GroupContext::scheduler_without_precommitted_groups(),
                )?;
                let pre = PrecommittedGroupProfiles::from_profiles(vec![*out_z
                    .committed_group
                    .profile()])?;
                let source_aux = self
                    .backend
                    .import_source(vec![SignedBlockPoly::shared_i8(aux.into_shared(), nu_aux)?])?;
                let out_aux = self.backend.commit(
                    &self.aux,
                    &source_aux,
                    GroupContext::scheduler_with_precommitted_groups(&pre),
                )?;
                Ok(AkitaCompletionHint {
                    cm_z: out_z.committed_group,
                    handle_z: out_z.private_handle,
                    cm_aux: out_aux.committed_group,
                    handle_aux: out_aux.private_handle,
                })
            },
        )
    }
}

/// Own the completion backend and its imported prefix handles so the
/// prepared tail can outlive any one proof.
pub(super) struct CachedCompletion {
    pub(super) inner: CompletionProver,
    prefixes: akita_prover::SetupPrefixProverRegistry<BaseField, GroupHandle>,
}

impl CachedCompletion {
    pub(super) fn new(inner: CompletionProver) -> Result<Self, AkitaError> {
        let prefixes = inner.prefixes()?;
        Ok(Self { inner, prefixes })
    }
}

impl CompletionPcsVerifier<BaseField, OpeningField> for CachedCompletion {
    type Commitment = AkitaCompletionCommitment;
    type OpeningProof = AkitaCompletionProof;

    fn absorb_commitment<T: Transcript>(
        &self,
        commitment: &Self::Commitment,
        transcript: &mut T,
    ) -> Result<(), AkitaError> {
        self.inner
            .verifier
            .absorb_commitment(commitment, transcript)
    }

    fn verify_opening(
        &self,
        commitment: &Self::Commitment,
        nu_z: usize,
        nu_aux: usize,
        r_z: &[OpeningField],
        v_z: OpeningField,
        r_aux: &[OpeningField],
        v_aux: OpeningField,
        proof: &Self::OpeningProof,
        session_tag: &[u8; 32],
    ) -> Result<(), AkitaError> {
        self.inner.verifier.verify_opening(
            commitment,
            nu_z,
            nu_aux,
            r_z,
            v_z,
            r_aux,
            v_aux,
            proof,
            session_tag,
        )
    }
}

impl CompletionPcsProver<BaseField, OpeningField> for CachedCompletion {
    type OpeningHint = AkitaCompletionHint<BaseField, GroupHandle>;

    fn commit_completion_groups(
        &self,
        z: Vec<i32>,
        aux: Vec<i8>,
        nu_z: usize,
        nu_aux: usize,
    ) -> Result<(Self::Commitment, Self::OpeningHint), AkitaError> {
        self.commit_shared_completion_groups(z.into(), aux.into(), nu_z, nu_aux)
    }

    fn commit_shared_completion_groups(
        &self,
        z: SharedCompletionCoordinates<i32>,
        aux: SharedCompletionCoordinates<i8>,
        nu_z: usize,
        nu_aux: usize,
    ) -> Result<(Self::Commitment, Self::OpeningHint), AkitaError> {
        self.inner
            .pcs(&self.prefixes)
            .commit_shared_completion_groups(z, aux, nu_z, nu_aux)
    }

    fn prove_opening(
        &self,
        commitment: &Self::Commitment,
        hint: Self::OpeningHint,
        r_z: &[OpeningField],
        v_z: OpeningField,
        r_aux: &[OpeningField],
        v_aux: OpeningField,
        tail: Option<TailSetupQueries<OpeningField>>,
        session_tag: &[u8; 32],
    ) -> Result<Self::OpeningProof, AkitaError> {
        self.inner.pcs(&self.prefixes).prove_opening(
            commitment,
            hint,
            r_z,
            v_z,
            r_aux,
            v_aux,
            tail,
            session_tag,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::sync::OnceLock;

    use aerie_falcon_native::{Falcon1024, Falcon512};
    use aerie_falcon_witness::honest::HonestParams;
    use aerie_falcon_witness::DirectParams;
    use jolt_field::{ExtField, One, Zero};

    use super::*;
    use crate::protocol::pcs::opening_bench::{evaluations, signed_batch, SESSION};

    struct Fixture {
        verifier: FalconZkVerifier,
        points: FalconZkPoints,
        commitments: FalconZkCommitments,
        proof: FalconZkProof,
    }

    impl Fixture {
        fn verify(&self, proof: &FalconZkProof) -> Result<(), Error> {
            self.verifier
                .verify(&SESSION, &self.points, &self.commitments, proof)
        }
    }

    fn on_large_stack<T: Send + 'static>(run: impl FnOnce() -> T + Send + 'static) -> T {
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(run)
            .unwrap()
            .join()
            .unwrap()
    }

    fn fixture<P: HonestParams + DirectParams>(degree: FalconDegree) -> Fixture {
        let batch = signed_batch::<P>(16);
        let tables = SourceTables::build(&batch).unwrap();
        let (points, values) = evaluations(degree, &batch, &tables);
        assert!(values
            .iter()
            .flatten()
            .any(|v| v.base_coefficient(1) != BaseField::zero()));
        let prover = FalconZkProver::new(degree, 16).unwrap();
        let committed = prover.commit(&batch, &tables).unwrap();
        assert!(committed
            .commitments
            .iter()
            .all(|cm| cm.profile().blinding_cols > 0));
        let commitments = committed.commitments.clone();
        let (proof, timings) = prover.open(committed, &points, &values, &SESSION).unwrap();
        assert!(timings.akita_zk.sigma_attempts > 0);
        let verifier = prover.verifier().unwrap();
        Fixture {
            verifier,
            points,
            commitments,
            proof,
        }
    }

    fn falcon512() -> &'static Fixture {
        static FIXTURE: OnceLock<Fixture> = OnceLock::new();
        FIXTURE.get_or_init(|| on_large_stack(|| fixture::<Falcon512>(FalconDegree::Falcon512)))
    }

    #[test]
    fn zk_pcs_falcon512_roundtrip() {
        let fixture = falcon512();
        on_large_stack(|| fixture.verify(&fixture.proof).unwrap());
    }

    #[test]
    fn zk_pcs_falcon1024_roundtrip() {
        on_large_stack(|| {
            let fixture = fixture::<Falcon1024>(FalconDegree::Falcon1024);
            fixture.verify(&fixture.proof).unwrap();
        });
    }

    #[test]
    fn zk_pcs_rejects_changed_ext2_claim() {
        let fixture = falcon512();
        let mut proof = fixture.proof.clone();
        proof.masked_evals[2] += OpeningField::from_base_fn(|i| {
            if i == 1 {
                BaseField::one()
            } else {
                BaseField::zero()
            }
        });
        on_large_stack(move || assert!(fixture.verify(&proof).is_err()));
    }

    #[test]
    fn zk_pcs_rejects_changed_pad_commitment() {
        let fixture = falcon512();
        let mut proof = fixture.proof.clone();
        proof.pad_commitment.payload[0] += BaseField::one();
        on_large_stack(move || assert!(fixture.verify(&proof).is_err()));
    }

    #[test]
    fn zk_pcs_rejects_changed_transport_nonce_and_lift() {
        let fixture = falcon512();
        on_large_stack(move || {
            let mut proof = fixture.proof.clone();
            proof.akita_zk_proof.sigma.attempt_nonce[0] ^= 1;
            assert!(fixture.verify(&proof).is_err());

            let mut proof = fixture.proof.clone();
            proof.akita_zk_proof.sigma.lift[0] ^= 1;
            assert!(fixture.verify(&proof).is_err());
        });
    }

    #[test]
    fn zk_pcs_rejects_changed_projection_and_completion() {
        let fixture = falcon512();
        on_large_stack(move || {
            let mut proof = fixture.proof.clone();
            proof.akita_zk_proof.completion.packed_projection[0] ^= 1;
            assert!(fixture.verify(&proof).is_err());

            let mut proof = fixture.proof.clone();
            proof.akita_zk_proof.completion.opening_proof.proof_bytes[0] ^= 1;
            assert!(fixture.verify(&proof).is_err());
        });
    }

    #[test]
    fn zk_pcs_rejects_unexpected_opening_configuration() {
        on_large_stack(|| {
            let degree = FalconDegree::Falcon512;
            let manifest = CommitmentManifest::for_batch_of(degree, 16).unwrap();
            let producer = ZkOpeningSchedule::from_config(AkitaZkConfig::new(3, 7, 256).unwrap());
            for (cut, digits, dim) in [(3, 8, 128), (4, 7, 128), (3, 7, 256)] {
                let opening =
                    ZkOpeningSchedule::from_config(AkitaZkConfig::new(cut, digits, dim).unwrap());
                let groups = GroupedProver::<MainSource, BudgetSource>::plan(
                    &manifest,
                    Some(producer),
                    Some(opening),
                )
                .unwrap();
                let setup = AkitaCommitmentScheme::new(groups.batch.clone())
                    .setup_verifier(&groups.setup)
                    .unwrap();
                let err = AkitaZkContext::new(degree, 16, groups.batch, setup)
                    .err()
                    .unwrap();
                let source = std::error::Error::source(&err)
                    .and_then(|source| source.downcast_ref::<AkitaError>());
                assert!(
                    matches!(source, Some(AkitaError::InvalidSetup(message))
                        if message == "Falcon ZK row has incorrect group shapes or opening configuration"),
                    "{err:?}"
                );
            }
        });
    }
}
