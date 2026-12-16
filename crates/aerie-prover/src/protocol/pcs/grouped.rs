//! Plan and commit independent source groups and their shared opening row.

use std::sync::Arc;

use aerie_falcon::protocol::manifest::{
    CommitmentManifest, GroupDescriptor, GroupRole, GROUP_COUNT,
};
#[cfg(test)]
use aerie_falcon::protocol::pcs::zk::CHUNKING;
use aerie_falcon::protocol::pcs::zk::{group_layouts, FalconZkCommitments};
#[cfg(test)]
use akita_config::policy_of;
use akita_config::{CommitmentConfig, SetupRequirements, TrustedScheduleCatalog};
use akita_error::AkitaError;
#[cfg(test)]
use akita_params::sis::CommittedSourceContract;
#[cfg(test)]
use akita_params::zk::ZkOpeningSchedule;
#[cfg(test)]
use akita_params::{CommittedGroupBatchProfile, FoldSchedule, GroupCommitPhaseParams};
use akita_params::{PrecommittedGroupProfiles, ScheduleLookupKey};
use akita_pcs::{new_prover_setup, AkitaProverSetup, CommitOutput, CpuBackend, GroupContext};

use crate::protocol::source_tables::SourceTables;
use crate::protocol::FalconWitness;
use crate::substrate::{BaseField, OpeningField};
use crate::AggregationError as Error;

use super::commit::signed_group;
use super::GroupHandle;

pub(super) trait FalconSource:
    CommitmentConfig<Field = BaseField, ExtField = OpeningField>
{
}
impl<C: CommitmentConfig<Field = BaseField, ExtField = OpeningField>> FalconSource for C {}

#[cfg(test)]
pub(super) fn plan<C: CommitmentConfig>(
    key: &ScheduleLookupKey,
    precommitted: &[CommittedSourceContract],
    zk: Option<ZkOpeningSchedule>,
) -> Result<FoldSchedule, AkitaError> {
    let args = C::committed_source_contract()?;
    let policy = policy_of::<C>(CHUNKING);
    let challenge = C::ring_challenge_config;
    Ok(match zk {
        Some(zk) => {
            akita_planner::find_zk_schedule(key, args, precommitted, &policy, challenge, zk)?
        }
        None => akita_planner::find_schedule(key, args, precommitted, &policy, challenge)?,
    }
    .schedule)
}

#[cfg(test)]
pub(super) fn own_profile(schedule: &FoldSchedule) -> GroupCommitPhaseParams {
    schedule.root.params.own_group().profile
}

#[cfg(test)]
pub(super) fn catalog<C: CommitmentConfig>(
    precommitted: Vec<GroupCommitPhaseParams>,
    schedule: FoldSchedule,
) -> Result<TrustedScheduleCatalog<C>, AkitaError> {
    let profiles = CommittedGroupBatchProfile {
        final_group: own_profile(&schedule),
        precommitteds: precommitted,
    };
    TrustedScheduleCatalog::try_from_rows([(profiles, schedule)], CHUNKING)
}

pub(super) struct GroupedProver<C14: FalconSource, C4: FalconSource> {
    pub manifest: CommitmentManifest,
    pub(super) s1: TrustedScheduleCatalog<C14>,
    pub(super) slack: TrustedScheduleCatalog<C14>,
    pub(super) s2: TrustedScheduleCatalog<C4>,
    pub batch: TrustedScheduleCatalog<C4>,
    pub(super) precommitted: PrecommittedGroupProfiles,
    pub setup: AkitaProverSetup<BaseField>,
    pub backend: CpuBackend<BaseField, OpeningField>,
}

impl<C14: FalconSource, C4: FalconSource> GroupedProver<C14, C4> {
    #[cfg(test)]
    pub fn plan(
        manifest: &CommitmentManifest,
        producer_zk: Option<ZkOpeningSchedule>,
        opening_zk: Option<ZkOpeningSchedule>,
    ) -> Result<Self, AkitaError> {
        let [s1, slack, s2, budget] = group_layouts(manifest).map(ScheduleLookupKey::single);
        let s1 = plan::<C14>(&s1, &[], producer_zk)?;
        let slack = plan::<C14>(&slack, &[], producer_zk)?;
        let s2 = plan::<C4>(&s2, &[], producer_zk)?;
        let pre = vec![own_profile(&s1), own_profile(&slack), own_profile(&s2)];
        let key = ScheduleLookupKey {
            precommitteds: pre.clone(),
            ..budget
        };
        let c14 = C14::committed_source_contract()?;
        let batch = plan::<C4>(
            &key,
            &[c14, c14, C4::committed_source_contract()?],
            opening_zk,
        )?;
        Self::new(
            manifest,
            catalog(vec![], s1)?,
            catalog(vec![], slack)?,
            catalog(vec![], s2)?,
            catalog(pre, batch)?,
        )
    }

    pub fn new(
        manifest: &CommitmentManifest,
        s1: TrustedScheduleCatalog<C14>,
        slack: TrustedScheduleCatalog<C14>,
        s2: TrustedScheduleCatalog<C4>,
        batch: TrustedScheduleCatalog<C4>,
    ) -> Result<Self, AkitaError> {
        let [s1_shape, slack_shape, s2_shape, budget_shape] = group_layouts(manifest);
        let pre = vec![
            s1.resolve_key(&ScheduleLookupKey::single(s1_shape))?
                .profiles()
                .final_group,
            slack
                .resolve_key(&ScheduleLookupKey::single(slack_shape))?
                .profiles()
                .final_group,
            s2.resolve_key(&ScheduleLookupKey::single(s2_shape))?
                .profiles()
                .final_group,
        ];
        batch.resolve_key(&ScheduleLookupKey {
            precommitteds: pre.clone(),
            ..ScheduleLookupKey::single(budget_shape)
        })?;
        let max_vars = s1_shape.num_vars();
        let requirements = SetupRequirements::from_catalog(&batch, max_vars, 9)?
            .union(SetupRequirements::from_catalog(&s1, max_vars, 9)?)?
            .union(SetupRequirements::from_catalog(&slack, max_vars, 9)?)?
            .union(SetupRequirements::from_catalog(&s2, max_vars, 9)?)?;
        let setup = new_prover_setup(&requirements)?;
        let backend = CpuBackend::new(Arc::clone(&setup.expanded))?;
        Ok(Self {
            manifest: *manifest,
            s1,
            slack,
            s2,
            batch,
            precommitted: PrecommittedGroupProfiles::from_profiles(pre)?,
            setup,
            backend,
        })
    }

    pub fn commit(
        &self,
        batch: &FalconWitness,
        tables: &SourceTables,
    ) -> Result<(FalconZkCommitments, [GroupHandle; GROUP_COUNT]), Error> {
        let commit = |group: &GroupDescriptor| {
            let cells = signed_group(group.role, batch, tables);
            if cells.logical_cells() != group.logical_cells
                || cells.polynomial_count() != group.logical_polynomials
            {
                return Err(Error::internal(
                    "committed source shape differs from the manifest",
                ));
            }
            let source = self
                .backend
                .import_source(cells.signed_block_polynomials()?)?;
            let solo = GroupContext::scheduler_without_precommitted_groups();
            let out = match group.role {
                GroupRole::S1 => self.backend.commit(&self.s1, &source, solo),
                GroupRole::Slack => self.backend.commit(&self.slack, &source, solo),
                GroupRole::S2Sources => self.backend.commit(&self.s2, &source, solo),
                GroupRole::Budget => self.backend.commit(
                    &self.batch,
                    &source,
                    GroupContext::scheduler_with_precommitted_groups(&self.precommitted),
                ),
            }?;
            Ok(out)
        };

        // Keep source decompositions from different groups from peaking at
        // once. Each individual commitment still uses Akita's Rayon kernels.
        let results = self
            .manifest
            .groups()
            .iter()
            .map(commit)
            .collect::<Result<Vec<_>, Error>>()?;
        let [a, b, c, d] = results
            .try_into()
            .map_err(|_| Error::internal("expected four groups"))?;
        let take =
            |out: CommitOutput<BaseField, OpeningField>| (out.committed_group, out.private_handle);
        let (cm_a, a) = take(a);
        let (cm_b, b) = take(b);
        let (cm_c, c) = take(c);
        let (cm_d, d) = take(d);
        Ok(([cm_a, cm_b, cm_c, cm_d], [a, b, c, d]))
    }
}
