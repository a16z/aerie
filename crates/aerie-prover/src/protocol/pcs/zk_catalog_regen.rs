//! Offline regeneration and coverage checks for the Falcon ZK catalogs.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use aerie_falcon::protocol::pcs::zk::{opening_config, AkitaZkContext, CHUNKING};
use aerie_falcon_native::{Falcon1024, Falcon512};
use akita_config::CommitmentConfig;
use akita_params::sis::CommittedSourceContract;
use akita_params::zk::{AkitaZkConfig, ZkOpeningSchedule};
use akita_params::{
    CommittedGroupBatchProfile, FoldSchedule, PolynomialGroupLayout, ScheduleLookupKey,
};
use akita_zk_common::{CompletionFp64Aux2, CompletionFp64Z26};

use super::*;
use crate::protocol::pcs::grouped::{catalog, own_profile, plan, GroupedProver};
use crate::protocol::pcs::zk::FalconZkProver;
use aerie_falcon::protocol::{FalconDegree, MAX_RECORDS};

fn sizes(degree: FalconDegree) -> impl Iterator<Item = usize> {
    let minimum = degree.padded_records(1).unwrap();
    (minimum.ilog2()..=MAX_RECORDS.ilog2()).map(|log| 1 << log)
}

#[test]
fn aggregate_zk_catalogs_admit_standard_shapes() {
    fn check<P: AggregationParams>() {
        for records in sizes(P::DEGREE_ID) {
            let start = Instant::now();
            let prover = FalconAggregateZkSetup::<P>::new(records).unwrap();
            let aggregate_prover_ms = start.elapsed().as_secs_f64() * 1e3;
            let start = Instant::now();
            let _verifier = FalconAggregateZkVerifier::<P>::from_catalogs(records).unwrap();
            let aggregate_verifier_ms = start.elapsed().as_secs_f64() * 1e3;
            drop(prover);
            let start = Instant::now();
            let standalone = FalconZkProver::new(P::DEGREE_ID, records).unwrap();
            let standalone_prover_ms = start.elapsed().as_secs_f64() * 1e3;
            let start = Instant::now();
            let _verifier = standalone.verifier().unwrap();
            let standalone_verifier_ms = start.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "catalog_setup degree={} records={records} aggregate_prover_ms={aggregate_prover_ms:.3} aggregate_verifier_ms={aggregate_verifier_ms:.3} standalone_prover_ms={standalone_prover_ms:.3} standalone_verifier_ms={standalone_verifier_ms:.3}",
                P::DEGREE_ID.degree(),
            );
        }
    }
    check::<Falcon512>();
    check::<Falcon1024>();
}

type Row = (CommittedGroupBatchProfile, FoldSchedule);

struct Rows<C: CommitmentConfig> {
    seed: HashMap<ScheduleLookupKey, Row>,
    used: Mutex<HashMap<ScheduleLookupKey, Row>>,
    config: PhantomData<fn() -> C>,
}

impl<C: CommitmentConfig> Rows<C> {
    fn new(embedded: fn() -> Result<&'static TrustedScheduleCatalog<C>, AkitaError>) -> Self {
        let mut rows = Self {
            seed: HashMap::new(),
            used: Mutex::new(HashMap::new()),
            config: PhantomData,
        };
        if std::env::var_os("AERIE_ZK_CATALOG_REPLAN").is_none() {
            rows.seed(embedded().unwrap());
        }
        rows
    }

    fn seed(&mut self, catalog: &TrustedScheduleCatalog<C>) {
        for row in catalog.rows() {
            self.seed.insert(
                ScheduleLookupKey {
                    root_accumulated_setup_prefix_len: row
                        .schedule()
                        .root_accumulated_setup_prefix_len,
                    final_group: row.profiles().final_group.group,
                    precommitteds: row.profiles().precommitteds.clone(),
                },
                (row.profiles().clone(), row.schedule().clone()),
            );
        }
    }

    fn get(
        &self,
        key: &ScheduleLookupKey,
        contracts: &[CommittedSourceContract],
        zk: Option<ZkOpeningSchedule>,
    ) -> Row {
        // Share requests for the same row across both degrees and all sizes.
        let mut used = self.used.lock().unwrap();
        let row = used.entry(key.clone()).or_insert_with(|| {
            if let Some(row) = self.seed.get(key).filter(|row| {
                row.1.zk.map(ZkOpeningSchedule::config) == zk.map(ZkOpeningSchedule::config)
            }) {
                return row.clone();
            }
            eprintln!(
                "planning {} {:?}",
                C::schedule_family_name(),
                key.final_group
            );
            let schedule = plan::<C>(key, contracts, zk)
                .unwrap_or_else(|error| panic!("{} {key:?}: {error}", C::schedule_family_name()));
            let profile = CommittedGroupBatchProfile {
                precommitteds: key.precommitteds.clone(),
                final_group: own_profile(&schedule),
            };
            (profile, schedule)
        });
        assert_eq!(
            row.1.zk.map(ZkOpeningSchedule::config),
            zk.map(ZkOpeningSchedule::config),
            "different ZK opening parameters share {key:?}",
        );
        row.clone()
    }

    fn write(self, dir: &Path, role: &str) {
        let rows = self.used.into_inner().unwrap();
        let catalog =
            TrustedScheduleCatalog::<C>::try_from_rows(rows.into_values(), CHUNKING).unwrap();
        let file = dir.join(format!("aerie_zk_fp64_{role}.aks"));
        std::fs::write(&file, catalog.catalog().to_artifact_bytes().unwrap()).unwrap();
        eprintln!("wrote {} ({} rows)", file.display(), catalog.rows().len());
    }
}

struct Catalogs {
    wide: Rows<MainSource>,
    narrow: Rows<BudgetSource>,
    aggregate: Rows<MainSource>,
    standalone: Rows<BudgetSource>,
    z: Rows<CompletionFp64Z26>,
    aux: Rows<CompletionFp64Aux2>,
}

impl Catalogs {
    fn plan_shape(&self, degree: FalconDegree, records: usize) {
        eprintln!("planning Falcon-{} at {records} records", degree.degree());
        let manifest = CommitmentManifest::for_batch_of(degree, records).unwrap();
        let layouts = aggregate_zk::layouts(&manifest);
        let [s1, slack, s2, budget, mask] = layouts.map(ScheduleLookupKey::single);
        let producer = Some(ZkOpeningSchedule::from_config(
            AkitaZkConfig::new(3, 7, 13, 256).unwrap(),
        ));
        let solo = |layout| ScheduleLookupKey::single(layout);
        let (s1_profile, s1_row) = self.wide.get(&s1, &[], producer);
        let (slack_profile, slack_row) = self.wide.get(&slack, &[], producer);
        let (s2_profile, s2_row) = self.narrow.get(&s2, &[], producer);
        let (budget_profile, budget_row) = self.narrow.get(&budget, &[], producer);
        let pre = vec![
            s1_profile.final_group,
            slack_profile.final_group,
            s2_profile.final_group,
        ];
        let main = MainSource::committed_source_contract().unwrap();
        let narrow = BudgetSource::committed_source_contract().unwrap();
        let standalone_cfg = opening_config(degree, records).unwrap();
        let (_, standalone_row) = self.standalone.get(
            &ScheduleLookupKey {
                precommitteds: pre.clone(),
                ..budget
            },
            &[main, main, narrow],
            Some(ZkOpeningSchedule::from_config(standalone_cfg)),
        );
        let mut aggregate_pre = pre.clone();
        aggregate_pre.push(budget_profile.final_group);
        let aggregate_cfg = aggregate_opening_config(degree, records).unwrap();
        let (_, aggregate_row) = self.aggregate.get(
            &ScheduleLookupKey {
                precommitteds: aggregate_pre.clone(),
                ..mask
            },
            &[main, main, narrow, narrow],
            Some(ZkOpeningSchedule::from_config(aggregate_cfg)),
        );

        let s1 = catalog(vec![], s1_row).unwrap();
        let slack = catalog(vec![], slack_row).unwrap();
        let s2 = catalog(vec![], s2_row).unwrap();
        let grouped = GroupedProver::new(
            &manifest,
            s1.clone(),
            slack.clone(),
            s2.clone(),
            catalog(pre, standalone_row).unwrap(),
        )
        .unwrap();
        let verifier = AkitaCommitmentScheme::new(grouped.batch.clone())
            .setup_verifier(&grouped.setup)
            .unwrap();
        let standalone = AkitaZkContext::new(degree, records, grouped.batch, verifier).unwrap();
        let schedules = SourceSchedules {
            s1,
            slack,
            s2,
            budget: catalog(vec![], budget_row).unwrap(),
            batch: catalog(aggregate_pre, aggregate_row).unwrap(),
        };
        let setup =
            new_prover_setup(&schedules.requirements(layouts[0].num_vars()).unwrap()).unwrap();
        let verifier = AkitaCommitmentScheme::new(schedules.batch.clone())
            .setup_verifier(&setup)
            .unwrap();
        let aggregate = aggregate_context(
            degree,
            &manifest,
            layouts,
            aggregate_cfg,
            schedules.batch,
            verifier,
        )
        .unwrap();
        for (nu_z, nu_aux) in [
            standalone.completion_dimensions().unwrap(),
            aggregate.completion_dimensions().unwrap(),
        ] {
            let (z, _) = self
                .z
                .get(&solo(PolynomialGroupLayout::new(nu_z, 1)), &[], None);
            self.aux.get(
                &ScheduleLookupKey {
                    precommitteds: vec![z.final_group],
                    ..solo(PolynomialGroupLayout::new(nu_aux, 1))
                },
                &[CompletionFp64Z26::committed_source_contract().unwrap()],
                None,
            );
        }
    }
}

/// Build this release test under the Cargo lock, then execute it directly outside
/// the lock. Set `AERIE_ZK_CATALOG_OUTPUT` to the destination directory. Set
/// `AERIE_ZK_CATALOG_REPLAN` to generate all rows without reusing the embedded ones.
#[test]
#[ignore = "offline generation of the Falcon ZK schedule catalogs"]
fn regenerate_aggregate_zk_schedules() {
    use rayon::prelude::*;

    let catalogs = Catalogs {
        wide: Rows::new(catalogs::width14),
        narrow: Rows::new(catalogs::width4),
        aggregate: Rows::new(catalogs::aggregate),
        standalone: Rows::new(catalogs::standalone),
        z: Rows::new(catalogs::completion_z),
        aux: Rows::new(catalogs::completion_aux),
    };
    let jobs = std::env::var("AKITA_SCHEDULE_GEN_JOBS").map_or(1, |jobs| jobs.parse().unwrap());
    let shapes: Vec<_> = [FalconDegree::Falcon512, FalconDegree::Falcon1024]
        .into_iter()
        .flat_map(|degree| sizes(degree).map(move |records| (degree, records)))
        .collect();
    rayon::ThreadPoolBuilder::new()
        .num_threads(jobs)
        .build()
        .unwrap()
        .install(|| {
            shapes
                .par_iter()
                .for_each(|&(degree, records)| catalogs.plan_shape(degree, records));
        });
    let output = std::env::var_os("AERIE_ZK_CATALOG_OUTPUT").unwrap();
    let dir = Path::new(&output);
    std::fs::create_dir_all(dir).unwrap();
    catalogs.wide.write(dir, "width14");
    catalogs.narrow.write(dir, "width4");
    catalogs.aggregate.write(dir, "aggregate");
    catalogs.standalone.write(dir, "standalone");
    catalogs.z.write(dir, "completion_z26");
    catalogs.aux.write(dir, "completion_aux2");
}
