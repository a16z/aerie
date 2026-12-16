//! Release PCS measurements on natively verified Falcon signatures.

use aerie_falcon::protocol::pcs::zk::FalconZkPoints;
use aerie_falcon::protocol::stage3::{Stage3Output, TERMINAL_EVALUATION_COUNT};
use aerie_falcon_witness::honest::{honest_direct_row, HonestParams};
use aerie_falcon_witness::{CompactDirectBatch, DirectParams};
use jolt_field::{ExtField, Ring, Zero};

use super::commit::signed_group;
use super::opening::physical_point;
use crate::protocol::manifest::{CommitmentManifest, GROUP_COUNT};
use crate::protocol::{openings::opening_ledger, source_tables::SourceTables, FalconDegree};
use crate::substrate::{BaseField, OpeningField};

pub(super) const SESSION: [u8; 32] = [0x42; 32];

pub(super) fn signed_batch<P: HonestParams + DirectParams>(records: usize) -> CompactDirectBatch {
    let row = |i| honest_direct_row::<P>(0xa3, i as u64).unwrap();
    #[cfg(feature = "parallel")]
    let rows: Vec<_> = {
        use rayon::prelude::*;
        (0..records).into_par_iter().map(row).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let rows: Vec<_> = (0..records).map(row).collect();
    CompactDirectBatch::from_rows(&rows)
}

pub(super) fn evaluations(
    degree: FalconDegree,
    batch: &CompactDirectBatch,
    tables: &SourceTables,
) -> (FalconZkPoints, [Vec<OpeningField>; GROUP_COUNT]) {
    let manifest = CommitmentManifest::for_batch_of(degree, batch.live_rows).unwrap();
    let stage = Stage3Output {
        point: (0..batch.padded_rows.ilog2() as usize + degree.logn())
            .map(|i| OpeningField::from_base_fn(|j| BaseField::from_u64((i + 2 * j + 2) as u64)))
            .collect(),
        terminal_evaluations: [OpeningField::zero(); TERMINAL_EVALUATION_COUNT],
    };
    let ledger = opening_ledger(degree, &stage);
    let pairs: [_; GROUP_COUNT] = std::array::from_fn(|i| {
        let group = &manifest.groups()[i];
        let opening = &ledger.groups[i];
        assert_eq!(group.role, opening.role);
        let point = physical_point(&opening.point, group.logical_cells);
        let values = signed_group(group.role, batch, tables).bench_evaluations(&point);
        (point, values)
    });
    let [(p0, e0), (p1, e1), (p2, e2), (p3, e3)] = pairs;
    ([p0, p1, p2, p3], [e0, e1, e2, e3])
}

#[cfg(feature = "pcs-bench")]
mod measurement {
    use std::fs::{self, OpenOptions};
    use std::io::Write;
    use std::process::Command;
    use std::time::{Duration, Instant};

    use aerie_falcon_native::{Falcon1024, Falcon512};
    use akita_pcs::{AkitaCommitmentScheme, BasisMode, SelectedProverOpeningData};
    use akita_types::{GroupBatchStatement, OpeningClaims, PolynomialGroupClaims};
    use akita_verifier::{AkitaVerifier, SetupMode, SetupPolicy};

    use super::{
        evaluations, signed_batch, CommitmentManifest, CompactDirectBatch, FalconDegree,
        SourceTables, SESSION,
    };
    use crate::protocol::pcs::{
        grouped::GroupedProver, serialized_commitment, verifier_group_profiles_of,
        zk::FalconZkProver,
    };
    use crate::substrate::{Width14Config, Width4Config};

    const CASE_ENV: &str = "AERIE_PCS_BENCH_CASE";

    fn verify_time(threads: usize, verify: impl FnOnce() + Send) -> Duration {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .stack_size(16 << 20)
            .build()
            .unwrap();
        pool.install(|| {
            let start = Instant::now();
            verify();
            start.elapsed()
        })
    }

    fn run_clear(
        degree: FalconDegree,
        batch: CompactDirectBatch,
        tables: SourceTables,
    ) -> Measurement {
        let records = batch.live_rows;
        let manifest = CommitmentManifest::for_batch_of(degree, records).unwrap();
        let catalog_source;
        let prover = if verifier_group_profiles_of(degree, records).is_ok() {
            catalog_source = "shipped";
            let w14 = Width14Config::catalog().unwrap();
            let w4 = Width4Config::catalog().unwrap();
            GroupedProver::new(&manifest, w14.clone(), w14.clone(), w4.clone(), w4.clone()).unwrap()
        } else {
            catalog_source = "planned";
            GroupedProver::<Width14Config, Width4Config>::plan(&manifest, None, None).unwrap()
        };
        eprintln!("setup_ready clear_catalog={catalog_source}");
        let (points, evaluations) = evaluations(degree, &batch, &tables);

        let start = Instant::now();
        let (commitments, handles) = prover.commit(&batch, &tables).unwrap();
        let commit = start.elapsed();
        eprintln!("commit_finished");
        drop(batch);
        drop(tables);
        let claims = || {
            points
                .iter()
                .zip(&evaluations)
                .zip(&commitments)
                .map(|((point, values), cm)| {
                    PolynomialGroupClaims::new(point.clone(), values.clone(), cm).unwrap()
                })
        };
        let scheme = AkitaCommitmentScheme::new(prover.batch.clone());
        let start = Instant::now();
        let opening = SelectedProverOpeningData::from_committed_claims::<Width4Config>(
            OpeningClaims::from_groups(
                claims()
                    .map(|claim| {
                        let (point, value, cm) = claim.into_parts();
                        PolynomialGroupClaims::new(point, value, cm.clone()).unwrap()
                    })
                    .collect(),
            )
            .unwrap(),
            handles.into(),
            &prover.batch,
        )
        .unwrap();
        let selection = opening.selection();
        let proof = scheme
            .batched_prove(
                &prover.setup,
                opening,
                &prover.backend,
                &SESSION,
                BasisMode::Lagrange,
            )
            .unwrap();
        let open = start.elapsed();
        eprintln!("open_finished");
        let verifier = AkitaVerifier::for_selection(
            scheme.setup_verifier(&prover.setup).unwrap(),
            prover.batch.clone(),
            selection,
            None,
            SetupMode::Check,
        )
        .unwrap();
        drop(prover);
        let statement = || {
            GroupBatchStatement::new(
                selection,
                OpeningClaims::from_groups(claims().collect()).unwrap(),
            )
            .unwrap()
        };
        let verify = || {
            verifier
                .batched_verify(
                    &proof,
                    &SESSION,
                    statement(),
                    BasisMode::Lagrange,
                    SetupPolicy::Check(None),
                )
                .unwrap();
        };
        let verify_1t = verify_time(1, verify);
        eprintln!("verify_1t_finished");
        let verify_16t = verify_time(16, verify);
        Measurement {
            commit,
            open,
            verify_1t,
            verify_16t,
            commitments: commitment_bytes(&commitments),
            proof: ProofBytes {
                opening: proof.len(),
                ..ProofBytes::default()
            },
        }
    }

    fn run_zk(
        degree: FalconDegree,
        batch: CompactDirectBatch,
        tables: SourceTables,
    ) -> Measurement {
        let prover = FalconZkProver::new(degree, batch.live_rows).unwrap();
        eprintln!("setup_ready");
        let (points, evaluations) = evaluations(degree, &batch, &tables);

        let start = Instant::now();
        let committed = prover.commit(&batch, &tables).unwrap();
        let commit = start.elapsed();
        eprintln!("commit_finished");
        drop(batch);
        drop(tables);
        let commitments = committed.commitments.clone();
        let start = Instant::now();
        let (proof, stages) = prover
            .open(committed, &points, &evaluations, &SESSION)
            .unwrap();
        let open = start.elapsed();
        eprintln!("open_finished {stages:?}");
        let verifier = prover.verifier().unwrap();
        drop(prover);
        let verify = || {
            verifier
                .verify(&SESSION, &points, &commitments, &proof)
                .unwrap();
        };
        let verify_1t = verify_time(1, verify);
        eprintln!("verify_1t_finished");
        let verify_16t = verify_time(16, verify);
        let tail = &proof.akita_zk_proof;
        let bytes = ProofBytes {
            opening: wire_size(&proof),
            pad: wire_size(&proof.pad_commitment),
            masked_prefix: wire_size(&proof.masked_prefix_narg),
            masked_values: wire_size(&proof.masked_evals) + wire_size(&proof.masked_auxiliary),
            tail: wire_size(&tail.sigma),
            completion: wire_size(&tail.completion),
            projection: wire_size(&tail.completion.packed_projection),
        };
        assert_eq!(
            bytes.opening,
            bytes.pad + bytes.masked_prefix + bytes.masked_values + bytes.tail + bytes.completion
        );
        Measurement {
            commit,
            open,
            verify_1t,
            verify_16t,
            commitments: commitment_bytes(&commitments),
            proof: bytes,
        }
    }

    fn wire_size(value: &impl serde::Serialize) -> usize {
        postcard::to_allocvec(value).unwrap().len()
    }

    fn commitment_bytes(
        commitments: &aerie_falcon::protocol::pcs::zk::FalconZkCommitments,
    ) -> usize {
        commitments
            .iter()
            .map(|cm| serialized_commitment(cm.commitment()).unwrap().len())
            .sum()
    }

    #[derive(Default)]
    struct ProofBytes {
        opening: usize,
        pad: usize,
        masked_prefix: usize,
        masked_values: usize,
        tail: usize,
        completion: usize,
        projection: usize,
    }

    struct Measurement {
        commit: Duration,
        open: Duration,
        verify_1t: Duration,
        verify_16t: Duration,
        commitments: usize,
        proof: ProofBytes,
    }

    impl Measurement {
        fn print(&self, case: &str) {
            let ms = |d: Duration| d.as_secs_f64() * 1000.0;
            println!(
            "case={case} commit_ms={:.3} open_ms={:.3} commit_plus_open_ms={:.3} verify_1t_ms={:.3} verify_16t_ms={:.3} commitments_bytes={} opening_proof_bytes={} pad_bytes={} masked_prefix_bytes={} masked_values_bytes={} tail_sigma_bytes={} completion_bytes={} projection_bytes={}",
            ms(self.commit), ms(self.open), ms(self.commit + self.open), ms(self.verify_1t), ms(self.verify_16t),
            self.commitments, self.proof.opening, self.proof.pad, self.proof.masked_prefix,
            self.proof.masked_values, self.proof.tail, self.proof.completion, self.proof.projection,
        );
        }
    }

    fn run_case(case: &str) {
        let mut fields = case.split('/');
        let degree = fields.next().unwrap();
        let records = fields.next().unwrap().parse().unwrap();
        let mode = fields.next().unwrap();
        assert!(fields.next().is_none());
        let (degree, batch) = match degree {
            "512" => (FalconDegree::Falcon512, signed_batch::<Falcon512>(records)),
            "1024" => (
                FalconDegree::Falcon1024,
                signed_batch::<Falcon1024>(records),
            ),
            _ => panic!("unknown degree in {case}"),
        };
        let tables = SourceTables::build(&batch).unwrap();
        eprintln!("witness_ready");
        let result = match mode {
            "clear" => run_clear(degree, batch, tables),
            "zk" => run_zk(degree, batch, tables),
            _ => panic!("unknown mode in {case}"),
        };
        result.print(case);
    }

    fn uptime() -> String {
        let output = Command::new("/usr/bin/uptime")
            .output()
            .expect("read uptime");
        assert!(output.status.success());
        String::from_utf8(output.stdout).unwrap().trim().to_owned()
    }

    #[test]
    #[ignore = "release-only macOS PCS measurement with isolated RSS per case"]
    fn pcs_opening_benchmark() {
        assert_eq!(std::env::consts::OS, "macos");
        assert!(
            std::hint::black_box(!cfg!(debug_assertions)),
            "build with --release"
        );
        assert!(
            std::hint::black_box(cfg!(feature = "parallel")),
            "benchmark requires parallel"
        );
        if let Ok(case) = std::env::var(CASE_ENV) {
            std::thread::Builder::new()
                .stack_size(16 << 20)
                .spawn(move || run_case(&case))
                .unwrap()
                .join()
                .unwrap();
            return;
        }

        let exe = std::env::current_exe().unwrap();
        let workspace = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let scratch = workspace.join("scratch");
        fs::create_dir_all(&scratch).unwrap();
        let mut log = OpenOptions::new()
            .create(true)
            .append(true)
            .open(scratch.join("aerie_pcs_bench_results.log"))
            .unwrap();

        // Finish both degrees' smaller cases before attempting the memory peaks.
        let cases = [
            (512, 16),
            (1024, 16),
            (512, 256),
            (512, 1024),
            (1024, 1024),
            (512, 4096),
            (512, 32768),
            (512, 65536),
            (1024, 65536),
        ];
        let filter = std::env::var("AERIE_PCS_BENCH_FILTER").ok();
        let mut selected = false;
        for (degree, records) in cases {
            for mode in ["clear", "zk"] {
                let case = format!("{degree}/{records}/{mode}");
                if filter.as_deref().is_some_and(|filter| filter != case) {
                    continue;
                }
                selected = true;
                writeln!(log, "\ncase={case} uptime_before={}", uptime()).unwrap();
                log.flush().unwrap();
                let output = Command::new("/usr/bin/time")
                    .arg("-l")
                    .arg(&exe)
                    .args([
                        "--ignored",
                        "--exact",
                        concat!(module_path!(), "::pcs_opening_benchmark")
                            .split_once("::")
                            .unwrap()
                            .1,
                        "--nocapture",
                    ])
                    .env(CASE_ENV, &case)
                    .env("RAYON_NUM_THREADS", "16")
                    .env("RAYON_STACK_SIZE", (16 << 20).to_string())
                    .output()
                    .expect("run isolated benchmark child");
                let after = uptime();
                log.write_all(&output.stdout).unwrap();
                log.write_all(&output.stderr).unwrap();
                let time_output = String::from_utf8_lossy(&output.stderr);
                if let Some(bytes) = time_output
                    .lines()
                    .find(|line| line.ends_with("maximum resident set size"))
                    .and_then(|line| line.split_whitespace().next())
                    .and_then(|value| value.parse::<u64>().ok())
                {
                    writeln!(
                        log,
                        "case={case} peak_rss_bytes={bytes} peak_rss_mib={:.3}",
                        bytes as f64 / 1_048_576.0
                    )
                    .unwrap();
                }
                let reported = String::from_utf8_lossy(&output.stdout)
                    .lines()
                    .any(|line| line.starts_with(&format!("case={case} commit_ms=")));
                writeln!(
                    log,
                    "case={case} status={} result_present={reported} uptime_after={after}",
                    output.status
                )
                .unwrap();
                log.flush().unwrap();
                if filter.is_some() {
                    assert!(
                        output.status.success() && reported,
                        "benchmark case {case} failed"
                    );
                }
            }
        }
        assert!(selected, "no PCS benchmark case matched {filter:?}");
    }
}
