//! Release benchmarks for the transport-to-verifier aggregate APIs.

use std::process::Command;
use std::time::{Duration, Instant};

use aerie_falcon::protocol::pcs::aggregate_zk::{
    verify_aggregate_zk_measured, FalconAggregateZkProof,
};
use aerie_falcon_native::{Falcon1024, Falcon512};
use aerie_falcon_witness::honest::{honest_aggregation, HonestParams, SaltMode as FixtureSalt};
use akita_zk_verifier::measure_verification;

use super::aggregate_zk::{prove_aggregate_zk_measured, FalconAggregateZkSetup};
use super::{serialized_commitment, FalconAggregateSetup};
use crate::protocol::transport::{prove_aggregate_measured_with_mode, verify_aggregate_measured};
use crate::{AggregationParams, SaltMode};

#[test]
#[ignore = "run each case as a separate process via the benchmark driver"]
fn full_aggregate_case() {
    let case = std::env::var("AERIE_AGGREGATE_CASE").expect("kind:degree:records");
    let mut fields = case.split(':');
    let kind = fields.next().unwrap();
    let degree = fields.next().unwrap();
    let records = fields.next().unwrap().parse().unwrap();
    assert!(fields.next().is_none());
    let worker = rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .stack_size(16 << 20)
        .build()
        .unwrap();
    worker.install(|| match degree {
        "512" => run::<Falcon512>(kind, records),
        "1024" => run::<Falcon1024>(kind, records),
        _ => panic!("unknown Falcon degree"),
    });
}

#[test]
#[ignore = "release Balanced projection timing"]
fn balanced_projection_cost() {
    use aerie_falcon::protocol::projection::balanced::{
        BalancedCores, BalancedProfile, MASK_CELLS, NONCE_BYTES,
    };
    use aerie_falcon::protocol::projection::profile::Geometry;
    use aerie_falcon::protocol::FalconDegree;
    use jolt_field::Ring as _;

    use crate::substrate::OpeningField as E;

    let worker = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    worker.install(|| {
        for (degree, records) in [
            (FalconDegree::Falcon512, 16),
            (FalconDegree::Falcon512, 65_536),
            (FalconDegree::Falcon1024, 65_536),
        ] {
            let geometry = Geometry::new(degree, records).unwrap();
            let profile = BalancedProfile::new(degree, records).unwrap();
            let lambda: [E; MASK_CELLS] = std::array::from_fn(|i| E::from_u64(i as u64 + 2));
            let coefficient = vec![E::from_u64(23); geometry.logn + geometry.record_bits];
            let slack = vec![E::from_u64(29); 2 + geometry.record_bits];
            let elapsed = std::array::from_fn::<_, 7, _>(|i| {
                let start = Instant::now();
                let cores =
                    BalancedCores::derive(&[i as u8; NONCE_BYTES], &geometry, records, profile);
                std::hint::black_box(cores.weights_at(
                    &geometry,
                    profile,
                    &lambda,
                    &coefficient,
                    &slack,
                ));
                start.elapsed()
            });
            let mut elapsed = elapsed;
            elapsed.sort_unstable();
            eprintln!(
                "balanced_1t degree={} records={records} median_ms={:.3} samples={:?}",
                degree.degree(),
                ms(elapsed[3]),
                elapsed.map(ms)
            );
        }
    });
}

fn run<P: AggregationParams + HonestParams>(kind: &str, records: usize) {
    let start = Instant::now();
    let (statement, witness) =
        honest_aggregation::<P>(records, 0xcaaa, FixtureSalt::PerRecord).unwrap();
    eprintln!("fixture_ms={:.3}", ms(start.elapsed()));
    let start = Instant::now();
    match kind {
        "clear" => {
            let shipped = FalconAggregateSetup::<P>::supports(records);
            let setup = if shipped {
                FalconAggregateSetup::<P>::new(records)
            } else {
                FalconAggregateSetup::<P>::new_planned(records)
            }
            .unwrap();
            eprintln!(
                "setup_ms={:.3} catalog={}",
                ms(start.elapsed()),
                if shipped { "shipped" } else { "planned" }
            );
            cpu("before");
            let (proof, metrics) = prove_aggregate_measured_with_mode(
                &setup,
                &statement,
                &witness,
                SaltMode::PerRecord,
            )
            .unwrap();
            cpu("after");
            eprintln!(
                "prove_ms={:.3} clear_metrics={metrics:?}",
                metrics.total_ns as f64 / 1e6
            );
            let protocol = metrics.protocol;
            eprintln!(
                "bytes_total={} bytes_salts={} bytes_roots={} bytes_pcs={}",
                proof.len(),
                40 * records,
                protocol.commitment_bytes,
                protocol.pcs_proof_bytes
            );
            verify_times(|| {
                verify_aggregate_measured(setup.verifier(), &statement, &proof)
                    .unwrap()
                    .1
            });
        }
        "zk" => {
            let setup = FalconAggregateZkSetup::<P>::new(records).unwrap();
            let verifier = setup.verifier().unwrap();
            eprintln!("setup_ms={:.3}", ms(start.elapsed()));
            cpu("before");
            let start = Instant::now();
            let (proof, metrics) =
                prove_aggregate_zk_measured(&setup, &statement, &witness).unwrap();
            let elapsed = start.elapsed();
            cpu("after");
            eprintln!("prove_ms={:.3} zk_metrics={metrics:?}", ms(elapsed));
            zk_bytes(&proof, records);
            verify_times(|| {
                let (result, akita) = measure_verification(|| {
                    verify_aggregate_zk_measured(&verifier, &statement, &proof)
                });
                (result.unwrap(), akita)
            });
        }
        _ => panic!("unknown aggregate kind"),
    }
}

fn cpu(checkpoint: &str) {
    let output = Command::new("/bin/ps")
        .args(["-o", "utime=", "-p", &std::process::id().to_string()])
        .output()
        .unwrap();
    assert!(output.status.success());
    eprintln!(
        "process_user_cpu_{checkpoint}={}",
        String::from_utf8_lossy(&output.stdout).trim()
    );
}

fn ms(elapsed: Duration) -> f64 {
    elapsed.as_secs_f64() * 1_000.0
}

fn verify_times<M: std::fmt::Debug + Send>(verify: impl Fn() -> M + Send + Sync) {
    for threads in [1, 16] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .stack_size(16 << 20)
            .build()
            .unwrap();
        let mut samples = pool.install(|| {
            verify();
            std::array::from_fn::<_, 5, _>(|_| {
                let start = Instant::now();
                let metrics = verify();
                (start.elapsed(), metrics)
            })
        });
        samples.sort_unstable_by_key(|(elapsed, _)| *elapsed);
        eprintln!(
            "verify_{threads}t_min_ms={:.3} verify_{threads}t_median_ms={:.3} samples_ms={:?}",
            ms(samples[0].0),
            ms(samples[2].0),
            samples.each_ref().map(|sample| ms(sample.0))
        );
        eprintln!("verify_{threads}t_breakdown={:?}", samples[2].1);
    }
}

fn zk_bytes(proof: &FalconAggregateZkProof, records: usize) {
    // The typed API derives these lengths from its statement and setup. Count
    // canonical field/payload bytes and postcard for the pinned Akita ZK tail.
    let roots: usize = proof.commitments[..4]
        .iter()
        .map(|cm| serialized_commitment(cm.commitment()).unwrap().len())
        .sum();
    let mask = serialized_commitment(proof.commitments[4].commitment())
        .unwrap()
        .len();
    let nonce = proof.nonce.len();
    let rice = proof.projection.len();
    let stages = 16 * proof.masked_aerie.len();
    let salts = 40 * records;
    let pad = proof.pad_commitment.run_salt.len() + 8 * proof.pad_commitment.payload.len();
    let prefix = proof.masked_prefix.len();
    let auxiliary = 16 * proof.masked_auxiliary.len();
    let sigma = postcard::to_allocvec(&proof.akita_zk.sigma).unwrap().len();
    let completion = postcard::to_allocvec(&proof.akita_zk.completion)
        .unwrap()
        .len();
    let total = salts
        + roots
        + mask
        + nonce
        + rice
        + stages
        + pad
        + prefix
        + auxiliary
        + sigma
        + completion;
    eprintln!(
        "bytes_payload_total={total} bytes_salts={salts} bytes_roots={roots} bytes_mask={mask} bytes_nonce={nonce} bytes_rice={rice} bytes_aerie_stages_and_mask_reduction={stages} bytes_pad={pad} bytes_prefix={prefix} bytes_auxiliary={auxiliary} bytes_sigma={sigma} bytes_completion={completion} bytes_completion_opening={}",
        proof.akita_zk.completion.opening_proof.proof_bytes.len()
    );
}
