//! Release measurement of clear Falcon-512 PCS openings on signed witnesses.

use std::time::Instant;

use aerie_falcon::protocol::stage3::{Stage3Output, TERMINAL_EVALUATION_COUNT};
use aerie_falcon_native::Falcon512;
use aerie_falcon_witness::{honest::honest_direct_row, CompactDirectBatch};
use akita_params::lagrange_weights;
use akita_pcs::BasisMode;
use akita_types::{GroupBatchStatement, OpeningClaims, PolynomialGroupClaims};
use akita_verifier::SetupPolicy;
use jolt_field::{ExtField, Ring, Zero};

use super::{
    commit::{commit_group, signed_group},
    opening::{open_groups, physical_point, OpeningGroup},
    ProverCore,
};
use crate::protocol::{openings::opening_ledger, source_tables::SourceTables, FalconDegree};
use crate::substrate::{BaseField, OpeningField};

const SESSION: [u8; 32] = [0x42; 32];

fn ext_point(num_vars: usize) -> Vec<OpeningField> {
    (0..num_vars)
        .map(|i| OpeningField::from_base_fn(|j| BaseField::from_u64((i + 2 * j + 2) as u64)))
        .collect()
}

#[test]
#[ignore = "release PCS timing measurement"]
fn clear_falcon512_openings() {
    let degree = FalconDegree::Falcon512;
    for records in [16, 64, 256, 1024] {
        let rows = (0..records)
            .map(|i| honest_direct_row::<Falcon512>(0xa3, i as u64).unwrap())
            .collect::<Vec<_>>();
        let batch = CompactDirectBatch::from_rows(&rows);
        let tables = SourceTables::build(&batch).unwrap();
        let setup = ProverCore::new(degree, records).unwrap();
        let verifier = setup.verifier().unwrap();
        let (precommitteds, final_group, selection) =
            super::verifier_group_profiles_of(degree, records).unwrap();
        assert_eq!(precommitteds.len(), 3);
        assert_eq!(final_group.group.num_polynomials(), 3);

        // Use the production claim layout, then evaluate claims for this point.
        let stage = Stage3Output {
            point: ext_point(records.ilog2() as usize + degree.logn()),
            terminal_evaluations: [OpeningField::zero(); TERMINAL_EVALUATION_COUNT],
        };
        let ledger = opening_ledger(degree, &stage);
        let groups = setup.manifest.groups();
        let cells: Vec<_> = groups
            .iter()
            .map(|group| signed_group(group.role, &batch, &tables))
            .collect();
        let points_and_values: Vec<_> = groups
            .iter()
            .zip(&cells)
            .zip(ledger.groups)
            .map(|((group, source), opening)| {
                assert_eq!(group.role, opening.role);
                let point = physical_point(&opening.point, group.logical_cells);
                let weights = lagrange_weights(&point).unwrap();
                let values = source
                    .polynomials()
                    .unwrap()
                    .iter()
                    .map(|poly| {
                        poly.field_coeffs()
                            .iter()
                            .zip(&weights)
                            .fold(OpeningField::zero(), |acc, (cell, weight)| {
                                acc + weight.mul_base(*cell)
                            })
                    })
                    .collect::<Vec<_>>();
                (point, values)
            })
            .collect();

        let commit = |(group, cells): (_, &_)| commit_group(&setup, group, cells).unwrap();
        let roles_and_cells: Vec<_> = groups.iter().map(|group| group.role).zip(&cells).collect();
        let start = Instant::now();
        #[cfg(feature = "parallel")]
        let committed = {
            use rayon::prelude::*;
            roles_and_cells
                .into_par_iter()
                .map(commit)
                .collect::<Vec<_>>()
        };
        #[cfg(not(feature = "parallel"))]
        let committed = roles_and_cells.into_iter().map(commit).collect::<Vec<_>>();
        let commit_time = start.elapsed();
        let commitments: Vec<_> = committed
            .iter()
            .map(|group| group.committed.clone())
            .collect();
        let commitment_bytes: usize = committed.iter().map(|group| group.payload.len()).sum();
        let openings: Vec<_> = committed
            .into_iter()
            .zip(&points_and_values)
            .map(|(group, (point, values))| OpeningGroup {
                committed: group.committed,
                handle: group.handle,
                point: point.clone(),
                values: values.clone(),
            })
            .collect();
        let start = Instant::now();
        let proof = open_groups(openings, &setup, &SESSION).unwrap();
        let open_time = start.elapsed();

        let verify = || {
            let claims = OpeningClaims::from_groups(
                points_and_values
                    .iter()
                    .zip(&commitments)
                    .map(|((point, values), group)| {
                        PolynomialGroupClaims::new(point.clone(), values.clone(), group).unwrap()
                    })
                    .collect(),
            )
            .unwrap();
            let statement = GroupBatchStatement::new(selection, claims).unwrap();
            let start = Instant::now();
            verifier
                .batched_verify(
                    &proof,
                    &SESSION,
                    statement,
                    BasisMode::Lagrange,
                    SetupPolicy::Check(None),
                )
                .unwrap();
            start.elapsed()
        };
        #[cfg(feature = "parallel")]
        let single = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(verify);
        #[cfg(not(feature = "parallel"))]
        let single = verify();
        let multi = verify();
        println!(
            "{records}: clear commit {:.3} ms, open {:.3} ms, verify 1T {:.3} ms, verify MT {:.3} ms, commitments {commitment_bytes} bytes, opening {} bytes",
            commit_time.as_secs_f64() * 1e3,
            open_time.as_secs_f64() * 1e3,
            single.as_secs_f64() * 1e3,
            multi.as_secs_f64() * 1e3,
            proof.len(),
        );
    }
}
