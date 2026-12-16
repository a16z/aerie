//! Public parameters and accepted output encoding for Balanced masked projections.

use aerie_keccak::CShake256;
use jolt_field::{Ring as _, Zero as _};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::codec::{decode_codes, encode_codes, unzigzag, zigzag, CodecError};
use super::cores::{
    derive_rows, indexed_core_prefix, Core, CoreContext, CoreId, Leg, TERMINAL_GROUP,
};
use super::predicates::{centered, norm_predicate};
use super::profile::{CoreDistribution, Geometry, FALCON_Q, NORM_GROUPS};
use super::reverse::{backward_add, backward_contract, backward_into_rest, backward_keep};
use crate::protocol::algebra::eq_table;
use crate::protocol::FalconDegree;
use crate::substrate::{BaseField as F, OpeningField as E};
use crate::{AggregationError, MalformedProof};

pub const NORM_ROWS: usize = 180;
pub const RESIDUAL_ROWS: usize = 45;
pub const NORM_WIDTH: usize = 48;
pub const NORM_LAYERS: usize = 3;
pub const RESIDUAL_LAYERS: usize = 3;
pub const RESIDUAL_RADIUS: u8 = 4;
#[doc(hidden)]
pub const NORM_CHANNELS: usize = NORM_GROUPS * NORM_WIDTH;
#[doc(hidden)]
pub const FIRST_CHANNELS: usize = NORM_CHANNELS + RESIDUAL_ROWS;
pub const MASK_VARS: usize = 8;
pub const MASK_CELLS: usize = 1 << MASK_VARS;
pub const NORM_SIGN: usize = NORM_ROWS + RESIDUAL_ROWS;
pub const RESIDUAL_SIGN: usize = NORM_SIGN + 1;
pub const NONCE_BYTES: usize = 48;
pub const MAX_ATTEMPTS: usize = 128;

const PROFILE_LABEL: &[u8] = b"aerie/falcon/zk/v1/projection/balanced/row-stream-v1";
const CORE_LABEL: &[u8] = b"aerie/falcon/zk/v1/projection/balanced/core";

/// Padded record count at which the full shift bounds are certified.
pub const SHIFT_BOUND_RECORDS: usize = 1 << 16;

/// Least integer `t` with `t^2 >= bound^2 records / SHIFT_BOUND_RECORDS`.
fn scaled_shift_bound(bound: u64, records: usize) -> u64 {
    assert!(records <= SHIFT_BOUND_RECORDS);
    let full = u128::from(bound).pow(2) * records as u128;
    let square = full.div_ceil(SHIFT_BOUND_RECORDS as u128);
    let root = square.isqrt();
    let root = if root * root < square { root + 1 } else { root };
    u64::try_from(root).expect("scaled shift bound fits u64")
}

/// Fixed parameters for any supported padded batch of the selected degree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BalancedProfile {
    pub norm_radices: [usize; NORM_LAYERS + 1],
    pub residual_radices: [usize; RESIDUAL_LAYERS],
    pub norm_shift_bound: u64,
    pub residual_shift_bound: u64,
    pub norm_sigma: u64,
    pub residual_sigma: u64,
    pub norm_cap: u128,
    pub residual_box: u64,
    pub max_rice_bytes: usize,
}

impl BalancedProfile {
    /// Both legs use the same low record bits. Allocate the high bits to
    /// successive cores up to their certified maxima, retaining radix-one
    /// cores for every block that receives zero bits.
    pub fn new(
        degree: FalconDegree,
        padded_records: usize,
    ) -> Result<Self, crate::UnsupportedBatch> {
        let geometry = Geometry::new(degree, padded_records)?;
        let max_norm_bits = [
            5,
            if degree == FalconDegree::Falcon512 {
                5
            } else {
                6
            },
            4,
        ];
        let max_residual_bits = [
            7,
            if degree == FalconDegree::Falcon512 {
                7
            } else {
                8
            },
        ];
        let [n2, n3, n4] = high_radices(geometry.rest_bits, max_norm_bits);
        let [z2, z3] = high_radices(geometry.rest_bits, max_residual_bits);
        let (
            full_norm_shift_bound,
            full_residual_shift_bound,
            norm_sigma,
            residual_sigma,
            norm_cap,
            residual_box,
            max_rice_bytes,
        ) = match degree {
            FalconDegree::Falcon512 => (
                13_266_281_662,
                13_709_280_044_970,
                19_899_422_493,
                27_418_560_089_940,
                103_352_611_059_832_641_447_789,
                137_092_800_449_700,
                1_125,
            ),
            FalconDegree::Falcon1024 => (
                19_061_556_364,
                39_396_423_297_682,
                28_592_334_546,
                78_792_846_595_364,
                213_373_136_240_290_491_816_276,
                393_964_232_976_820,
                1_146,
            ),
        };
        // The shift bounds are 2^-133 moment bounds on the honest projections
        // of a full batch of SHIFT_BOUND_RECORDS records. Both moment bounds
        // are linear in the source energy bound, which is linear in the
        // padded record count. Hence T^2 N / SHIFT_BOUND_RECORDS bounds a
        // batch of N padded records with the same probability. The widths,
        // cap and box stay those of the full batch.
        let norm_shift_bound = scaled_shift_bound(full_norm_shift_bound, geometry.records);
        let residual_shift_bound = scaled_shift_bound(full_residual_shift_bound, geometry.records);
        Ok(Self {
            norm_radices: [4096, n2, n3, n4],
            residual_radices: [2048, z2, z3],
            norm_shift_bound,
            residual_shift_bound,
            norm_sigma,
            residual_sigma,
            norm_cap,
            residual_box,
            max_rice_bytes,
        })
    }

    /// The version label binds the source layout, sampler, and encoding.
    /// The numeric fields bind the realized profile and all of its caps.
    #[must_use]
    pub fn binding_bytes(self) -> Vec<u8> {
        let mut bytes = PROFILE_LABEL.to_vec();
        for value in [
            NORM_GROUPS,
            NORM_LAYERS,
            NORM_WIDTH,
            NORM_ROWS,
            RESIDUAL_LAYERS,
            RESIDUAL_ROWS,
            usize::from(RESIDUAL_RADIUS),
            MASK_VARS,
            NORM_SIGN,
            RESIDUAL_SIGN,
            NONCE_BYTES,
            MAX_ATTEMPTS,
            self.max_rice_bytes,
        ]
        .into_iter()
        .chain(self.norm_radices)
        .chain(self.residual_radices)
        {
            bytes.extend_from_slice(&(value as u64).to_le_bytes());
        }
        for value in [
            FALCON_Q,
            self.norm_shift_bound,
            self.residual_shift_bound,
            self.norm_sigma,
            self.residual_sigma,
            self.residual_box,
        ] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes.extend_from_slice(&self.norm_cap.to_le_bytes());
        bytes
    }
}

fn high_radices<const N: usize>(mut remaining: usize, max_bits: [usize; N]) -> [usize; N] {
    let radices = max_bits.map(|max| {
        let bits = remaining.min(max);
        remaining -= bits;
        1 << bits
    });
    debug_assert_eq!(remaining, 0);
    radices
}

/// Accepted field outputs. The wire encodes the residual quotients.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BalancedOutputs {
    pub y: [F; NORM_ROWS],
    pub z: [F; RESIDUAL_ROWS],
}

impl BalancedOutputs {
    #[must_use]
    pub fn check_caps(&self, profile: BalancedProfile) -> bool {
        let q = i128::from(FALCON_Q);
        let bound = u128::from(FALCON_Q) * u128::from(profile.residual_box);
        norm_predicate(&self.y, profile.norm_cap)
            && self.z.iter().all(|&value| {
                let value = centered(value);
                value.unsigned_abs() <= bound && value % q == 0
            })
    }

    pub fn encode(&self, profile: BalancedProfile) -> Result<Vec<u8>, AggregationError> {
        if !self.check_caps(profile) {
            return Err(MalformedProof::ProjectionEncoding.into());
        }
        let y = self.y.map(|value| zigzag(centered(value)));
        let z = self
            .z
            .map(|value| zigzag(centered(value) / i128::from(FALCON_Q)));
        let mut bytes = Vec::new();
        encode_codes(&y, &z, &mut bytes);
        debug_assert!(bytes.len() <= profile.max_rice_bytes);
        Ok(bytes)
    }

    /// Decode one bounded canonical Rice section and check both public caps.
    /// The caller binds the bytes consumed and checks the enclosing frame.
    pub fn decode(reader: &mut &[u8], profile: BalancedProfile) -> Result<Self, AggregationError> {
        let mut rest = *reader;
        let decode = || MalformedProof::ProjectionEncoding;
        let (y_codes, z_codes) =
            decode_codes::<NORM_ROWS, RESIDUAL_ROWS>(&mut rest, profile.max_rice_bytes)
                .map_err(|_: CodecError| decode())?;
        let mut y = [F::from_u64(0); NORM_ROWS];
        let mut z = [F::from_u64(0); RESIDUAL_ROWS];
        let norm_box = profile.norm_cap.isqrt() as u64;
        for (value, code) in y.iter_mut().zip(y_codes) {
            *value = unzigzag(code, norm_box, 1).ok_or_else(decode)?;
        }
        for (value, code) in z.iter_mut().zip(z_codes) {
            *value = unzigzag(code, profile.residual_box, FALCON_Q).ok_or_else(decode)?;
        }
        let outputs = Self { y, z };
        if !outputs.check_caps(profile) {
            return Err(decode().into());
        }
        *reader = rest;
        Ok(outputs)
    }
}

/// The four independent norm branches, their shared terminal core, and the
/// three residual cores. Core columns use the incoming channel as low digit.
pub struct BalancedCores {
    pub norm: [[Core; NORM_LAYERS]; NORM_GROUPS],
    pub terminal: Core,
    pub residual: [Core; RESIDUAL_LAYERS],
}

impl BalancedCores {
    #[must_use]
    pub fn derive(
        seed: &[u8; NONCE_BYTES],
        geometry: &Geometry,
        live_rows: usize,
        profile: BalancedProfile,
    ) -> Self {
        let context = CoreContext {
            seed,
            degree: geometry.degree,
            live_rows,
            records: geometry.records,
        };
        let norm = std::array::from_fn(|group| {
            std::array::from_fn(|layer| {
                let incoming = if layer == 0 { 1 } else { NORM_WIDTH };
                derive_core(
                    &context,
                    CoreId {
                        leg: Leg::Norm,
                        group: group as u8,
                        layer: (layer + 1) as u8,
                    },
                    NORM_WIDTH,
                    incoming * profile.norm_radices[layer],
                    &profile.norm_radices,
                )
            })
        });
        let terminal = derive_core(
            &context,
            CoreId {
                leg: Leg::Norm,
                group: TERMINAL_GROUP,
                layer: (NORM_LAYERS + 1) as u8,
            },
            NORM_ROWS,
            NORM_GROUPS * NORM_WIDTH * profile.norm_radices[NORM_LAYERS],
            &profile.norm_radices,
        );
        let residual = std::array::from_fn(|layer| {
            let incoming = if layer == 0 { 1 } else { RESIDUAL_ROWS };
            derive_core(
                &context,
                CoreId {
                    leg: Leg::Residual,
                    group: 0,
                    layer: (layer + 1) as u8,
                },
                RESIDUAL_ROWS,
                incoming * profile.residual_radices[layer],
                &profile.residual_radices,
            )
        });
        Self {
            norm,
            terminal,
            residual,
        }
    }

    /// The later-core transpose in (high record, first channel) order.
    #[doc(hidden)]
    #[must_use]
    pub fn channel_weights(&self, geometry: &Geometry, lambda: &[E; MASK_CELLS]) -> Vec<E> {
        let terminal = backward_keep(&self.terminal, &lambda[..NORM_ROWS]);
        let mut out = vec![E::zero(); geometry.rest_size() * FIRST_CHANNELS];
        for (group, branch) in self.norm.iter().enumerate() {
            let weights: Vec<_> = terminal
                .as_chunks::<NORM_CHANNELS>()
                .0
                .iter()
                .flat_map(|fiber| &fiber[group * NORM_WIDTH..][..NORM_WIDTH])
                .copied()
                .collect();
            let weights = backward_keep(&branch[2], &weights);
            backward_into_rest::<FIRST_CHANNELS>(
                &branch[1],
                &weights,
                &mut out,
                group * NORM_WIDTH,
                NORM_WIDTH,
            );
        }
        let weights = backward_keep(&self.residual[2], &lambda[NORM_ROWS..NORM_SIGN]);
        backward_into_rest::<FIRST_CHANNELS>(
            &self.residual[1],
            &weights,
            &mut out,
            NORM_CHANNELS,
            RESIDUAL_ROWS,
        );
        out
    }

    /// Contract the remaining channel weights into the low coefficient domain.
    #[doc(hidden)]
    #[must_use]
    pub fn coefficient_weights(&self, geometry: &Geometry, channels: &[E]) -> [Vec<E>; 2] {
        let mut norm = vec![E::zero(); self.norm[0][0].cols()];
        for (group, branch) in self.norm.iter().enumerate() {
            backward_add(
                &branch[0],
                &channels[group * NORM_WIDTH..][..NORM_WIDTH],
                &mut norm,
            );
        }
        let s1 = norm
            .chunks_exact(2 * geometry.n)
            .flat_map(|row| row[..geometry.n].iter().copied())
            .collect();
        let delta = backward_keep(&self.residual[0], &channels[NORM_CHANNELS..]);
        [s1, delta]
    }

    /// Materialize first-core transpose weights in the stage's high-record,
    /// coefficient (or slack slot), low-record bit order.
    #[must_use]
    pub fn stage_weights(&self, geometry: &Geometry, lambda: &[E; MASK_CELLS]) -> [Vec<E>; 3] {
        let terminal = backward_keep(&self.terminal, &lambda[..NORM_ROWS]);
        let fiber_cols = geometry.low_records() * (geometry.n + 4);
        let mut y = vec![E::zero(); fiber_cols * geometry.rest_size()];
        for (group, branch) in self.norm.iter().enumerate() {
            let weights: Vec<_> = terminal
                .as_chunks::<{ NORM_GROUPS * NORM_WIDTH }>()
                .0
                .iter()
                .flat_map(|block| block[group * NORM_WIDTH..][..NORM_WIDTH].iter().copied())
                .collect();
            let weights = backward_keep(&branch[2], &weights);
            let weights = backward_keep(&branch[1], &weights);
            let core = &branch[0];
            let entries = core
                .entries()
                .chunks_exact(core.cols())
                .flat_map(|row| row.chunks_exact(2 * geometry.n))
                .flat_map(|record| record[..geometry.n + 4].iter().copied())
                .collect();
            let active = Core {
                rows: core.rows(),
                cols: fiber_cols,
                entries,
            };
            backward_add(&active, &weights, &mut y);
        }
        let z = self
            .residual
            .iter()
            .rev()
            .fold(lambda[NORM_ROWS..NORM_SIGN].to_vec(), |weights, core| {
                backward_keep(core, &weights)
            });
        let high_rows = geometry.rest_size();
        let s1 = |i: usize| {
            let (low_cells, high) = (i / high_rows, i % high_rows);
            let (low, col) = (low_cells / geometry.n, low_cells % geometry.n);
            y[fiber_cols * high + (geometry.n + 4) * low + col]
        };
        let slack = |i: usize| {
            let (low_slots, high) = (i / high_rows, i % high_rows);
            let (low, slot) = (low_slots / 4, low_slots % 4);
            y[fiber_cols * high + (geometry.n + 4) * low + geometry.n + slot]
        };
        let residual = |i: usize| z[2048 * (i % high_rows) + i / high_rows];
        [
            table(geometry.n * geometry.records, s1),
            table(4 * geometry.records, slack),
            table(geometry.n * geometry.records, residual),
        ]
    }

    /// Evaluate the public transposed weights at the coefficient and slack
    /// points. Their order is `[w_S1, w_e, w_Delta]`. First contract the
    /// high record coordinates into the later cores, then evaluate the
    /// appropriate lane of the first cores at the low coordinates.
    #[must_use]
    pub fn weights_at(
        &self,
        geometry: &Geometry,
        profile: BalancedProfile,
        lambda: &[E; MASK_CELLS],
        coefficient_point: &[E],
        slack_point: &[E],
    ) -> [E; 3] {
        let split = geometry.low_record_bits;
        let s1_split = geometry.logn + split;
        let slack_split = 2 + split;
        let (s1_low, s1_high) = coefficient_point.split_at(s1_split);
        let (slack_low, slack_high) = slack_point.split_at(slack_split);
        let n = geometry.n;
        let s1_eq = eq_table(s1_low);
        let slack_eq = eq_table(slack_low);
        let norm_at = |low_eq: &[E], high: &[E], lane_offset: usize, width: usize| {
            let blocks = radix_weights(high, &profile.norm_radices[1..]);
            let terminal = backward_contract(&self.terminal, &lambda[..NORM_ROWS], &blocks[2]);
            let mut value = E::zero();
            for (branch, terminal) in self.norm.iter().zip(terminal.as_chunks::<NORM_WIDTH>().0) {
                let third = backward_contract(&branch[2], terminal, &blocks[1]);
                let second = backward_contract(&branch[1], &third, &blocks[0]);
                let first = backward_keep(&branch[0], &second);
                for (lanes, weights) in first.chunks_exact(2 * n).zip(low_eq.chunks_exact(width)) {
                    value += dot(weights, &lanes[lane_offset..][..width]);
                }
            }
            value
        };
        let s1 = norm_at(&s1_eq, s1_high, 0, n);
        let slack = norm_at(&slack_eq, slack_high, n, 4);
        let residual_blocks = radix_weights(s1_high, &profile.residual_radices[1..]);
        let terminal = backward_contract(
            &self.residual[2],
            &lambda[NORM_ROWS..NORM_SIGN],
            &residual_blocks[1],
        );
        let second = backward_contract(&self.residual[1], &terminal, &residual_blocks[0]);
        let residual = dot(&s1_eq, &backward_keep(&self.residual[0], &second));
        [s1, slack, residual]
    }
}

fn table(len: usize, value: impl Fn(usize) -> E + Sync + Send) -> Vec<E> {
    #[cfg(feature = "parallel")]
    if len >= crate::protocol::PARALLEL_MIN_WORK {
        return (0..len).into_par_iter().map(value).collect();
    }
    (0..len).map(value).collect()
}

fn radix_weights(mut point: &[E], radices: &[usize]) -> Vec<Vec<E>> {
    let blocks = radices
        .iter()
        .map(|radix| {
            let (block, remaining) = point.split_at(radix.ilog2() as usize);
            point = remaining;
            eq_table(block)
        })
        .collect();
    debug_assert_eq!(point, []);
    blocks
}

fn dot(left: &[E], right: &[E]) -> E {
    debug_assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .fold(E::zero(), |sum, (&a, &b)| sum + a * b)
}

fn derive_core(
    context: &CoreContext<'_>,
    id: CoreId,
    rows: usize,
    cols: usize,
    radices: &[usize],
) -> Core {
    let prefix = indexed_core_prefix(CORE_LABEL, context, id, rows, cols, radices);
    let mut stream = CShake256::new(b"", CORE_LABEL);
    stream.update(&prefix);
    // The row suffix is LE64(row). Each row consumes the bit pairs or
    // accepted nibbles of its own cSHAKE stream in low-bit-first order.
    let distribution = match id.leg {
        Leg::Norm => CoreDistribution::TernaryQuarterHalfQuarter,
        Leg::Residual => CoreDistribution::UniformSymmetric {
            bound: RESIDUAL_RADIUS,
        },
    };
    derive_rows(&stream, rows, cols, distribution)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn balanced_row_streams_match_scalar_cshake_across_blocks() {
        let context = CoreContext {
            seed: &[0x6f; NONCE_BYTES],
            degree: FalconDegree::Falcon512,
            live_rows: 11,
            records: 16,
        };
        let (rows, cols) = (11, 973);
        for leg in [Leg::Norm, Leg::Residual] {
            let id = CoreId {
                leg,
                group: 0,
                layer: 1,
            };
            let radices = [4096, 4, 1];
            let core = derive_core(&context, id, rows, cols, &radices);
            let prefix = indexed_core_prefix(CORE_LABEL, &context, id, rows, cols, &radices);
            for row in 0..rows {
                let mut xof = CShake256::new(b"", CORE_LABEL);
                xof.update(&prefix);
                xof.update(&(row as u64).to_le_bytes());
                let mut reference = xof.finalize_xof();
                let mut expected = Vec::new();
                while expected.len() < cols {
                    let mut byte = [0_u8; 1];
                    reference.read(&mut byte);
                    let byte = byte[0];
                    if leg == Leg::Norm {
                        for pair in 0..4 {
                            expected.push(
                                ((byte >> (2 * pair)) & 1) as i8
                                    + ((byte >> (2 * pair + 1)) & 1) as i8
                                    - 1,
                            );
                        }
                    } else {
                        for nibble in [byte & 15, byte >> 4] {
                            if nibble < 9 {
                                expected.push(nibble as i8 - 4);
                            }
                        }
                    }
                }
                assert_eq!(core.row(row), &expected[..cols]);
            }
        }
    }

    #[test]
    fn radices_cover_each_canonical_batch_without_exceeding_certified_widths() {
        for (degree, norm, residual) in [
            (
                FalconDegree::Falcon512,
                [4096, 32, 32, 16],
                [2048, 128, 128],
            ),
            (
                FalconDegree::Falcon1024,
                [4096, 32, 64, 16],
                [2048, 128, 256],
            ),
        ] {
            let max = BalancedProfile::new(degree, 1 << 16).unwrap();
            assert_eq!(max.norm_radices, norm);
            assert_eq!(max.residual_radices, residual);
            for exponent in degree.padded_records(1).unwrap().ilog2()..=16 {
                let records = 1 << exponent;
                let profile = BalancedProfile::new(degree, records).unwrap();
                assert_eq!(
                    profile.norm_radices.iter().product::<usize>(),
                    2 * degree.degree() * records
                );
                assert_eq!(
                    profile.residual_radices.iter().product::<usize>(),
                    degree.degree() * records
                );
                assert!(profile
                    .norm_radices
                    .iter()
                    .zip(norm)
                    .all(|(&n, bound)| n <= bound));
                assert!(profile
                    .residual_radices
                    .iter()
                    .zip(residual)
                    .all(|(&n, bound)| n <= bound));
            }
        }
    }

    #[test]
    fn transpose_evaluation_matches_dense_weights_at_distinct_stage_points() {
        for degree in [FalconDegree::Falcon512, FalconDegree::Falcon1024] {
            let geometry = Geometry::new(degree, 16).unwrap();
            let profile = BalancedProfile::new(degree, geometry.records).unwrap();
            let cores = BalancedCores::derive(&[11; NONCE_BYTES], &geometry, 11, profile);
            let lambda = std::array::from_fn(|i| E::from_u64(i as u64 + 2));
            let [s1, slack, residual] = cores.stage_weights(&geometry, &lambda);
            let s1_split = geometry.logn + geometry.low_record_bits;
            let slack_split = 2 + geometry.low_record_bits;
            let s1_point: Vec<_> = (0..s1.len().ilog2())
                .map(|i| E::from_u64(u64::from(i) + 2))
                .collect();
            let slack_point: Vec<_> = (0..slack.len().ilog2())
                .map(|i| E::from_u64(u64::from(i) + 40))
                .collect();
            let stage_eq = |point: &[E], split| {
                let (low, high) = point.split_at(split);
                eq_table(&[high, low].concat())
            };
            let s1_eq = stage_eq(&s1_point, s1_split);
            assert_eq!(
                cores.weights_at(&geometry, profile, &lambda, &s1_point, &slack_point),
                [
                    dot(&s1, &s1_eq),
                    dot(&slack, &stage_eq(&slack_point, slack_split)),
                    dot(&residual, &s1_eq)
                ]
            );
        }
    }

    #[test]
    fn balanced_rice_section_checks_canonical_encoding_and_both_caps() {
        for degree in [FalconDegree::Falcon512, FalconDegree::Falcon1024] {
            let profile = BalancedProfile::new(degree, 16).unwrap();
            let mut outputs = BalancedOutputs {
                y: [F::from_u64(0); NORM_ROWS],
                z: [F::from_u64(0); RESIDUAL_ROWS],
            };
            outputs.y[0] = F::from_i64(-5);
            outputs.y[1] = F::from_u64(profile.norm_sigma);
            outputs.z[0] = -F::from_u64(FALCON_Q * profile.residual_box);
            let encoded = outputs.encode(profile).unwrap();
            let mut frame = encoded.clone();
            frame.push(0x7a);
            let mut input = frame.as_slice();
            assert_eq!(
                BalancedOutputs::decode(&mut input, profile).unwrap(),
                outputs
            );
            assert_eq!(input, [0x7a]);
            let mut noncanonical = encoded;
            noncanonical[0] = 64;
            assert!(BalancedOutputs::decode(&mut noncanonical.as_slice(), profile).is_err());

            let mut violation = Vec::new();
            let axis_cap = profile.norm_cap.isqrt() as u64;
            encode_codes(
                &[2 * axis_cap; NORM_ROWS],
                &[0; RESIDUAL_ROWS],
                &mut violation,
            );
            assert!(BalancedOutputs::decode(&mut violation.as_slice(), profile).is_err());
            violation.clear();
            encode_codes(
                &[0; NORM_ROWS],
                &[2 * (profile.residual_box + 1); RESIDUAL_ROWS],
                &mut violation,
            );
            assert!(BalancedOutputs::decode(&mut violation.as_slice(), profile).is_err());
        }
    }
}
