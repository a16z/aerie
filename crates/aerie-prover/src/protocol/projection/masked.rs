//! Prover-side Balanced masks, exact integer projections, and Rej2.

use aerie_falcon::protocol::projection::balanced::{
    BalancedCores, BalancedOutputs, BalancedProfile, MASK_CELLS, MAX_ATTEMPTS, NONCE_BYTES,
    NORM_LAYERS, NORM_ROWS, NORM_SIGN, NORM_WIDTH, RESIDUAL_ROWS, RESIDUAL_SIGN,
};
use jolt_field::Ring as _;
use num_bigint::BigUint;
use rand_core::{CryptoRng, RngCore};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::cores::Core;
use super::forward::kernels::dot_rows;
use super::profile::{Geometry, FALCON_Q, NORM_GROUPS};
use super::sources::delta_record;
use super::{geometry, FalconDegree};
use crate::protocol::FalconWitness;
use crate::substrate::BaseField as F;
use crate::AggregationError;
use aerie_falcon::substrate::FIELD_MODULUS;

const PRECISION: usize = 320;
const GAUSSIAN_RADIUS: u64 = 18;
const GAUSSIAN_ATTEMPTS: usize = 8192;
const ENVELOPE_BITS: usize = 224;
// Exact outward dyadics from the projection checker, scaled by 2^224.
const M_Y: &str = "013fb48f3a0241932ad2e0f63b9a8744a42a995a6f591bdb2312855972";
const M_Z: &str = "012216045b6f5ccf9ced688384e06b8d4278bf0c84a957057d776b61ff";

/// Accepted projection prefix and the private state for its continuation.
#[doc(hidden)]
pub struct ProjectionAttempt<C> {
    pub commitment: C,
    pub nonce: [u8; NONCE_BYTES],
    pub outputs: BalancedOutputs,
    pub cores: BalancedCores,
    pub mask: [F; MASK_CELLS],
    pub attempts: usize,
    pub(crate) quotient: Vec<i32>,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) enum MaskFault {
    #[default]
    None,
    NormSign,
    ResidualSign,
    Padding,
}

/// Run the prover-only attempt loop. The callback commits to the mask alone
/// and derives a fresh seed from the checkpoint after the witness commitments.
/// Its return value can retain the private opening handle for the accepted mask.
#[doc(hidden)]
pub(crate) fn project_masked<C>(
    batch: &FalconWitness,
    rng: &mut (impl RngCore + CryptoRng),
    #[cfg(test)] fault: MaskFault,
    mut commit_and_seed: impl FnMut(
        &[F; MASK_CELLS],
        &[u8; NONCE_BYTES],
    ) -> Result<(C, [u8; NONCE_BYTES]), AggregationError>,
) -> Result<ProjectionAttempt<C>, AggregationError> {
    crate::protocol::validate_witness_shape(batch)?;
    let degree = FalconDegree::from_degree(batch.degree())?;
    let geometry = geometry(degree, batch.padded_rows, batch.live_rows)?;
    let profile = BalancedProfile::new(degree, geometry.records)?;
    let quotient = quotient_table(batch, &geometry)?;
    let envelope_y = BigUint::parse_bytes(M_Y.as_bytes(), 16).expect("fixed envelope");
    let envelope_z = BigUint::parse_bytes(M_Z.as_bytes(), 16).expect("fixed envelope");
    for attempts in 1..=MAX_ATTEMPTS {
        let (Some(r_y), Some(r_z)) = (
            gaussian::<NORM_ROWS>(profile.norm_sigma, rng),
            gaussian::<RESIDUAL_ROWS>(profile.residual_sigma, rng),
        ) else {
            continue;
        };
        let beta_y = sign(rng);
        let beta_z = sign(rng);
        #[cfg(test)]
        let (beta_y, beta_z) = match fault {
            MaskFault::NormSign => (0, beta_z),
            MaskFault::ResidualSign => (beta_y, 0),
            _ => (beta_y, beta_z),
        };
        let mut nonce = [0; NONCE_BYTES];
        rng.fill_bytes(&mut nonce);
        let mut mask = [F::from_u64(0); MASK_CELLS];
        mask[..NORM_ROWS].copy_from_slice(&r_y.map(field_integer));
        mask[NORM_ROWS..NORM_SIGN]
            .copy_from_slice(&r_z.map(|value| field_integer(i128::from(FALCON_Q) * value)));
        mask[NORM_SIGN] = field_integer(beta_y);
        mask[RESIDUAL_SIGN] = field_integer(beta_z);
        #[cfg(test)]
        if matches!(fault, MaskFault::Padding) {
            mask[MASK_CELLS - 1] = F::from_u64(1);
        }
        let (commitment, seed) = commit_and_seed(&mask, &nonce)?;

        let cores = BalancedCores::derive(&seed, &geometry, batch.live_rows, profile);
        let (v_y, v_z) = shifts(batch, &geometry, &quotient, &cores)?;
        let Some(y) = reject2(
            r_y,
            beta_y,
            &v_y,
            profile.norm_shift_bound,
            profile.norm_sigma,
            &envelope_y,
            rng,
        ) else {
            continue;
        };
        let Some(z) = reject2(
            r_z,
            beta_z,
            &v_z,
            profile.residual_shift_bound,
            profile.residual_sigma,
            &envelope_z,
            rng,
        ) else {
            continue;
        };
        if squared_norm(&y, profile.norm_cap).is_none()
            || z.iter()
                .any(|value| value.unsigned_abs() > u128::from(profile.residual_box))
        {
            continue;
        }
        let outputs = BalancedOutputs {
            y: y.map(field_integer),
            z: z.map(|value| field_integer(i128::from(FALCON_Q) * value)),
        };
        return Ok(ProjectionAttempt {
            commitment,
            nonce,
            outputs,
            cores,
            mask,
            attempts,
            quotient,
        });
    }
    Err(AggregationError::ProjectionRejected)
}

fn sign(rng: &mut impl RngCore) -> i128 {
    2 * i128::from(rng.next_u32() & 1) - 1
}

fn field_integer(value: i128) -> F {
    F::from_u64(value.rem_euclid(i128::from(FIELD_MODULUS)) as u64)
}

fn squared_norm(values: &[i128], limit: u128) -> Option<u128> {
    values.iter().try_fold(0_u128, |sum, value| {
        let abs = value.unsigned_abs();
        let sum = sum.checked_add(abs.checked_mul(abs)?)?;
        (sum <= limit).then_some(sum)
    })
}

fn uniform_below(span: u64, rng: &mut impl RngCore) -> u64 {
    let threshold = span.wrapping_neg() % span;
    loop {
        let word = rng.next_u64();
        if word >= threshold {
            return word % span;
        }
    }
}

/// Rejection from a uniform integer box yields the discrete Gaussian
/// conditioned on the box, up to the fixed-point acceptance error. The
/// removed mass is at most `2 exp(-162) / 18`: the sum outside the box is
/// bounded by an integral and the centered normalization is at least sigma.
/// The ideal proposal accepts with probability at least 1/37, since the
/// uniform box has at most `37 sigma` integers. The 8192-draw cap therefore
/// contributes at most `exp(-8192 / 37)` per coordinate before rounding.
fn gaussian<const N: usize>(sigma: u64, rng: &mut impl RngCore) -> Option<[i128; N]> {
    let half = GAUSSIAN_RADIUS * sigma;
    let span = 2 * half + 1;
    let denominator = 2 * u128::from(sigma).pow(2);
    let mut output = [0; N];
    for value in &mut output {
        *value = (0..GAUSSIAN_ATTEMPTS).find_map(|_| {
            let candidate = i128::from(uniform_below(span, rng)) - i128::from(half);
            let numerator = candidate.unsigned_abs().pow(2);
            coin(&exp_neg(numerator, denominator), rng).then_some(candidate)
        })?;
    }
    Some(output)
}

/// Rej2 probability `2 exp(A - |B|) / (M (1 + exp(-2 |B|)))`,
/// with `A = ||v||^2 / (2 sigma^2)` and `B = <x, v> / sigma^2`.
fn reject2<const N: usize>(
    mask: [i128; N],
    beta: i128,
    shift: &[i128; N],
    bound: u64,
    sigma: u64,
    envelope: &BigUint,
    rng: &mut impl RngCore,
) -> Option<[i128; N]> {
    let norm = squared_norm(shift, u128::from(bound).pow(2))?;
    let mut proposal = mask;
    let mut dot = 0_i128;
    for (x, &v) in proposal.iter_mut().zip(shift) {
        *x = x.checked_add(beta.checked_mul(v)?)?;
        dot = dot.checked_add(x.checked_mul(v)?)?;
    }
    let abs_dot = dot.unsigned_abs();
    let denominator = 2 * u128::from(sigma).pow(2);
    let scale = scale();
    let twice_abs_dot = 2 * abs_dot;
    let exp = if twice_abs_dot >= norm {
        exp_neg(twice_abs_dot - norm, denominator)
    } else {
        (&scale * &scale) / exp_neg(norm - twice_abs_dot, denominator)
    };
    let cosh_part = &scale + exp_neg(4 * abs_dot, denominator);
    let threshold = (exp << (1 + PRECISION + ENVELOPE_BITS)) / (envelope * cosh_part);
    coin(&threshold, rng).then_some(proposal)
}

fn scale() -> BigUint {
    BigUint::from(1_u8) << PRECISION
}

fn coin(threshold: &BigUint, rng: &mut impl RngCore) -> bool {
    let mut sample = [0; PRECISION / 8];
    rng.fill_bytes(&mut sample);
    BigUint::from_bytes_le(&sample) < *threshold
}

/// A lower dyadic approximation to exp(-num/den) with error below 2^-300.
/// For the reduced argument in [0,1), floor each term through order 96.
/// Each term loses less than two units and the omitted tail loses less than
/// one unit. Add 256 units for an upper bound, invert, then square 8 times.
/// Inversion cannot amplify error on [1,e], and every squaring amplifies
/// the input error by at most two and discards less than one unit.
fn exp_neg(num: u128, den: u128) -> BigUint {
    if num / den >= 256 {
        return BigUint::default();
    }
    let scale = scale();
    let reduced_num = BigUint::from(num);
    let reduced_den = BigUint::from(den) << 8;
    let mut term = scale.clone();
    let mut sum = term.clone();
    for j in 1_u32..=96 {
        term = (term * &reduced_num) / (&reduced_den * j);
        if term == BigUint::default() {
            break;
        }
        sum += &term;
    }
    let mut value = (&scale * &scale) / (sum + 256_u32);
    for _ in 0..8 {
        value = (&value * &value) >> PRECISION;
    }
    value
}

fn quotient_table(
    batch: &FalconWitness,
    geometry: &Geometry,
) -> Result<Vec<i32>, AggregationError> {
    let mut out = vec![0; geometry.n * geometry.records];
    let q = FALCON_Q as i64;
    let fill = |scratch: &mut Vec<i64>, (record, row): (usize, &mut [i32])| {
        delta_record(batch, geometry.degree, record, scratch);
        for (slot, &value) in row.iter_mut().zip(scratch.iter()) {
            if value % q != 0 {
                return Err(AggregationError::ProjectionRejected);
            }
            *slot = i32::try_from(value / q).map_err(|_| AggregationError::ProjectionRejected)?;
        }
        Ok(())
    };
    #[cfg(feature = "parallel")]
    out.par_chunks_exact_mut(geometry.n)
        .enumerate()
        .try_for_each_init(|| vec![0; geometry.n], fill)?;
    #[cfg(not(feature = "parallel"))]
    {
        let mut scratch = vec![0; geometry.n];
        for item in out.chunks_exact_mut(geometry.n).enumerate() {
            fill(&mut scratch, item)?;
        }
    }
    Ok(out)
}

fn shifts(
    batch: &FalconWitness,
    geometry: &Geometry,
    quotient: &[i32],
    cores: &BalancedCores,
) -> Result<([i128; NORM_ROWS], [i128; RESIDUAL_ROWS]), AggregationError> {
    let mut branches = Vec::with_capacity(NORM_GROUPS);
    for branch in &cores.norm {
        let mut state = norm_first(&branch[0], batch, geometry);
        for core in &branch[1..NORM_LAYERS] {
            state = apply(core, &state)?;
        }
        branches.push(state);
    }
    let mut terminal = Vec::with_capacity(cores.terminal.cols());
    for row in 0..branches[0].len() / NORM_WIDTH {
        for branch in &branches {
            terminal.extend_from_slice(&branch[row * NORM_WIDTH..][..NORM_WIDTH]);
        }
    }
    let mut residual = residual_first(&cores.residual[0], quotient);
    for core in &cores.residual[1..] {
        residual = apply(core, &residual)?;
    }
    let norm = apply(&cores.terminal, &terminal)?;
    Ok((
        norm.try_into()
            .map_err(|_| AggregationError::internal("Balanced norm output shape"))?,
        residual
            .try_into()
            .map_err(|_| AggregationError::internal("Balanced residual output shape"))?,
    ))
}

/// Use the native-width witness tables directly. The second norm lane has
/// four live slack entries per record, so its other columns never contribute.
fn norm_first(core: &Core, batch: &FalconWitness, geometry: &Geometry) -> Vec<i128> {
    let s1_width = geometry.n * geometry.low_records();
    let slack_width = 4 * geometry.low_records();
    let mut matrix_s1 = Vec::with_capacity(core.rows() * s1_width);
    let mut matrix_slack = Vec::with_capacity(core.rows() * slack_width);
    for row in core.entries().chunks_exact(core.cols()) {
        for block in row.chunks_exact(2 * geometry.n) {
            matrix_s1.extend(block[..geometry.n].iter().map(|&entry| i16::from(entry)));
            matrix_slack.extend(
                block[geometry.n..][..4]
                    .iter()
                    .map(|&entry| i16::from(entry)),
            );
        }
    }
    let mut output = vec![0; geometry.rest_size() * NORM_WIDTH];
    let eval = |((s1, slack), dest): ((&[i16], &[i16]), &mut [i128])| {
        let mut a = [0_i64; NORM_WIDTH];
        let mut b = [0_i64; NORM_WIDTH];
        dot_rows(&matrix_s1, s1_width, &[s1], &mut a, NORM_WIDTH);
        dot_rows(&matrix_slack, slack_width, &[slack], &mut b, NORM_WIDTH);
        for ((slot, a), b) in dest.iter_mut().zip(a).zip(b) {
            *slot = i128::from(a) + i128::from(b);
        }
    };
    #[cfg(feature = "parallel")]
    batch
        .s1
        .par_chunks_exact(s1_width)
        .zip(batch.slack.par_chunks_exact(slack_width))
        .zip(output.par_chunks_exact_mut(NORM_WIDTH))
        .for_each(eval);
    #[cfg(not(feature = "parallel"))]
    batch
        .s1
        .chunks_exact(s1_width)
        .zip(batch.slack.chunks_exact(slack_width))
        .zip(
            output
                .as_chunks_mut::<NORM_WIDTH>()
                .0
                .iter_mut()
                .map(<[_; NORM_WIDTH]>::as_mut_slice),
        )
        .for_each(eval);
    output
}

/// A first-core residual dot product is bounded by 2048·4·2^31 < 2^45.
/// Keep every later core on the checked i128 path.
fn residual_first(core: &Core, quotient: &[i32]) -> Vec<i128> {
    let mut output = vec![0; quotient.len() / core.cols() * core.rows()];
    let eval = |(source, dest): (&[i32], &mut [i128])| {
        for (row, slot) in dest.iter_mut().enumerate() {
            let dot: i64 = core
                .row(row)
                .iter()
                .zip(source)
                .map(|(&a, &b)| i64::from(a) * i64::from(b))
                .sum();
            *slot = i128::from(dot);
        }
    };
    #[cfg(feature = "parallel")]
    quotient
        .par_chunks_exact(core.cols())
        .zip(output.par_chunks_exact_mut(core.rows()))
        .for_each(eval);
    #[cfg(not(feature = "parallel"))]
    quotient
        .chunks_exact(core.cols())
        .zip(output.chunks_exact_mut(core.rows()))
        .for_each(eval);
    output
}

fn apply(core: &Core, input: &[i128]) -> Result<Vec<i128>, AggregationError> {
    debug_assert!(input.len().is_multiple_of(core.cols()));
    let mut output = vec![0; input.len() / core.cols() * core.rows()];
    let eval = |(source, dest): (&[i128], &mut [i128])| -> Result<(), AggregationError> {
        for (row, slot) in dest.iter_mut().enumerate() {
            *slot = core
                .row(row)
                .iter()
                .zip(source)
                .try_fold(0_i128, |sum, (&a, &b)| {
                    sum.checked_add(i128::from(a).checked_mul(b)?)
                })
                .ok_or(AggregationError::internal(
                    "Balanced projection integer overflow",
                ))?;
        }
        Ok(())
    };
    #[cfg(feature = "parallel")]
    input
        .par_chunks_exact(core.cols())
        .zip(output.par_chunks_exact_mut(core.rows()))
        .try_for_each(eval)?;
    #[cfg(not(feature = "parallel"))]
    for pair in input
        .chunks_exact(core.cols())
        .zip(output.chunks_exact_mut(core.rows()))
    {
        eval(pair)?;
    }
    Ok(output)
}
