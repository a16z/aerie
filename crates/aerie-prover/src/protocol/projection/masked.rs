//! Prover-side Balanced masks, exact integer projections, and Rej2.

use aerie_falcon::protocol::projection::balanced::{
    BalancedCores, BalancedOutputs, BalancedProfile, FIRST_CHANNELS, MASK_CELLS, MAX_ATTEMPTS,
    NONCE_BYTES, NORM_CHANNELS, NORM_LAYERS, NORM_ROWS, NORM_SIGN, NORM_WIDTH, RESIDUAL_ROWS,
    RESIDUAL_SIGN,
};
use jolt_field::Ring as _;
use rand_core::{CryptoRng, RngCore};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::cores::Core;
use super::forward::{forward_layer_split, kernels::dot_rows};
use super::profile::{Geometry, FALCON_Q, NORM_GROUPS};
use super::sources::delta_record;
use super::{geometry, FalconDegree};
use crate::protocol::FalconWitness;
use crate::substrate::BaseField as F;
use crate::AggregationError;
use aerie_falcon::substrate::FIELD_MODULUS;

const GAUSSIAN_RADIUS: u64 = 18;
const GAUSSIAN_ATTEMPTS: usize = 8192;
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
    pub(crate) signed_channels: Vec<i64>,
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
    rng: &mut (impl RngCore + CryptoRng + Send),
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
        let (v_y, v_z, signed_channels) = shifts(
            batch,
            &geometry,
            &quotient,
            &cores,
            beta_y as i64,
            beta_z as i64,
        )?;
        let Some(y) = reject2(
            r_y,
            beta_y,
            &v_y,
            profile.norm_shift_bound,
            profile.norm_sigma,
            inverse_envelope(profile.norm_shift_bound, profile.norm_sigma),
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
            inverse_envelope(profile.residual_shift_bound, profile.residual_sigma),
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
            signed_channels,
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

fn uniform_below(span: u64, threshold: u64, rng: &mut GaussianWords<impl FnMut(&mut [u8])>) -> u64 {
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
fn gaussian<const N: usize>(sigma: u64, rng: &mut (impl RngCore + Send)) -> Option<[i128; N]> {
    let half = GAUSSIAN_RADIUS * sigma;
    let span = 2 * half + 1;
    let denominator = 2 * u128::from(sigma).pow(2);
    let threshold = span.wrapping_neg() % span;
    let mut output = [0; N];
    let draw = |out: &mut [i128], mut words: GaussianWords<_>| {
        for value in out {
            *value = (0..GAUSSIAN_ATTEMPTS).find_map(|_| {
                let candidate =
                    i128::from(uniform_below(span, threshold, &mut words)) - i128::from(half);
                let numerator = candidate.unsigned_abs().pow(2);
                gaussian_coin(numerator, denominator, &mut words).then_some(candidate)
            })?;
        }
        Some(())
    };
    #[cfg(feature = "parallel")]
    {
        // Each task takes disjoint uniform words. The lock is acquired only
        // to refill a buffer, never during the rejection loop.
        let rng = std::sync::Mutex::new(rng);
        output.par_chunks_mut(16).try_for_each(|chunk| {
            draw(
                chunk,
                GaussianWords::new(|bytes| rng.lock().expect("RNG").fill_bytes(bytes)),
            )
        })?;
    }
    #[cfg(not(feature = "parallel"))]
    draw(
        &mut output,
        GaussianWords::new(|bytes| rng.fill_bytes(bytes)),
    )?;
    Some(output)
}

/// Lower bound on `1 / M` for the envelope `M = exp(T^2 / (2 sigma^2))`
/// of a shift bound `T`. `exp_neg` is within `2^-238` of the exact value,
/// and subtracting `2^-237` makes the result a lower bound, so the implied
/// envelope is at least the exact one.
fn inverse_envelope(bound: u64, sigma: u64) -> Fixed {
    exp_neg(u128::from(bound).pow(2), 2 * u128::from(sigma).pow(2)).sub(Fixed([
        1 << 19,
        0,
        0,
        0,
        0,
    ]))
}

/// Rej2 probability `2 exp(A - |B|) / (M (1 + exp(-2 |B|)))`,
/// with `A = ||v||^2 / (2 sigma^2)` and `B = <x, v> / sigma^2`.
/// The caller passes `inverse`, a lower bound on `1 / M`.
fn reject2<const N: usize>(
    mask: [i128; N],
    beta: i128,
    shift: &[i128; N],
    bound: u64,
    sigma: u64,
    inverse: Fixed,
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
    let twice_abs_dot = abs_dot.checked_mul(2)?;
    let cosh_part = Fixed::ONE.add(exp_neg(abs_dot.checked_mul(4)?, denominator));
    let mut lhs = Fixed::uniform(rng).mul(cosh_part);
    let rhs = if twice_abs_dot >= norm {
        let exp = exp_neg(twice_abs_dot - norm, denominator);
        exp.add(exp).mul(inverse)
    } else {
        lhs = lhs.mul(exp_neg(norm - twice_abs_dot, denominator));
        Fixed::ONE.add(Fixed::ONE).mul(inverse)
    };
    // In the positive-exponent branch |A-B| <= bound²/(2 sigma²)
    // <= 2/9. The divisor implicit in this comparison is thus bounded
    // away from zero. Rounding the comparison costs fewer than 2^-230
    // in acceptance probability, including the discrete uniform coin.
    lhs.lt(rhs).then_some(proposal)
}

struct GaussianWords<R> {
    refill: R,
    bytes: [u8; 4096],
    cursor: usize,
}

impl<R: FnMut(&mut [u8])> GaussianWords<R> {
    fn new(refill: R) -> Self {
        Self {
            refill,
            bytes: [0; 4096],
            cursor: 4096,
        }
    }

    fn next_u64(&mut self) -> u64 {
        if self.cursor == self.bytes.len() {
            (self.refill)(&mut self.bytes);
            self.cursor = 0;
        }
        let word = u64::from_le_bytes(self.bytes[self.cursor..][..8].try_into().unwrap());
        self.cursor += 8;
        word
    }
}

/// Filter a uniform prefix with an interval around exp(-num/den) in Q63.
/// Truncating the operands loses fewer than 3 units in the reduced argument.
/// Through order 24 the alternating recurrence loses fewer than 100 units,
/// including its tail. Eight squarings amplify the error by at most 256,
/// so 2^16 units enclose the answer. Resolve overlaps with the full coin.
fn gaussian_coin(num: u128, den: u128, rng: &mut GaussianWords<impl FnMut(&mut [u8])>) -> bool {
    const ONE: u64 = 1 << 63;
    const MARGIN: u64 = 1 << 16;
    let shift = den.ilog2().saturating_sub(62);
    let x = (((num >> shift) << 55) / (den >> shift)) as u64;
    let mut term = ONE;
    let mut value = ONE;
    for j in 1..=24 {
        term = (((u128::from(term) * u128::from(x)) >> 63) as u64) / j;
        if j % 2 == 1 {
            value -= term;
        } else {
            value += term;
        }
        if term == 0 {
            break;
        }
    }
    for _ in 0..8 {
        value = ((u128::from(value) * u128::from(value)) >> 63) as u64;
    }
    let high = rng.next_u64();
    if high < value.saturating_sub(MARGIN) * 2 {
        return true;
    }
    if u128::from(high) >= 2 * (u128::from(value) + u128::from(MARGIN)) {
        return false;
    }
    Fixed([rng.next_u64(), rng.next_u64(), rng.next_u64(), high, 0]).lt(exp_neg(num, den))
}

/// Unsigned Q64.256. The extra limb stores the integer part, including 1.
#[derive(Clone, Copy)]
struct Fixed([u64; 5]);

impl Fixed {
    const ZERO: Self = Self([0; 5]);
    const ONE: Self = Self([0, 0, 0, 0, 1]);

    fn lt(self, rhs: Self) -> bool {
        self.0.iter().rev().cmp(rhs.0.iter().rev()).is_lt()
    }

    fn add(self, rhs: Self) -> Self {
        let mut carry = 0_u128;
        Self(std::array::from_fn(|i| {
            carry += u128::from(self.0[i]) + u128::from(rhs.0[i]);
            let low = carry as u64;
            carry >>= 64;
            low
        }))
    }

    fn sub(self, rhs: Self) -> Self {
        let mut borrow = false;
        Self(std::array::from_fn(|i| {
            let (word, first) = self.0[i].overflowing_sub(rhs.0[i]);
            let (word, second) = word.overflowing_sub(u64::from(borrow));
            borrow = first || second;
            word
        }))
    }

    fn mul(self, rhs: Self) -> Self {
        let mut product = [0_u64; 10];
        for (i, a) in self.0.into_iter().enumerate() {
            let mut carry = 0_u128;
            for (j, b) in rhs.0.into_iter().enumerate() {
                carry += u128::from(a) * u128::from(b) + u128::from(product[i + j]);
                product[i + j] = carry as u64;
                carry >>= 64;
            }
            product[i + 5] = carry as u64;
        }
        Self(product[4..9].try_into().unwrap())
    }

    fn div_small(mut self, divisor: u128) -> Self {
        let mut rem = 0;
        for word in self.0.iter_mut().rev() {
            let n = (rem << 64) | u128::from(*word);
            *word = (n / divisor) as u64;
            rem = n % divisor;
        }
        self
    }

    fn uniform(rng: &mut impl RngCore) -> Self {
        let mut bytes = [0; 32];
        rng.fill_bytes(&mut bytes);
        let mut result = Self::ZERO;
        for (word, bytes) in result.0.iter_mut().zip(bytes.as_chunks::<8>().0) {
            *word = u64::from_le_bytes(*bytes);
        }
        result
    }
}

/// 64 alternating Taylor terms on [0, 1), then eight squarings. Each
/// multiplication or division discards less than one Q256 unit. On this
/// interval the term recurrence is contractive, the omitted tail is < 2^-256,
/// and the total error after squaring is below 2^-238.
fn exp_neg(num: u128, den: u128) -> Fixed {
    if num == 0 {
        return Fixed::ONE;
    }
    let den = den << 8;
    if num >= den {
        return Fixed::ZERO;
    }
    let mut rem = num;
    let mut x = Fixed::ZERO;
    for word in x.0[..4].iter_mut().rev() {
        for _ in 0..64 {
            rem <<= 1;
            let bit = rem >= den;
            rem -= den * u128::from(bit);
            *word = (*word << 1) | u64::from(bit);
        }
    }
    let mut term = Fixed::ONE;
    let mut value = Fixed::ONE;
    for j in 1..=64 {
        term = term.mul(x).div_small(j);
        if term.0 == Fixed::ZERO.0 {
            break;
        }
        value = if j % 2 == 1 {
            value.sub(term)
        } else {
            value.add(term)
        };
    }
    for _ in 0..8 {
        value = value.mul(value);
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
    beta_y: i64,
    beta_z: i64,
) -> Result<([i128; NORM_ROWS], [i128; RESIDUAL_ROWS], Vec<i64>), AggregationError> {
    let mut channels = vec![0; geometry.rest_size() * FIRST_CHANNELS];
    let mut branches = Vec::with_capacity(NORM_GROUPS);
    for (group, branch) in cores.norm.iter().enumerate() {
        let first = norm_first(&branch[0], batch, geometry);
        let mut state = Vec::with_capacity(first.len());
        for (fiber, values) in channels
            .as_chunks_mut::<FIRST_CHANNELS>()
            .0
            .iter_mut()
            .zip(first.as_chunks::<NORM_WIDTH>().0)
        {
            for (slot, &[coefficient, slack]) in fiber[group * NORM_WIDTH..][..NORM_WIDTH]
                .iter_mut()
                .zip(values)
            {
                *slot = beta_y * coefficient;
                state.push(i128::from(coefficient) + i128::from(slack));
            }
        }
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
    let first = residual_first(&cores.residual[0], quotient);
    for (fiber, values) in channels
        .as_chunks_mut::<FIRST_CHANNELS>()
        .0
        .iter_mut()
        .zip(first.as_chunks::<RESIDUAL_ROWS>().0)
    {
        for (slot, &value) in fiber[NORM_CHANNELS..].iter_mut().zip(values) {
            *slot = beta_z * FALCON_Q as i64 * value;
        }
    }
    let mut residual: Vec<_> = first.into_iter().map(i128::from).collect();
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
        channels,
    ))
}

/// Use the native-width witness tables directly. The second norm lane has
/// four live slack entries per record, so its other columns never contribute.
fn norm_first(core: &Core, batch: &FalconWitness, geometry: &Geometry) -> Vec<[i64; 2]> {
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
    const TILE: usize = 8;
    let mut output = vec![[0; 2]; geometry.rest_size() * NORM_WIDTH];
    let eval = |((s1, slack), dest): ((&[i16], &[i16]), &mut [[i64; 2]])| {
        let mut sources = [&[][..]; TILE];
        let fibers = s1.len() / s1_width;
        for (slot, source) in sources.iter_mut().zip(s1.chunks_exact(s1_width)) {
            *slot = source;
        }
        let mut a = [0_i64; TILE * NORM_WIDTH];
        dot_rows(&matrix_s1, s1_width, &sources[..fibers], &mut a, NORM_WIDTH);
        for ((dest, slack), a) in dest
            .as_chunks_mut::<NORM_WIDTH>()
            .0
            .iter_mut()
            .zip(slack.chunks_exact(slack_width))
            .zip(a.as_chunks::<NORM_WIDTH>().0)
        {
            for ((slot, &a), row) in dest
                .iter_mut()
                .zip(a)
                .zip(matrix_slack.chunks_exact(slack_width))
            {
                let b = row
                    .iter()
                    .zip(slack)
                    .map(|(&a, &b)| i64::from(a) * i64::from(b))
                    .sum();
                *slot = [a, b];
            }
        }
    };
    #[cfg(feature = "parallel")]
    batch
        .s1
        .par_chunks(TILE * s1_width)
        .zip(batch.slack.par_chunks(TILE * slack_width))
        .zip(output.par_chunks_mut(TILE * NORM_WIDTH))
        .for_each(eval);
    #[cfg(not(feature = "parallel"))]
    batch
        .s1
        .chunks(TILE * s1_width)
        .zip(batch.slack.chunks(TILE * slack_width))
        .zip(output.chunks_mut(TILE * NORM_WIDTH))
        .for_each(eval);
    output
}

/// A first-core residual dot product is bounded by 2048·4·2^31 < 2^45.
/// Keep every later core on the checked i128 path.
fn residual_first(core: &Core, quotient: &[i32]) -> Vec<i64> {
    const TILE: usize = 8;
    let width = core.cols();
    let rows = core.rows();
    let matrix: Vec<_> = core.entries().iter().map(|&x| i16::from(x)).collect();
    let mut output = vec![0; quotient.len() / width * rows];
    let init = || vec![0; TILE * width];
    let eval = |narrow: &mut Vec<i16>, (source, dest): (&[i32], &mut [i64])| {
        if source.iter().zip(narrow.iter_mut()).all(|(&value, slot)| {
            *slot = value as i16;
            i32::from(*slot) == value
        }) {
            let mut sources = [&[][..]; TILE];
            let fibers = source.len() / width;
            for (slot, source) in sources
                .iter_mut()
                .zip(narrow[..source.len()].chunks_exact(width))
            {
                *slot = source;
            }
            dot_rows(&matrix, width, &sources[..fibers], dest, rows);
        } else {
            for (source, dest) in source.chunks_exact(width).zip(dest.chunks_exact_mut(rows)) {
                for (row, slot) in dest.iter_mut().enumerate() {
                    *slot = core
                        .row(row)
                        .iter()
                        .zip(source)
                        .map(|(&a, &b)| i64::from(a) * i64::from(b))
                        .sum();
                }
            }
        }
    };
    #[cfg(feature = "parallel")]
    quotient
        .par_chunks(TILE * width)
        .zip(output.par_chunks_mut(TILE * rows))
        .for_each_init(init, eval);
    #[cfg(not(feature = "parallel"))]
    {
        let mut scratch = init();
        quotient
            .chunks(TILE * width)
            .zip(output.chunks_mut(TILE * rows))
            .for_each(|pair| eval(&mut scratch, pair));
    }
    output
}

fn apply(core: &Core, input: &[i128]) -> Result<Vec<i128>, AggregationError> {
    debug_assert!(input.len().is_multiple_of(core.cols()));
    let max = input.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0);
    // Every core entry has magnitude at most four. Select a limb count
    // only after checking that even the smaller positive digit bound fits.
    for limbs in 1..=3 {
        let digit_bound = u128::from(i16::MAX as u16) * ((1_u128 << (16 * limbs)) - 1) / 65535;
        if max <= digit_bound {
            let input: Vec<_> = input.iter().map(|&x| x as i64).collect();
            return Ok(forward_layer_split(core, &input, limbs));
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use num_bigint::BigUint;

    // Independent positive Taylor series and reciprocal in Q320.
    fn exp_reference(num: u128, den: u128) -> BigUint {
        let scale: BigUint = BigUint::from(1_u8) << 320_usize;
        let den = BigUint::from(den) << 8_usize;
        let mut term: BigUint = scale.clone();
        let mut sum = term.clone();
        for j in 1_u32..=96 {
            term = (term * num) / (&den * j);
            sum += &term;
        }
        let mut value = (&scale * &scale) / (sum + 256_u32);
        for _ in 0..8 {
            value = (&value * &value) >> 320_usize;
        }
        value
    }

    #[test]
    fn masked_fixed_exp_agrees_with_wide_reference() {
        let den = 2 * u128::from(78_792_846_595_364_u64).pow(2);
        for n in [0, 1, den / 3, den, den * 7, den * 162, den * 255, den * 256] {
            let fixed = exp_neg(n, den);
            let fixed = BigUint::from_bytes_le(fixed.0.map(u64::to_le_bytes).as_flattened());
            let wide = exp_reference(n, den);
            let got = fixed << 64_usize;
            let error = if got >= wide { got - wide } else { wide - got };
            assert!(error < BigUint::from(1_u8) << 82_usize);
        }
    }

    // The envelopes this branch replaced, exact outward dyadics for
    // exp(2/9) and exp(1/8), the full-batch ratios T^2 / (2 sigma^2).
    const FULL_M_Y: Fixed = Fixed([
        0x1285_5972_0000_0000,
        0x2a99_5a6f_591b_db23,
        0xd2e0_f63b_9a87_44a4,
        0x3fb4_8f3a_0241_932a,
        0x0000_0000_0000_0001,
    ]);
    const FULL_M_Z: Fixed = Fixed([
        0x776b_61ff_0000_0000,
        0x78bf_0c84_a957_057d,
        0xed68_8384_e06b_8d42,
        0x2216_045b_6f5c_cf9c,
        0x0000_0000_0000_0001,
    ]);

    fn as_big(value: Fixed) -> BigUint {
        BigUint::from_bytes_le(value.0.map(u64::to_le_bytes).as_flattened())
    }

    #[test]
    fn masked_inverse_envelope_is_outward_and_matches_full_batch() {
        let one = BigUint::from(1_u8) << 256_usize;
        for degree in [FalconDegree::Falcon512, FalconDegree::Falcon1024] {
            let mut previous = None;
            for log in 3..=16 {
                let profile = BalancedProfile::new(degree, 1 << log).unwrap();
                for (bound, sigma, full) in [
                    (profile.norm_shift_bound, profile.norm_sigma, FULL_M_Y),
                    (
                        profile.residual_shift_bound,
                        profile.residual_sigma,
                        FULL_M_Z,
                    ),
                ] {
                    let inverse = inverse_envelope(bound, sigma);
                    // Outward: inverse <= exp(-T^2 / (2 sigma^2)), to Q320.
                    let exact =
                        exp_reference(u128::from(bound).pow(2), 2 * u128::from(sigma).pow(2));
                    assert!(
                        as_big(inverse) << 64_usize <= exact - (BigUint::from(1_u8) << 82_usize)
                    );
                    if log == 16 {
                        // At the full batch the new envelope equals the old
                        // constant to within 2^-200.
                        let product = (as_big(full) * as_big(inverse)) >> 256_usize;
                        let gap = if product > one {
                            &product - &one
                        } else {
                            &one - &product
                        };
                        assert!(gap < BigUint::from(1_u8) << 56_usize);
                    }
                }
                let pair = (profile.norm_shift_bound, profile.residual_shift_bound);
                if let Some((y, z)) = previous {
                    // Doubling the batch scales T by about sqrt(2).
                    let grown = |t: u64| u128::from(t) * 1_414_214 / 1_000_000 + 2;
                    assert!(pair.0 > y && u128::from(pair.0) <= grown(y));
                    assert!(pair.1 > z && u128::from(pair.1) <= grown(z));
                }
                previous = Some(pair);
            }
        }
    }

    #[test]
    #[cfg(feature = "pcs-bench")]
    #[ignore = "release acceptance-rate check"]
    fn masked_acceptance_rate_matches_envelope() {
        // Exact rejection sampling accepts with probability 1/M whatever
        // the shift, so a worst-case shift on one axis suffices.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(16)
            .build()
            .unwrap();
        pool.install(|| {
            for log in [10, 13, 15, 16] {
                let profile = BalancedProfile::new(FalconDegree::Falcon512, 1 << log).unwrap();
                let trials: u32 = 20_000;
                let mut rng = rand_core::OsRng;
                let mut accepted = 0_u32;
                for trial in 0..trials as usize {
                    let y = gaussian::<NORM_ROWS>(profile.norm_sigma, &mut rng).unwrap();
                    let z = gaussian::<RESIDUAL_ROWS>(profile.residual_sigma, &mut rng).unwrap();
                    let mut vy = [0; NORM_ROWS];
                    let mut vz = [0; RESIDUAL_ROWS];
                    vy[trial % NORM_ROWS] = i128::from(profile.norm_shift_bound);
                    vz[trial % RESIDUAL_ROWS] = i128::from(profile.residual_shift_bound);
                    let sign = if trial % 2 == 0 { 1 } else { -1 };
                    let ok = reject2(y, sign, &vy, profile.norm_shift_bound, profile.norm_sigma,
                        inverse_envelope(profile.norm_shift_bound, profile.norm_sigma), &mut rng)
                        .is_some()
                        && reject2(z, -sign, &vz, profile.residual_shift_bound, profile.residual_sigma,
                            inverse_envelope(profile.residual_shift_bound, profile.residual_sigma), &mut rng)
                            .is_some();
                    accepted += u32::from(ok);
                }
                let ratio = |t: u64, s: u64| (t as f64 / s as f64).powi(2) / 2.0;
                let expected = (-ratio(profile.norm_shift_bound, profile.norm_sigma)
                    - ratio(profile.residual_shift_bound, profile.residual_sigma))
                .exp();
                let rate = f64::from(accepted) / f64::from(trials);
                eprintln!(
                    "acceptance records=2^{log} rate={rate:.4} expected={expected:.4} expected_attempts={:.4}",
                    1.0 / expected
                );
                let sd = (expected * (1.0 - expected) / f64::from(trials)).sqrt();
                assert!((rate - expected).abs() < 5.0 * sd + 1e-4);
            }
        });
    }

    #[test]
    fn masked_gaussian_accepts_the_last_uniform_word_at_probability_one() {
        let mut rng = GaussianWords::new(|bytes: &mut [u8]| bytes.fill(u8::MAX));
        assert!(gaussian_coin(0, 2, &mut rng));
    }

    #[test]
    #[cfg(feature = "pcs-bench")]
    #[ignore = "release sampler timing"]
    fn masked_release_sampling_time() {
        use std::time::Instant;
        let profile = BalancedProfile::new(FalconDegree::Falcon1024, 65_536).unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap();
        pool.install(|| {
            let start = Instant::now();
            let iterations = 100;
            for _ in 0..iterations {
                let mut rng = rand_core::OsRng;
                let y = gaussian::<NORM_ROWS>(profile.norm_sigma, &mut rng).unwrap();
                let z = gaussian::<RESIDUAL_ROWS>(profile.residual_sigma, &mut rng).unwrap();
                let mut vy = [0; NORM_ROWS];
                let mut vz = [0; RESIDUAL_ROWS];
                vy[0] = i128::from(profile.norm_shift_bound);
                vz[0] = i128::from(profile.residual_shift_bound);
                std::hint::black_box(reject2(
                    y,
                    1,
                    &vy,
                    profile.norm_shift_bound,
                    profile.norm_sigma,
                    inverse_envelope(profile.norm_shift_bound, profile.norm_sigma),
                    &mut rng,
                ));
                std::hint::black_box(reject2(
                    z,
                    -1,
                    &vz,
                    profile.residual_shift_bound,
                    profile.residual_sigma,
                    inverse_envelope(profile.residual_shift_bound, profile.residual_sigma),
                    &mut rng,
                ));
            }
            eprintln!(
                "sampler_ms_per_attempt={:.3}",
                start.elapsed().as_secs_f64() * 1e3 / f64::from(iterations)
            );
        });
    }
}
