//! Balanced projection link, with the clear Stage 1 basis products and round order.

use aerie_falcon::protocol::projection::balanced::{
    BalancedOutputs, FIRST_CHANNELS, MASK_CELLS, NORM_SIGN, NORM_WIDTH, RESIDUAL_SIGN,
};
use aerie_falcon::protocol::zk_stages::MASK_CLAIMS_SITE;
use jolt_field::{ExtField as _, One as _, Ring as _, Zero as _};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::projection_link::{
    fold_coefficient_sources_with, fold_rest_round, product_round_single, raw_round_wide,
    round_accum_to_message, slack_projection_weights, RestValues, SlackValues,
};
use super::{
    absorb_terminal, add_scaled, reindex_projection_points, Basis16Prover, Stage1Output, GAMMA_SITE,
};
use crate::protocol::algebra::{fold, fold_lifted_i64};
use crate::protocol::projection::profile::{Geometry, FALCON_Q};
use crate::protocol::projection::ProjectionAttempt;
use crate::protocol::source_tables::{CodedSource, PreparedCoefficients, SourceTables};
use crate::protocol::stage::{append_round, inactive_round, StageShapes};
use crate::protocol::stage3::inverse_power_of_two;
use crate::protocol::transcript::PioTranscript;
use crate::protocol::{FalconDegree, FalconWitness};
use crate::substrate::{BaseField as F, OpeningField as E};
use crate::AggregationError;

#[allow(clippy::too_many_arguments)]
pub(crate) fn prove<C>(
    batch: &FalconWitness,
    tables: &SourceTables,
    prepared: &PreparedCoefficients<'_>,
    attempt: &ProjectionAttempt<C>,
    geometry: &Geometry,
    lambda: &[E; MASK_CELLS],
    mask_at_mu: E,
    transcript: &mut impl PioTranscript,
    #[cfg(test)] permit_unsatisfied_claim: bool,
) -> Result<(Stage1Output, [E; 3]), AggregationError> {
    let degree = geometry.degree;
    let logn = geometry.logn;
    let rounds = logn + geometry.record_bits;
    let source_count = StageShapes::for_degree(degree).basis16_sources;
    let beta_y = E::one().mul_base(attempt.mask[NORM_SIGN]);
    let beta_z = E::one().mul_base(attempt.mask[RESIDUAL_SIGN]);
    transcript.absorb_extensions(MASK_CLAIMS_SITE, &[mask_at_mu, beta_y, beta_z])?;
    let tau = transcript.challenge_extensions("aerie/falcon/v1/tau", rounds)?;
    let gamma = transcript.challenge_extensions(GAMMA_SITE, source_count + 1)?;
    let mut coefficients = Basis16Prover::new(
        vec![prepared.source(1), prepared.source(2)],
        gamma[..2].to_vec(),
        &tau,
        0,
    )?;
    let budget_source = (degree == FalconDegree::Falcon1024)
        .then(|| CodedSource::new(tables.budget(2), -8, 7))
        .transpose()?;
    let mut budget = budget_source
        .as_ref()
        .map(|source| Basis16Prover::new(vec![source], vec![gamma[2]], &tau[logn..], logn))
        .transpose()?;
    let BalancedOutputs { y, z } = &attempt.outputs;
    let target = y
        .iter()
        .chain(z)
        .zip(lambda)
        .fold(E::zero(), |sum, (&v, &weight)| sum + weight.mul_base(v))
        - mask_at_mu
        + lambda[NORM_SIGN] * beta_y
        + lambda[RESIDUAL_SIGN] * beta_z;
    let mut claim = gamma[source_count] * target;
    let inactive = logn - 2;
    let slack_scale = inverse_power_of_two(inactive);
    let mut projection =
        BalancedLink::new(batch, attempt, geometry, lambda, [beta_y, beta_z], target);
    let mut point = Vec::with_capacity(rounds);
    for round in 0..rounds {
        let coefficient_message = coefficients.round(round)?;
        let mut message = coefficient_message;
        let budget_message = budget
            .as_mut()
            .map(|product| product.round(round))
            .transpose()?;
        if let Some(values) = budget_message {
            add_scaled(&mut message, values, E::one());
        }
        let (coefficients_message, slack_message) = projection.message(round);
        add_scaled(&mut message, coefficients_message, gamma[source_count]);
        add_scaled(&mut message, slack_message, gamma[source_count] * beta_y);
        let challenge = append_round(transcript, "stage1", round, message)?;
        claim = super::evaluate_compressed(message, claim, challenge);
        coefficients.bind(round, challenge, coefficient_message)?;
        if let (Some(product), Some(values)) = (&mut budget, budget_message) {
            product.bind(round, challenge, values)?;
        }
        projection.bind(round, challenge, coefficients_message);
        point.push(challenge);
    }
    let mut basis16_claims = coefficients.terminal_pairs()?;
    if let Some(product) = budget {
        basis16_claims.extend(product.terminal_pairs()?);
    }
    let (projection_claims, projection_weights) = projection.terminal();
    let [s1, slack, delta] = projection_claims;
    let [w_s1, w_slack, w_delta] = projection_weights;
    let mut expected = gamma[source_count]
        * (beta_y * (s1 * w_s1 + slack_scale * slack * w_slack) + beta_z * delta * w_delta);
    for (i, pair) in basis16_claims.iter().enumerate() {
        let skip = if i == 2 { logn } else { 0 };
        expected += gamma[i]
            * inverse_power_of_two(skip)
            * aerie_falcon::protocol::algebra::eq_evaluation(&tau[skip..], &point[skip..])
            * pair[0]
            * pair[1];
    }
    #[cfg(not(test))]
    let permit_unsatisfied_claim = false;
    if claim != expected && !permit_unsatisfied_claim {
        return Err(AggregationError::ProjectionRejected);
    }
    absorb_terminal(transcript, &basis16_claims, &projection_claims)?;
    let (projection_point, slack_projection_point) = reindex_projection_points(degree, &point);
    Ok((
        Stage1Output {
            point,
            basis16_claims,
            projection_point,
            slack_projection_point,
            projection_claims,
        },
        projection_weights,
    ))
}

/// Through high-record rounds the coefficient link is a sum over first-core
/// channels. The slack link lives on its own domain and skips the first
/// logn - 2 rounds, so its small native table is folded independently.
struct BalancedLink<'a> {
    batch: &'a FalconWitness,
    cores: &'a aerie_falcon::protocol::projection::balanced::BalancedCores,
    quotient: &'a [i32],
    geometry: &'a Geometry,
    signs: [E; 2],
    channel_weights: Vec<E>,
    channel_values: RestValues<'a>,
    high_point: Vec<E>,
    high_sums: Option<[E; 2]>,
    coefficient_claim: E,
    coefficients: Option<[Product; 2]>,
    slack_weights: Vec<E>,
    slack_values: SlackValues,
    slack_sum: E,
}

impl<'a> BalancedLink<'a> {
    fn new<C>(
        batch: &'a FalconWitness,
        attempt: &'a ProjectionAttempt<C>,
        geometry: &'a Geometry,
        lambda: &[E; MASK_CELLS],
        signs: [E; 2],
        claim: E,
    ) -> Self {
        let cores = &attempt.cores;
        let channel_weights = cores.channel_weights(geometry, lambda);
        let slack_weights = slack_projection_weights::<FIRST_CHANNELS, NORM_WIDTH>(
            geometry,
            |group| &cores.norm[group][0],
            &channel_weights,
        );
        let high = geometry.rest_size();
        let slack_values: Vec<_> = (0..slack_weights.len())
            .map(|i| {
                let (local, high_row) = (i / high, i % high);
                batch.slack[4 * high_row * geometry.low_records() + local]
            })
            .collect();
        let slack_sum = slack_weights
            .iter()
            .zip(&slack_values)
            .fold(E::zero(), |sum, (&weight, &value)| {
                sum + weight.mul_base(F::from_i64(i64::from(value)))
            });
        let mut state = Self {
            batch,
            cores,
            quotient: &attempt.quotient,
            geometry,
            signs,
            channel_weights,
            channel_values: RestValues::Raw(&attempt.signed_channels),
            high_point: Vec::with_capacity(geometry.rest_bits),
            high_sums: None,
            coefficient_claim: claim - signs[0] * slack_sum,
            coefficients: None,
            slack_weights,
            slack_values: SlackValues::Raw(slack_values),
            slack_sum,
        };
        if geometry.rest_bits == 0 {
            state.enter_low();
        }
        state
    }

    fn message(&self, round: usize) -> ([E; 3], [E; 3]) {
        let coefficient = if let Some([s1, delta]) = &self.coefficients {
            let mut message = s1.message().map(|value| value * self.signs[0]);
            add_scaled(&mut message, delta.message(), self.signs[1]);
            message
        } else {
            let sums = self.high_sums.unwrap_or_else(|| {
                let RestValues::Raw(values) = self.channel_values else {
                    unreachable!()
                };
                raw_round_wide::<FIRST_CHANNELS>(&self.channel_weights, values)
            });
            round_accum_to_message(sums, self.coefficient_claim)
        };
        let inactive = self.geometry.logn - 2;
        let slack = if round < inactive {
            inactive_round(self.slack_sum * inverse_power_of_two(round))
        } else {
            product_round_single(
                &self.slack_weights,
                &self.slack_values,
                inverse_power_of_two(inactive),
            )
        };
        (coefficient, slack)
    }

    fn bind(&mut self, round: usize, challenge: E, message: [E; 3]) {
        if let Some([s1, delta]) = &mut self.coefficients {
            s1.bind(challenge);
            delta.bind(challenge);
        } else {
            self.coefficient_claim =
                super::evaluate_compressed(message, self.coefficient_claim, challenge);
            self.high_point.push(challenge);
            let last = self.high_point.len() == self.geometry.rest_bits;
            let (weights, values, sums) = fold_rest_round::<FIRST_CHANNELS>(
                &self.channel_weights,
                &self.channel_values,
                challenge,
                !last,
            );
            self.channel_weights = weights;
            self.channel_values = RestValues::Folded(values);
            self.high_sums = sums;
            if last {
                self.enter_low();
            }
        }
        if round >= self.geometry.logn - 2 {
            fold(&mut self.slack_weights, challenge);
            match &mut self.slack_values {
                SlackValues::Raw(values) => {
                    self.slack_values = SlackValues::Folded(fold_lifted_i64(values, challenge));
                }
                SlackValues::Folded(values) => fold(values, challenge),
            }
        }
    }

    fn enter_low(&mut self) {
        let [w_s1, w_delta] = self
            .cores
            .coefficient_weights(self.geometry, &self.channel_weights);
        let (s1, mut delta) =
            fold_coefficient_sources_with(self.batch, self.geometry, &self.high_point, |row| {
                Ok(&self.quotient[row * self.geometry.n..][..self.geometry.n])
            });
        for value in &mut delta {
            *value = value.mul_base(F::from_u64(FALCON_Q));
        }
        self.coefficients = Some([
            Product {
                weights: w_s1,
                values: s1,
            },
            Product {
                weights: w_delta,
                values: delta,
            },
        ]);
    }

    fn terminal(&self) -> ([E; 3], [E; 3]) {
        let [s1, delta] = self.coefficients.as_ref().expect("coefficient rounds");
        let SlackValues::Folded(slack) = &self.slack_values else {
            unreachable!()
        };
        (
            [s1.values[0], slack[0], delta.values[0]],
            [s1.weights[0], self.slack_weights[0], delta.weights[0]],
        )
    }
}

pub(crate) struct Product {
    pub(crate) weights: Vec<E>,
    pub(crate) values: Vec<E>,
}

impl Product {
    pub(crate) fn new(weights: Vec<E>, value: impl Fn(usize) -> E + Send + Sync) -> Self {
        let len = weights.len();
        #[cfg(feature = "parallel")]
        let values = (0..len).into_par_iter().map(value).collect();
        #[cfg(not(feature = "parallel"))]
        let values = (0..len).map(value).collect();
        Self { weights, values }
    }

    pub(crate) fn sum(&self) -> E {
        self.weights
            .iter()
            .zip(&self.values)
            .fold(E::zero(), |sum, (&w, &v)| sum + w * v)
    }

    pub(crate) fn message(&self) -> [E; 3] {
        let contribution =
            |(&[w0, w1], &[v0, v1]): (&[E; 2], &[E; 2])| [w0 * v0, (w1 - w0) * (v1 - v0)];
        let merge = |[a, b]: [E; 2], [c, d]: [E; 2]| [a + c, b + d];
        let weights = self.weights.as_chunks::<2>().0;
        let values = self.values.as_chunks::<2>().0;
        #[cfg(feature = "parallel")]
        if weights.len() >= crate::protocol::PARALLEL_MIN_WORK {
            let [c0, c2] = weights
                .par_iter()
                .zip(values)
                .map(contribution)
                .reduce(|| [E::zero(); 2], merge);
            return [c0, c2, E::zero()];
        }
        let [c0, c2] = weights
            .iter()
            .zip(values)
            .map(contribution)
            .fold([E::zero(); 2], merge);
        [c0, c2, E::zero()]
    }

    pub(crate) fn bind(&mut self, challenge: E) {
        fold(&mut self.weights, challenge);
        fold(&mut self.values, challenge);
    }
}
