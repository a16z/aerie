//! Balanced projection link, with the clear Stage 1 basis products and round order.

use aerie_falcon::protocol::projection::balanced::{
    BalancedOutputs, MASK_CELLS, NORM_SIGN, RESIDUAL_SIGN,
};
use aerie_falcon::protocol::zk_stages::MASK_CLAIMS_SITE;
use jolt_field::{ExtField as _, One as _, Ring as _, Zero as _};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::{
    absorb_terminal, add_scaled, reindex_projection_points, Basis16Prover, Stage1Output, GAMMA_SITE,
};
use crate::protocol::algebra::fold;
use crate::protocol::projection::profile::{Geometry, FALCON_Q};
use crate::protocol::projection::ProjectionAttempt;
use crate::protocol::source_tables::{CodedSource, PreparedCoefficients, SourceTables};
use crate::protocol::stage::{append_round, inactive_round, StageShapes};
use crate::protocol::stage3::inverse_power_of_two;
use crate::protocol::transcript::PioTranscript;
use crate::protocol::{FalconDegree, FalconWitness};
use crate::substrate::OpeningField as E;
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
) -> Result<Stage1Output, AggregationError> {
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
    let weights = attempt.cores.stage_weights(geometry, lambda);
    let high = geometry.rest_size();
    let source_index = |i: usize, width: usize| {
        let low = i / high;
        (i % high * geometry.low_records() + low / width) * width + low % width
    };
    let [w_s1, w_e, w_delta] = weights;
    let mut s1 = Product::new(w_s1, |i| {
        E::from_i64(i64::from(batch.s1[source_index(i, geometry.n)]))
    });
    let mut e = Product::new(w_e, |i| {
        E::from_i64(i64::from(batch.slack[source_index(i, 4)]))
    });
    let quotient = &attempt.quotient;

    let mut delta = Product::new(w_delta, |i| {
        E::from_i64(FALCON_Q as i64 * i64::from(quotient[source_index(i, geometry.n)]))
    });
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
    let slack_sum = e.sum();
    let slack_scale = inverse_power_of_two(inactive);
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
        add_scaled(&mut message, s1.message(), gamma[source_count] * beta_y);
        add_scaled(&mut message, delta.message(), gamma[source_count] * beta_z);
        let slack_message = if round < inactive {
            inactive_round(slack_sum * inverse_power_of_two(round))
        } else {
            e.message().map(|value| value * slack_scale)
        };
        add_scaled(&mut message, slack_message, gamma[source_count] * beta_y);
        let challenge = append_round(transcript, "stage1", round, message)?;
        claim = super::evaluate_compressed(message, claim, challenge);
        coefficients.bind(round, challenge, coefficient_message)?;
        if let (Some(product), Some(values)) = (&mut budget, budget_message) {
            product.bind(round, challenge, values)?;
        }
        s1.bind(challenge);
        delta.bind(challenge);
        if round >= inactive {
            e.bind(challenge);
        }
        point.push(challenge);
    }
    let mut basis16_claims = coefficients.terminal_pairs()?;
    if let Some(product) = budget {
        basis16_claims.extend(product.terminal_pairs()?);
    }
    let projection_claims = [s1.values[0], e.values[0], delta.values[0]];
    let mut expected =
        gamma[source_count] * (beta_y * (s1.sum() + slack_scale * e.sum()) + beta_z * delta.sum());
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
    Ok(Stage1Output {
        point,
        basis16_claims,
        projection_point,
        slack_projection_point,
        projection_claims,
    })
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
