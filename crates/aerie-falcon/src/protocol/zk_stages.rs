//! Verifier replay of the masked Aerie stages. Each private message is a
//! masked slot. The verifier reduces all checks to affine and quadratic
//! relations over the committed pads for the Akita completion.

use akita_transcript::TranscriptSponge;
use jolt_field::{CanonicalEncoding, ExtField as _, One as _, Ring as _, Zero as _};
use jolt_zk::masking::{
    AffineRow, PadIndex, PadLayout, ProductOperand, ProductPair, ProductRow, ResidualRelation,
};
use spongefish::DuplexSpongeInterface as _;

use super::algebra::{eq_evaluation, eq_table};
use super::projection::{
    balanced::{
        BalancedCores, BalancedOutputs, BalancedProfile, MASK_CELLS, MASK_VARS, NORM_SIGN,
        RESIDUAL_SIGN,
    },
    profile::Geometry,
};
use super::public_inputs::PublicInputs;
use super::stage::StageShapes;
use super::stage3::{self, inverse_power_of_two};
use super::transcript::{
    encode_extensions, ChallengeSource, PioTranscript, TranscriptOrderError, MU_SITE, TAU_SITE,
};
use super::{stage1, stage2, FalconDegree};
use crate::substrate::{BaseField as F, OpeningField as E};
use crate::{AggregationError, MalformedProof};

pub const MASK_LIMBS: usize = 5;
pub const LIMB_BITS: usize = 14;
pub const MASK_CLAIMS_SITE: &str = "aerie/falcon/zk/v1/mask/claims";
pub const MASK_GAMMA_SITE: &str = "aerie/falcon/zk/v1/mask/gamma";
pub const MASK_TERMINAL_SITE: &str = "aerie/falcon/zk/v1/mask/terminal";

/// Distinct transcript for ZK Aerie. Frame every site and its payload or
/// challenge arity. Checkpointing before mask attempts clones only the sponge.
#[derive(Clone, Default)]
pub struct ZkTranscript(TranscriptSponge);

impl ZkTranscript {
    #[must_use]
    pub fn new() -> Self {
        let mut transcript = Self::default();
        transcript.bind("domain", b"aerie/falcon/zk/v1/piop");
        transcript
    }

    pub fn bind(&mut self, site: &str, payload: &[u8]) {
        self.frame(0, site, payload.len());
        self.0.absorb(payload);
    }

    fn frame(&mut self, kind: u8, site: &str, count: usize) {
        self.0.absorb(&[kind]);
        self.0.absorb(&(site.len() as u64).to_le_bytes());
        self.0.absorb(site.as_bytes());
        self.0.absorb(&(count as u64).to_le_bytes());
    }

    pub fn squeeze<const N: usize>(&mut self, site: &str) -> [u8; N] {
        self.frame(2, site, N);
        let mut value = [0; N];
        self.0.squeeze(&mut value);
        value
    }

    fn base(&mut self) -> F {
        loop {
            let mut bytes = [0; 8];
            self.0.squeeze(&mut bytes);
            if let Some(value) = F::from_bytes_le_checked(&bytes) {
                return value;
            }
        }
    }
}

impl ChallengeSource for ZkTranscript {
    fn challenge_extensions(
        &mut self,
        site: &str,
        count: usize,
    ) -> Result<Vec<E>, TranscriptOrderError> {
        self.frame(1, site, count);
        Ok((0..count)
            .map(|_| E::from_base_slice(&[self.base(), self.base()]))
            .collect())
    }
}

impl PioTranscript for ZkTranscript {
    fn absorb_proof(
        &mut self,
        site: &str,
        _: usize,
        payload: &[u8],
    ) -> Result<(), TranscriptOrderError> {
        self.bind(site, payload);
        Ok(())
    }
}

/// Indexes of all first operands in the Aerie part of the completion.
/// Stage 2 sends six range images followed by their six squares.
#[must_use]
pub fn continuation_layout(degree: FalconDegree, records: usize) -> (usize, Vec<PadIndex>) {
    let rounds = degree.logn() + records.ilog2() as usize;
    let sources = StageShapes::for_degree(degree).basis16_sources;
    let basis = 3 + 3 * rounds;
    let digits = basis + 2 * sources + 3 + 4 * rounds;
    let evaluations = digits + 12 + 3 * rounds;
    let operands = [1, 2]
        .into_iter()
        .chain((0..sources).map(|i| basis + 2 * i))
        .chain(digits..digits + 12)
        .chain(evaluations..evaluations + 9)
        .map(PadIndex)
        .collect();
    (evaluations + 9 + 2 * MASK_VARS + MASK_LIMBS, operands)
}

pub type Row = AffineRow<E>;

pub struct Continuation {
    pub relation: ResidualRelation<E>,
    pub stage3_point: Vec<E>,
    pub mask_point: Vec<E>,
    pub opening_claims: Vec<Row>,
    pub session: [u8; 32],
}

enum Challenges<'a> {
    Verifier(&'a mut ZkTranscript),
    Prover {
        values: std::slice::Iter<'a, (String, Vec<E>)>,
        session: [u8; 32],
    },
}

struct RelationBuilder<'a> {
    challenges: Challenges<'a>,
    messages: &'a [E],
    cursor: usize,
    relation: ResidualRelation<E>,
}

impl RelationBuilder<'_> {
    fn take(&mut self, site: &str, len: usize) -> Vec<Row> {
        let start = self.cursor;
        self.cursor += len;
        let values = &self.messages[start..self.cursor];
        if let Challenges::Verifier(transcript) = &mut self.challenges {
            transcript.bind(site, &encode_extensions(values));
        }
        values
            .iter()
            .enumerate()
            .map(|(i, &value)| Row::masked(value, PadIndex(start + i)))
            .collect()
    }

    fn challenge(&mut self, site: &str, count: usize) -> Vec<E> {
        match &mut self.challenges {
            Challenges::Verifier(transcript) => transcript
                .challenge_extensions(site, count)
                .expect("unbounded canonical sampler"),
            Challenges::Prover { values, .. } => {
                let (recorded_site, challenges) = values.next().expect("stage challenge");
                assert_eq!(recorded_site, site);
                assert_eq!(challenges.len(), count);
                challenges.clone()
            }
        }
    }

    fn ordinary(
        &mut self,
        stage: &str,
        rounds: usize,
        terms: usize,
        mut claim: Row,
    ) -> (Vec<E>, Row) {
        let mut point = Vec::with_capacity(rounds);
        for round in 0..rounds {
            let message = self.take(
                &format!("aerie/falcon/v1/{stage}/round/{round}/message"),
                terms,
            );
            let x = self.challenge(
                &format!("aerie/falcon/v1/{stage}/round/{round}/challenge"),
                1,
            )[0];
            claim = claim
                .scale(x)
                .add_scaled(&message[0], E::one() - x - x)
                .add_scaled(&message[1], x * (x - E::one()));
            if let Some(cubic) = message.get(2) {
                claim = claim.add_scaled(cubic, x * (x * x - E::one()));
            }
            point.push(x);
        }
        (point, claim)
    }

    fn product(&mut self, x: &Row, y: Row, z: Row) {
        self.relation.products.push(ProductRow {
            first: product_pair(x, y),
            rest: Vec::new(),
            z,
        });
    }

    fn product_sum(&mut self, pairs: Vec<ProductPair<E>>, z: Row) {
        let mut pairs = pairs.into_iter();
        let first = pairs.next().expect("Aerie stage has products");
        self.relation.products.push(ProductRow {
            first,
            rest: pairs.collect(),
            z,
        });
    }
}

fn product_pair(x: &Row, y: Row) -> ProductPair<E> {
    ProductPair {
        x: ProductOperand::Masked(x.as_masked_operand().expect("fixed first operand slot")),
        y,
    }
}

fn linear(combinations: impl IntoIterator<Item = (E, Row)>) -> Row {
    combinations
        .into_iter()
        .fold(Row::constant(E::zero()), |sum, (coefficient, row)| {
            sum.add_scaled(&row, coefficient)
        })
}

#[allow(clippy::too_many_arguments)]
pub fn replay<C>(
    mut transcript: ZkTranscript,
    geometry: &Geometry,
    profile: BalancedProfile,
    cores: &BalancedCores,
    output: &BalancedOutputs,
    public: &PublicInputs<'_, C>,
    pad_layout: &PadLayout,
    messages: &[E],
) -> Result<Continuation, AggregationError>
where
    C: Copy + Sync + Into<i64>,
{
    build_continuation(
        Challenges::Verifier(&mut transcript),
        geometry,
        output,
        public.records,
        pad_layout,
        messages,
        |lambda, projection, slack| cores.weights_at(geometry, profile, lambda, projection, slack),
        |projection| {
            super::ring::target_evaluation(
                geometry.degree,
                geometry.records,
                public.records,
                public.t,
                projection,
            )
        },
        |projection, point| {
            public
                .h
                .functional_evaluation(geometry.records, projection, point)
        },
    )
}

/// Build the residual rows from values already evaluated by the prover.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn continuation_from_prover(
    geometry: &Geometry,
    output: &BalancedOutputs,
    records: usize,
    pad_layout: &PadLayout,
    messages: &[E],
    challenges: &[(String, Vec<E>)],
    session: [u8; 32],
    projection_weights: [E; 3],
    target: E,
    ring: E,
) -> Result<Continuation, AggregationError> {
    build_continuation(
        Challenges::Prover {
            values: challenges.iter(),
            session,
        },
        geometry,
        output,
        records,
        pad_layout,
        messages,
        |_, _, _| projection_weights,
        |_| target,
        |_, _| ring,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_continuation(
    challenges: Challenges<'_>,
    geometry: &Geometry,
    output: &BalancedOutputs,
    records: usize,
    pad_layout: &PadLayout,
    messages: &[E],
    projection_weights: impl FnOnce(&[E; MASK_CELLS], &[E], &[E]) -> [E; 3],
    target: impl FnOnce(&[E]) -> E,
    ring: impl FnOnce(&[E], &[E]) -> E,
) -> Result<Continuation, AggregationError> {
    let degree = geometry.degree;
    let logn = geometry.logn;
    let rounds = logn + geometry.record_bits;
    let (expected, _) = continuation_layout(degree, geometry.records);
    if messages.len() != expected {
        return Err(MalformedProof::StageShape.into());
    }
    let mut replay = RelationBuilder {
        challenges,
        messages,
        cursor: 0,
        relation: ResidualRelation::new(pad_layout.clone(), 1),
    };
    let mu = replay.challenge(MU_SITE, MASK_VARS);
    let lambda: [E; MASK_CELLS] = eq_table(&mu).try_into().expect("eight-bit equality table");
    let mask = replay.take(MASK_CLAIMS_SITE, 3);
    for sign in &mask[1..] {
        replay.product(sign, sign.clone(), Row::constant(E::one()));
    }
    let output_claim = output
        .y
        .iter()
        .chain(&output.z)
        .zip(&lambda)
        .fold(E::zero(), |sum, (&v, &l)| sum + l.mul_base(v));
    let initial = Row::constant(output_claim)
        .add_scaled(&mask[0], -E::one())
        .add_scaled(&mask[1], lambda[NORM_SIGN])
        .add_scaled(&mask[2], lambda[RESIDUAL_SIGN]);
    let shapes = StageShapes::for_degree(degree);
    let sources = shapes.basis16_sources;
    let tau = replay.challenge(TAU_SITE, rounds);
    let gamma = replay.challenge(stage1::GAMMA_SITE, sources + 1);
    let proj_gamma = gamma[sources];
    let (point1, claim) = replay.ordinary("stage1", rounds, 3, initial.scale(proj_gamma));
    let claims1 = replay.take(stage1::TERMINAL_SITE, 2 * sources + 3);
    let projection = &claims1[2 * sources..];
    let (projection_point, slack_projection_point) =
        stage1::reindex_projection_points(degree, &point1);
    let [w_s1, w_e, w_delta] =
        projection_weights(&lambda, &projection_point, &slack_projection_point);
    let mut pairs = Vec::with_capacity(sources + 2);
    for (i, pair) in claims1[..2 * sources].as_chunks::<2>().0.iter().enumerate() {
        let skip = if i == 2 { logn } else { 0 };
        let weight =
            gamma[i] * inverse_power_of_two(skip) * eq_evaluation(&tau[skip..], &point1[skip..]);
        pairs.push(product_pair(&pair[0], pair[1].scale(weight)));
    }
    let norm = projection[0]
        .scale(w_s1)
        .add_scaled(&projection[1], inverse_power_of_two(logn - 2) * w_e);
    pairs.push(product_pair(&mask[1], norm.scale(proj_gamma)));
    pairs.push(product_pair(
        &mask[2],
        projection[2].scale(proj_gamma * w_delta),
    ));
    replay.product_sum(pairs, claim);

    let gamma = replay.challenge(stage2::GAMMA_SITE, shapes.stages[1].gamma_count);
    let mut claim = linear(
        gamma
            .iter()
            .copied()
            .zip(claims1[..2 * sources].iter().cloned()),
    );
    let mut point2 = Vec::with_capacity(rounds);
    for (round, &alpha) in point1.iter().enumerate() {
        let terms = replay.take(&format!("aerie/falcon/v1/stage2/round/{round}/message"), 4);
        let x = replay.challenge(
            &format!("aerie/falcon/v1/stage2/round/{round}/challenge"),
            1,
        )[0];
        let mut power = x;
        for term in terms {
            claim = claim.add_scaled(&term, power - alpha);
            power *= x;
        }
        point2.push(x);
    }
    let claims2 = replay.take(stage2::TERMINAL_SITE, 12);
    for i in 0..6 {
        replay.product(&claims2[i], claims2[i].clone(), claims2[i + 6].clone());
    }
    let mut constant_part = Row::constant(E::zero());
    let mut pairs = Vec::new();
    for ((i, quartic), &weight) in stage2::range_leaf::instances(degree)
        .into_iter()
        .zip(&gamma)
    {
        let [c0, c1, c2, c3, c4] = quartic.monomials().map(|c| weight * E::from_i64(c));
        constant_part = constant_part
            .add_scaled(&Row::constant(c0), E::one())
            .add_scaled(&claims2[i], c1);
        let high = Row::constant(c2)
            .add_scaled(&claims2[i], c3)
            .add_scaled(&claims2[i + 6], c4);
        pairs.push(product_pair(&claims2[i + 6], high));
    }
    replay.product_sum(pairs, claim.add_scaled(&constant_part, -E::one()));

    let gamma: [E; 12] = replay
        .challenge(stage3::GAMMA_SITE, 12)
        .try_into()
        .expect("twelve relations");
    let target = target(&projection_point);
    let public_claim = stage3::stage_claim(
        &gamma,
        &stage2::Stage2Output {
            point: point2.clone(),
            folded_digits: [E::zero(); 6],
        },
        degree,
        records,
        &stage1::Stage1Output {
            point: Vec::new(),
            basis16_claims: Vec::new(),
            projection_point: Vec::new(),
            slack_projection_point: Vec::new(),
            projection_claims: [E::zero(); 3],
        },
        target,
    );
    let claim = linear(gamma[..6].iter().copied().zip(claims2[..6].iter().cloned()))
        .add_scaled(&Row::constant(public_claim), E::one())
        .add_scaled(&projection[0], gamma[10] - gamma[9])
        .add_scaled(&projection[1], gamma[11])
        .add_scaled(&projection[2], gamma[9]);
    let (point3, claim) = replay.ordinary("stage3", rounds, 3, claim);
    let claims3 = replay.take(stage3::TERMINAL_SITE, 9);
    let coeff_eq = eq_evaluation(&point2, &point3);
    let row_eq = eq_evaluation(&point2[logn..], &point3[logn..]);
    let budget_eq = inverse_power_of_two(logn) * row_eq;
    let slack_eq = inverse_power_of_two(logn - 2) * row_eq;
    let mut pairs = Vec::new();
    for i in 0..6 {
        let (v, eq) = if i < 3 {
            (&claims3[i + 2], coeff_eq)
        } else {
            (&claims3[i + 3], budget_eq)
        };
        pairs.push(product_pair(
            v,
            v.add_scaled(&Row::constant(E::one()), E::one())
                .scale(gamma[i] * eq),
        ));
    }
    let [s1, slack, a0, a1, a2, sign, u0, u1, u2] = claims3.as_slice() else {
        unreachable!()
    };
    let magnitude_constant = E::from_i64(1_092);
    let magnitude = Row::constant(magnitude_constant)
        .add_scaled(a0, E::one())
        .add_scaled(a1, E::from_i64(8))
        .add_scaled(a2, E::from_i64(128));
    pairs.push(product_pair(sign, sign.scale(gamma[6] * coeff_eq)));
    pairs.push(product_pair(s1, s1.scale(gamma[7] * row_eq)));
    pairs.push(product_pair(slack, slack.scale(gamma[7] * slack_eq)));
    for (v, coefficient) in [(a0, 1), (a1, 8), (a2, 128)] {
        pairs.push(product_pair(
            v,
            magnitude.scale(E::from_i64(coefficient) * gamma[7] * row_eq),
        ));
    }
    let ring = ring(&projection_point, &point3);
    pairs.push(product_pair(sign, magnitude.scale(gamma[9] * ring)));
    let budget = u0
        .add_scaled(u1, E::from_i64(8))
        .add_scaled(u2, E::from_i64(64));
    let affines = a2
        .add_scaled(&Row::constant(E::from_i64(8)), E::one())
        .scale(gamma[8] * row_eq)
        .add_scaled(&budget, gamma[8] * budget_eq)
        .add_scaled(&magnitude, magnitude_constant * gamma[7] * row_eq)
        .add_scaled(&Row::constant(-E::one()), gamma[6] * coeff_eq)
        .add_scaled(s1, gamma[10] * eq_evaluation(&projection_point, &point3))
        .add_scaled(
            slack,
            gamma[11]
                * inverse_power_of_two(logn - 2)
                * eq_evaluation(&slack_projection_point, &point3[logn - 2..]),
        );
    replay.product_sum(pairs, claim.add_scaled(&affines, -E::one()));

    let alpha = replay.challenge(MASK_GAMMA_SITE, 2);
    let initial = mask[0]
        .add_scaled(&mask[1], alpha[0])
        .add_scaled(&mask[2], alpha[1]);
    let (mask_point, claim) = replay.ordinary("mask", MASK_VARS, 2, initial);
    let limbs = replay.take(MASK_TERMINAL_SITE, MASK_LIMBS);
    let scalar = linear(
        (0..MASK_LIMBS)
            .map(|limb| E::from_u64(1 << (LIMB_BITS * limb)))
            .zip(limbs.iter().cloned()),
    );
    let mask_eq = eq_table(&mask_point);
    let weight = eq_evaluation(&mu, &mask_point)
        + alpha[0] * mask_eq[NORM_SIGN]
        + alpha[1] * mask_eq[RESIDUAL_SIGN];
    replay
        .relation
        .affine
        .push(claim.add_scaled(&scalar, -weight));
    debug_assert_eq!(replay.cursor, expected);
    let session = match replay.challenges {
        Challenges::Verifier(transcript) => transcript.squeeze("pcs/session"),
        Challenges::Prover { values, session } => {
            assert_eq!(values.len(), 0);
            session
        }
    };
    Ok(Continuation {
        relation: replay.relation,
        stage3_point: point3,
        mask_point,
        opening_claims: claims3.into_iter().chain(limbs).collect(),
        session,
    })
}
