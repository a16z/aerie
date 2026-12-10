//! Role-local prover channel adapter over the shared transcript state machine.
use crate::protocol::{
    instance::INSTANCE_BYTES,
    manifest::{CommitmentManifest, GroupRole},
};
use crate::substrate::OpeningField;
use aerie_falcon::protocol::pcs::COMPRESSED_COMMITMENT_COEFFICIENTS;

pub use aerie_falcon::protocol::transcript::*;
use akita_transcript::{ProverChannel, TranscriptSponge};
use jolt_transcript::{prover_transcript, ProverTranscript, Transcript};
use spongefish::DuplexSpongeInterface;

struct NativeProver(ProverChannel);
impl NativeState for NativeProver {
    fn public_message(&mut self, bytes: &[u8]) {
        self.0.append_bytes(bytes);
    }

    fn sponge_clone(&self) -> TranscriptSponge {
        self.0.duplex_sponge_state.clone()
    }

    fn squeeze(&mut self, bytes: &mut [u8]) {
        self.0.duplex_sponge_state.squeeze(bytes);
    }

    fn apply_work(&mut self, difficulty: u8) -> Result<(), TranscriptOrderError> {
        self.0
            .grind(u32::from(difficulty))
            .map_err(|_| TranscriptOrderError::WorkSearch { difficulty })
    }
}

/// Prover-owned native PIOP transcript. Prover and verifier use this same
/// registry but maintain independent Spongefish states.
pub struct ProtocolTranscript {
    core: TranscriptCore<NativeProver>,
}

impl ProtocolTranscript {
    /// Initialize a prover PIOP stream from the canonical instance record and
    /// absorb registry event 0.
    pub fn new(
        manifest: &CommitmentManifest,
        record: &[u8; INSTANCE_BYTES],
    ) -> Result<Self, TranscriptOrderError> {
        Self::new_inner(manifest, record, record)
    }

    #[cfg(any(test, feature = "internals"))]
    pub fn new_with_test_record(
        manifest: &CommitmentManifest,
        record: &[u8; INSTANCE_BYTES],
        registry_record: &[u8; INSTANCE_BYTES],
    ) -> Result<Self, TranscriptOrderError> {
        Self::new_inner(manifest, record, registry_record)
    }

    fn new_inner(
        manifest: &CommitmentManifest,
        record: &[u8; INSTANCE_BYTES],
        registry_record: &[u8; INSTANCE_BYTES],
    ) -> Result<Self, TranscriptOrderError> {
        let digest = crate::protocol::instance::digest(INSTANCE_LABEL.as_bytes(), record);
        let state = prover_transcript(&PIOP_PROTOCOL_TAG, &digest);
        Ok(Self {
            core: TranscriptCore::new(manifest, record, registry_record, NativeProver(state))?,
        })
    }

    /// Absorb the next canonical group commitment.
    pub fn absorb_group_commitment(
        &mut self,
        role: GroupRole,
        payload: &[u8],
    ) -> Result<(), TranscriptOrderError> {
        self.core.absorb(
            PROOF_KIND,
            commitment_site(role),
            COMPRESSED_COMMITMENT_COEFFICIENTS,
            payload,
        )
    }

    /// Sample the 32-byte clear-projection seed after all four commitments.
    pub fn derive_projection_seed(&mut self) -> Result<[u8; 32], TranscriptOrderError> {
        self.core.projection_seed()
    }

    /// Keep the native stream while confirming the registry reached the first
    /// stage event after the complete commitment prefix.
    pub fn finish(self) -> Result<Self, TranscriptOrderError> {
        self.core.require_next(6)?;
        Ok(self)
    }

    /// Export the PCS session after all stage-three terminal bytes.
    pub fn pcs_session(&mut self) -> Result<[u8; 32], TranscriptOrderError> {
        self.core.pcs_session()
    }

    /// Confirm that every registry event, including the PCS export, ran.
    pub fn ensure_complete(&self) -> Result<(), TranscriptOrderError> {
        self.core.ensure_complete()
    }

    /// Return the inline canonical PIOP work argument bytes.
    #[must_use]
    pub fn work_bytes(&self) -> &[u8] {
        self.core.state().0.narg_string()
    }

    #[cfg(any(test, feature = "internals"))]
    pub fn alter_export_prefix_for_test(&mut self) {
        self.core
            .state_mut()
            .public_message(b"test-only altered PIOP prefix");
    }
}

impl ChallengeSource for ProtocolTranscript {
    fn challenge_extensions(
        &mut self,
        site: &str,
        count: usize,
    ) -> Result<Vec<OpeningField>, TranscriptOrderError> {
        self.core.challenge_extensions(site, count)
    }
}

impl PioTranscript for ProtocolTranscript {
    fn absorb_proof(
        &mut self,
        site: &str,
        atom_count: usize,
        payload: &[u8],
    ) -> Result<(), TranscriptOrderError> {
        self.core.absorb(PROOF_KIND, site, atom_count, payload)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{projection::ProjectionOutputs, stage::StageShapes, FalconDegree};
    use crate::substrate::BaseField;
    use akita_transcript::{NonceAtom, GRINDING_NONCE_SLACK_BITS};
    use jolt_field::Ring as _;
    use jolt_transcript::verifier_transcript;
    use spongefish::NargReader;

    fn suffix<T: PioTranscript>(transcript: &mut T, degree: FalconDegree, records: usize) {
        let outputs = ProjectionOutputs {
            y: [BaseField::from_u64(0); crate::protocol::projection::NORM_TERMINAL_ROWS],
            z: [BaseField::from_u64(0); crate::protocol::projection::RESIDUAL_WIDTH],
        };
        crate::protocol::projection::absorb_outputs(&outputs, transcript).unwrap();
        let rounds = degree.logn() + records.trailing_zeros() as usize;
        let basis_count = StageShapes::for_degree(degree).basis16_sources;
        transcript.challenge_extensions(MU_SITE, 8).unwrap();
        transcript.challenge_extensions(TAU_SITE, rounds).unwrap();
        transcript
            .challenge_extensions(STAGE1_GAMMA_SITE, basis_count + 1)
            .unwrap();
        for stage_round in 0..rounds {
            transcript
                .absorb_extensions(
                    &format!("aerie/falcon/v1/stage1/round/{stage_round}/message"),
                    &[OpeningField::from_u64(0); 3],
                )
                .unwrap();
            transcript
                .challenge_extensions(
                    &format!("aerie/falcon/v1/stage1/round/{stage_round}/challenge"),
                    1,
                )
                .unwrap();
        }
        transcript
            .absorb_extensions(
                STAGE1_TERMINAL_SITE,
                &vec![OpeningField::from_u64(0); 2 * basis_count + 3],
            )
            .unwrap();
        let stage2_count = if degree == FalconDegree::Falcon512 {
            8
        } else {
            9
        };
        transcript
            .challenge_extensions(STAGE2_GAMMA_SITE, stage2_count)
            .unwrap();
        for stage_round in 0..rounds {
            transcript
                .absorb_extensions(
                    &format!("aerie/falcon/v1/stage2/round/{stage_round}/message"),
                    &[OpeningField::from_u64(0); 4],
                )
                .unwrap();
            transcript
                .challenge_extensions(
                    &format!("aerie/falcon/v1/stage2/round/{stage_round}/challenge"),
                    1,
                )
                .unwrap();
        }
        transcript
            .absorb_extensions(STAGE2_TERMINAL_SITE, &[OpeningField::from_u64(0); 6])
            .unwrap();
        transcript
            .challenge_extensions(STAGE3_GAMMA_SITE, 12)
            .unwrap();
        for stage_round in 0..rounds {
            transcript
                .absorb_extensions(
                    &format!("aerie/falcon/v1/stage3/round/{stage_round}/message"),
                    &[OpeningField::from_u64(0); 3],
                )
                .unwrap();
            transcript
                .challenge_extensions(
                    &format!("aerie/falcon/v1/stage3/round/{stage_round}/challenge"),
                    1,
                )
                .unwrap();
        }
        transcript
            .absorb_extensions(STAGE3_TERMINAL_SITE, &[OpeningField::from_u64(0); 9])
            .unwrap();
    }

    fn prover_prefix(
        degree: FalconDegree,
        live_rows: usize,
    ) -> (
        ProtocolTranscript,
        CommitmentManifest,
        [u8; INSTANCE_BYTES],
        usize,
    ) {
        let manifest = CommitmentManifest::for_batch_of(degree, live_rows).unwrap();
        let records = manifest.padded_records();
        let record = test_record(&manifest);
        let mut prover = ProtocolTranscript::new(&manifest, &record).unwrap();
        for role in [
            GroupRole::S1,
            GroupRole::Slack,
            GroupRole::S2Sources,
            GroupRole::Budget,
        ] {
            let payload = encode_extensions(
                &[OpeningField::from_u64(u64::from(role.transcript_id()));
                    COMPRESSED_COMMITMENT_COEFFICIENTS / 2],
            );
            prover.absorb_group_commitment(role, &payload).unwrap();
        }
        prover.derive_projection_seed().unwrap();
        (prover.finish().unwrap(), manifest, record, records)
    }

    fn verifier_prefix(
        manifest: &CommitmentManifest,
        record: &[u8; INSTANCE_BYTES],
        work: &[u8],
    ) -> VerifierProtocolTranscript {
        let mut verifier = VerifierProtocolTranscript::new(manifest, record, work).unwrap();
        for role in [
            GroupRole::S1,
            GroupRole::Slack,
            GroupRole::S2Sources,
            GroupRole::Budget,
        ] {
            let payload = encode_extensions(
                &[OpeningField::from_u64(u64::from(role.transcript_id()));
                    COMPRESSED_COMMITMENT_COEFFICIENTS / 2],
            );
            verifier.absorb_group_commitment(role, &payload).unwrap();
        }
        verifier.derive_projection_seed().unwrap();
        verifier.finish().unwrap()
    }

    #[test]
    fn found_nonce_satisfies_the_predicate_and_a_flipped_byte_rejects() {
        let difficulty = 4_u8;
        let nonce_bits = difficulty + GRINDING_NONCE_SLACK_BITS;
        let statement = *b"grinding-transition";
        let mut prover = NativeProver(prover_transcript(&PIOP_PROTOCOL_TAG, &statement));
        prover.public_message(b"test work prefix");
        prover.apply_work(difficulty).expect("bounded work search");
        let work = prover.0.narg_string().to_vec();

        let check = |work: &[u8]| {
            let mut verifier = NativeVerifier::from_state(
                verifier_transcript(&PIOP_PROTOCOL_TAG, &statement, &[]),
                work,
            );
            verifier.public_message(b"test work prefix");
            verifier.apply_work(difficulty)?;
            verifier.check_work_eof()
        };
        check(&work).expect("found nonce verifies");
        let out_of_range = NonceAtom::new(1_u32 << nonce_bits).wire().as_ref().to_vec();
        let mut trailing = work.clone();
        trailing.push(0);
        for malformed in [
            &[][..],
            &[0x80][..],
            &[0x80, 0x00][..],
            out_of_range.as_slice(),
        ] {
            assert_eq!(check(malformed), Err(TranscriptOrderError::NonceEncoding));
        }
        assert_eq!(check(&trailing), Err(TranscriptOrderError::TrailingBytes));

        let mut rejected_flip = None;
        'outer: for index in 0..work.len() {
            for bit in 0..7 {
                let mut changed = work.clone();
                changed[index] ^= 1 << bit;
                let Ok(candidate) = NargReader::new(&changed).read::<NonceAtom>() else {
                    continue;
                };
                if candidate.wire().as_ref().len() != changed.len()
                    || u64::from(candidate.into_inner()) >= (1_u64 << nonce_bits)
                {
                    continue;
                }
                if matches!(
                    check(&changed),
                    Err(TranscriptOrderError::InvalidWork { difficulty: 4 })
                ) {
                    rejected_flip = Some(changed);
                    break 'outer;
                }
            }
        }
        let rejected_flip = rejected_flip.expect("a canonical in-range byte flip rejects");
        assert_eq!(
            check(&rejected_flip),
            Err(TranscriptOrderError::InvalidWork { difficulty })
        );
    }

    #[test]
    fn complete_registry_prover_and_verifier_match_golden_pcs_sessions() {
        let actual = [(FalconDegree::Falcon512, 4), (FalconDegree::Falcon1024, 2)].map(
            |(degree, live_rows)| {
                let (mut prover, manifest, record, records) = prover_prefix(degree, live_rows);
                suffix(&mut prover, degree, records);
                let mut verifier = verifier_prefix(&manifest, &record, prover.work_bytes());
                suffix(&mut verifier, degree, records);
                let prover_session = prover.pcs_session().unwrap();
                let verifier_session = verifier.pcs_session().unwrap();
                assert_eq!(prover_session, verifier_session);
                prover.ensure_complete().unwrap();
                verifier.ensure_complete().unwrap();
                prover_session
            },
        );
        assert_eq!(
            actual,
            [
                [
                    30, 29, 167, 112, 215, 55, 255, 38, 113, 148, 192, 48, 175, 249, 214, 68, 182,
                    96, 250, 0, 134, 140, 33, 191, 6, 73, 224, 197, 126, 109, 149, 159
                ],
                [
                    187, 40, 62, 190, 205, 142, 167, 222, 8, 206, 60, 96, 229, 42, 220, 45, 157,
                    183, 57, 159, 171, 122, 2, 112, 166, 99, 242, 164, 38, 255, 101, 226
                ]
            ]
        );
    }

    fn test_record(manifest: &CommitmentManifest) -> [u8; INSTANCE_BYTES] {
        let binding = manifest.binding_bytes();
        let mut record = [0; INSTANCE_BYTES];
        record[..27].copy_from_slice(&binding[..27]);
        record[60..302].copy_from_slice(&binding[27..]);
        record
    }
}
