//! Checked-in schedule families for Falcon's ZK source and completion PCS.

use std::sync::OnceLock;

use akita_config::{
    proof_optimized::fp64::{DenseBounded, ExtensionField, Field},
    CommitmentConfig, TrustedScheduleCatalog,
};
use akita_error::AkitaError;
use akita_params::{ChunkedWitnessCfg, PolynomialGroupLayout, ScheduleLookupKey};
use akita_zk_common::{AkitaZkProfile, CompletionFp64Aux2, CompletionFp64Z26, Q64Ext2Profile};

/// Hiding Falcon source commitments with Akita's `DenseBounded` search policy.
#[derive(Clone, Copy, Debug)]
pub struct FalconZkSource<const WIDTH: u32>;

impl<const WIDTH: u32> CommitmentConfig for FalconZkSource<WIDTH> {
    type Field = Field;
    type ExtField = ExtensionField;
    const IS_ZK: bool = true;
    const RING_DIMENSION_SCHEDULE: akita_config::RingDimensionSchedule =
        DenseBounded::RING_DIMENSION_SCHEDULE;

    fn schedule_family_name() -> &'static str {
        "aerie_falcon_q64_ext2"
    }

    fn decomposition() -> akita_params::DecompositionParams {
        akita_params::DecompositionParams {
            log_commit_bound: WIDTH,
            ..DenseBounded::decomposition()
        }
    }

    fn ring_challenge_config(
        d: usize,
    ) -> Result<akita_challenges::SparseChallengeConfig, AkitaError> {
        DenseBounded::ring_challenge_config(d)
    }

    fn sis_modulus_profile() -> akita_params::SisModulusProfileId {
        Q64Ext2Profile::MODULUS_PROFILE
    }

    fn opening_basis_range() -> (u32, u32) {
        DenseBounded::opening_basis_range()
    }

    fn inner_basis_range() -> (u32, u32) {
        DenseBounded::inner_basis_range()
    }

    fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
        DenseBounded::committed_source_class()
    }
}

pub type MainSource = FalconZkSource<14>;
pub type BudgetSource = FalconZkSource<4>;

const CHUNKING: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();

macro_rules! embedded_catalog {
    ($get:ident, $config:ty, $file:literal) => {
        /// Validate the embedded catalog once and share it across setups.
        pub fn $get() -> Result<&'static TrustedScheduleCatalog<$config>, AkitaError> {
            static CATALOG: OnceLock<Result<TrustedScheduleCatalog<$config>, AkitaError>> =
                OnceLock::new();
            CATALOG
                .get_or_init(|| {
                    TrustedScheduleCatalog::from_artifact_bytes(
                        include_bytes!(concat!("schedules/", $file, ".aks")),
                        CHUNKING,
                    )
                })
                .as_ref()
                .map_err(|error| AkitaError::InvalidSetup(error.to_string()))
        }
    };
}

embedded_catalog!(width14, MainSource, "aerie_zk_fp64_width14");
embedded_catalog!(width4, BudgetSource, "aerie_zk_fp64_width4");
embedded_catalog!(aggregate, MainSource, "aerie_zk_fp64_aggregate");
embedded_catalog!(standalone, BudgetSource, "aerie_zk_fp64_standalone");
embedded_catalog!(
    completion_z,
    CompletionFp64Z26,
    "aerie_zk_fp64_completion_z26"
);
embedded_catalog!(
    completion_aux,
    CompletionFp64Aux2,
    "aerie_zk_fp64_completion_aux2"
);

/// Isolate the selected row for setup sizing and the per-shape transcript binding.
pub fn selected_row<C: CommitmentConfig>(
    catalog: &TrustedScheduleCatalog<C>,
    key: &ScheduleLookupKey,
) -> Result<TrustedScheduleCatalog<C>, AkitaError> {
    let row = catalog.resolve_key(key)?;
    TrustedScheduleCatalog::try_from_rows(
        [(row.profiles().clone(), row.schedule().clone())],
        CHUNKING,
    )
}

pub fn completion_rows(
    nu_z: usize,
    nu_aux: usize,
) -> Result<
    (
        TrustedScheduleCatalog<CompletionFp64Z26>,
        TrustedScheduleCatalog<CompletionFp64Aux2>,
    ),
    AkitaError,
> {
    let z_key = ScheduleLookupKey::single(PolynomialGroupLayout::new(nu_z, 1));
    let z = completion_z()?;
    let z_profile = z.resolve_key(&z_key)?.profiles().final_group;
    let aux_key = ScheduleLookupKey {
        precommitteds: vec![z_profile],
        ..ScheduleLookupKey::single(PolynomialGroupLayout::new(nu_aux, 1))
    };
    Ok((
        selected_row(z, &z_key)?,
        selected_row(completion_aux()?, &aux_key)?,
    ))
}
