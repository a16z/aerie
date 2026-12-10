//! Aerie's Akita commitment presets and their generated fold-schedule
//! catalogs.

pub mod configs;

/// Application-owned catalogs for the five-group ZK aggregate and its
/// completion. Each length-prefixed section is an Akita catalog artifact.
#[doc(hidden)]
pub fn aggregate_zk_catalog(
    degree: usize,
    padded_records: usize,
) -> Result<Option<[&'static [u8]; 7]>, akita_error::AkitaError> {
    let mut bytes: &[u8] = match (degree, padded_records) {
        (512, 16) => include_bytes!("schedules/aggregate-zk-512-16.bin"),
        (512, 256) => include_bytes!("schedules/aggregate-zk-512-256.bin"),
        (512, 1024) => include_bytes!("schedules/aggregate-zk-512-1024.bin"),
        (512, 4096) => include_bytes!("schedules/aggregate-zk-512-4096.bin"),
        (512, 32768) => include_bytes!("schedules/aggregate-zk-512-32768.bin"),
        (512, 65536) => include_bytes!("schedules/aggregate-zk-512-65536.bin"),
        (1024, 16) => include_bytes!("schedules/aggregate-zk-1024-16.bin"),
        (1024, 1024) => include_bytes!("schedules/aggregate-zk-1024-1024.bin"),
        (1024, 32768) => include_bytes!("schedules/aggregate-zk-1024-32768.bin"),
        (1024, 65536) => include_bytes!("schedules/aggregate-zk-1024-65536.bin"),
        _ => return Ok(None),
    };
    let malformed = || akita_error::AkitaError::InvalidSetup("invalid aggregate ZK catalog".into());
    let mut artifacts = [&[][..]; 7];
    for artifact in &mut artifacts {
        let (len, remainder) = bytes.split_at_checked(4).ok_or_else(malformed)?;
        let len = u32::from_le_bytes(len.try_into().expect("four bytes")) as usize;
        (*artifact, bytes) = remainder.split_at_checked(len).ok_or_else(malformed)?;
    }
    if !bytes.is_empty() {
        return Err(malformed());
    }
    Ok(Some(artifacts))
}
