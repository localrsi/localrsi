//! From an error to one of the exit codes of `01` section 2.2.

use std::fmt;

use localrsi_types::error::{
    ClusterError, DataError, InferenceError, ProgramError, SidecarError, StoreError, SwarmError,
    TrainerError,
};

use crate::cli::Exit;

/// An error that already knows its exit code.
#[derive(Debug)]
pub struct Refused {
    pub exit: Exit,
    pub message: String,
}

impl fmt::Display for Refused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Refused {}

pub fn refuse(exit: Exit, message: impl Into<String>) -> anyhow::Error {
    Refused {
        exit,
        message: message.into(),
    }
    .into()
}

/// The first cause in the chain that says what kind of failure this is.
pub fn exit_of(error: &anyhow::Error) -> Exit {
    for cause in error.chain() {
        let exit = if let Some(refused) = cause.downcast_ref::<Refused>() {
            Some(refused.exit)
        } else if let Some(error) = cause.downcast_ref::<SwarmError>() {
            Some(swarm(error))
        } else if let Some(error) = cause.downcast_ref::<DataError>() {
            Some(data(error))
        } else if let Some(error) = cause.downcast_ref::<InferenceError>() {
            Some(inference(error))
        } else if let Some(error) = cause.downcast_ref::<StoreError>() {
            Some(store(error))
        } else if let Some(error) = cause.downcast_ref::<TrainerError>() {
            Some(trainer(error))
        } else if let Some(error) = cause.downcast_ref::<ClusterError>() {
            Some(cluster(error))
        } else if let Some(error) = cause.downcast_ref::<SidecarError>() {
            Some(sidecar(error))
        } else {
            cause.downcast_ref::<ProgramError>().map(program)
        };
        if let Some(exit) = exit {
            return exit;
        }
    }
    Exit::Failure
}

fn swarm(error: &SwarmError) -> Exit {
    match error {
        SwarmError::Data(error) => data(error),
        SwarmError::Inference(error) => inference(error),
        SwarmError::Store(error) => store(error),
        SwarmError::Trainer(error) => trainer(error),
        SwarmError::Cluster(error) => cluster(error),
        SwarmError::Program(error) => program(error),
        SwarmError::Config { .. } => Exit::Usage,
        _ => Exit::Failure,
    }
}

fn data(error: &DataError) -> Exit {
    match error {
        DataError::Guard(_) | DataError::Role { .. } | DataError::IsolationTooWeak => Exit::Policy,
        // No table can be split safely, or the audit found a blocker (PRD 2.4, 2.5).
        DataError::Split { .. } => Exit::AuditBlocked,
        _ => Exit::Failure,
    }
}

fn inference(error: &InferenceError) -> Exit {
    match error {
        InferenceError::EgressDenied { .. } => Exit::Policy,
        InferenceError::NotImplemented(_) => Exit::Failure,
        _ => Exit::NoBackend,
    }
}

fn store(error: &StoreError) -> Exit {
    match error {
        StoreError::LeaseHeld { .. } => Exit::Policy,
        _ => Exit::Failure,
    }
}

fn trainer(error: &TrainerError) -> Exit {
    match error {
        TrainerError::DoesNotFit { .. } => Exit::Preflight,
        TrainerError::Sidecar(error) => sidecar(error),
        _ => Exit::Failure,
    }
}

fn cluster(error: &ClusterError) -> Exit {
    match error {
        ClusterError::RdmaUnavailable { .. } => Exit::Preflight,
        ClusterError::Refused { .. } | ClusterError::JoinCode => Exit::Policy,
        _ => Exit::Failure,
    }
}

fn sidecar(error: &SidecarError) -> Exit {
    match error {
        SidecarError::MemoryCeiling { .. } => Exit::Preflight,
        _ => Exit::Failure,
    }
}

fn program(error: &ProgramError) -> Exit {
    match error {
        ProgramError::NotCertified | ProgramError::HashMismatch => Exit::Policy,
        _ => Exit::Failure,
    }
}

#[cfg(test)]
mod tests {
    use localrsi_types::inference::EgressClass;

    use super::*;

    #[test]
    fn causes_map_to_their_codes() {
        let egress = InferenceError::EgressDenied {
            needed: EgressClass::Transcripts,
            allowed: EgressClass::None,
        };
        assert_eq!(exit_of(&SwarmError::from(egress).into()), Exit::Policy);
        let split = DataError::Split {
            reason: "x".to_owned(),
        };
        assert_eq!(exit_of(&anyhow::Error::from(split)), Exit::AuditBlocked);
        let config = SwarmError::Config {
            reason: "x".to_owned(),
        };
        assert_eq!(exit_of(&config.into()), Exit::Usage);
        let wrapped = refuse(Exit::GateFailed, "no").context("bench");
        assert_eq!(exit_of(&wrapped), Exit::GateFailed);
        assert_eq!(exit_of(&anyhow::anyhow!("other")), Exit::Failure);
    }
}
