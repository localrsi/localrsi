//! Deterministic identity. IDs are derived from content, never from a clock or RNG.

use std::{fmt, str::FromStr};

use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as _};

use crate::error::IdError;

fn write_hex(bytes: &[u8], f: &mut fmt::Formatter<'_>) -> fmt::Result {
    bytes.iter().try_for_each(|b| write!(f, "{b:02x}"))
}

fn parse_hex<const N: usize>(text: &str) -> Result<[u8; N], IdError> {
    let raw = text.as_bytes();
    if raw.len() != N * 2 {
        return Err(IdError::Length {
            expected: N * 2,
            found: raw.len(),
        });
    }
    let nibble = |b: u8| match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        _ => Err(IdError::NotLowerHex),
    };
    let mut out = [0u8; N];
    for (slot, pair) in out.iter_mut().zip(raw.chunks_exact(2)) {
        *slot = (nibble(pair[0])? << 4) | nibble(pair[1])?;
    }
    Ok(out)
}

/// blake3-256. Text form: 64 lowercase hex chars. SQL form: 32-byte BLOB/BYTEA.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContentHash(pub [u8; 32]);

impl ContentHash {
    /// Hashes `parts` under a domain label. Each part is length-prefixed, so
    /// `["ab", "c"]` and `["a", "bc"]` never collide.
    #[must_use]
    pub fn of_parts(domain: &str, parts: &[&[u8]]) -> Self {
        let mut hasher = blake3::Hasher::new();
        for part in std::iter::once(domain.as_bytes()).chain(parts.iter().copied()) {
            hasher.update(&(part.len() as u64).to_le_bytes());
            hasher.update(part);
        }
        Self(*hasher.finalize().as_bytes())
    }

    /// Hashes the compact JSON encoding of a typed document.
    ///
    /// Field order is struct declaration order. Never pass a type containing
    /// `serde_json::Value` or `HashMap`: their key order is not part of the contract.
    pub fn of_json<T: Serialize>(domain: &str, value: &T) -> Result<Self, serde_json::Error> {
        Ok(Self::of_parts(domain, &[&serde_json::to_vec(value)?]))
    }
}

impl fmt::Display for ContentHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_hex(&self.0, f)
    }
}

impl fmt::Debug for ContentHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_hex(&self.0, f)
    }
}

impl FromStr for ContentHash {
    type Err = IdError;
    fn from_str(text: &str) -> Result<Self, IdError> {
        parse_hex(text).map(Self)
    }
}

impl Serialize for ContentHash {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for ContentHash {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        String::deserialize(deserializer)?
            .parse()
            .map_err(D::Error::custom)
    }
}

macro_rules! define_id {
    ($($(#[$doc:meta])* $name:ident => $domain:literal;)+) => {$(
        $(#[$doc])*
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(pub [u8; 16]);

        impl $name {
            /// First 16 bytes of a domain-separated blake3 over `parts`.
            #[must_use]
            pub fn derive(parts: &[&[u8]]) -> Self {
                let full = ContentHash::of_parts($domain, parts).0;
                let mut out = [0u8; 16];
                out.copy_from_slice(&full[..16]);
                Self(out)
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write_hex(&self.0, f)
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write_hex(&self.0, f)
            }
        }

        impl FromStr for $name {
            type Err = IdError;
            fn from_str(text: &str) -> Result<Self, IdError> {
                parse_hex(text).map(Self)
            }
        }

        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.collect_str(self)
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                String::deserialize(deserializer)?.parse().map_err(D::Error::custom)
            }
        }
    )+};
}

define_id! {
    /// `derive([config_hash, seed_le, run_ordinal_le])`
    RunId => "localrsi.run.v1";
    /// `derive([run_id, role_tag, agent_ordinal_le])`
    AgentId => "localrsi.agent.v1";
    /// `derive([run_id, agent_id, step_index_le, step_kind_tag, input_hash])`. This is the idempotency key.
    StepId => "localrsi.step.v1";
    /// `derive([run_id, sealed_hash, of_json(transform), of_json(shape), of_json(test),
    /// of_json(direction)])`, with `sealed_hash` of the measurement on Discovery. That SQL is
    /// already canonical and carries the filter, grouping and window, so equal hypotheses
    /// collapse even when their prose differs (MT-01). For an implicit comparison:
    /// `derive([run_id, sealed_hash, "group", group_ordinal_le])`.
    HypothesisId => "localrsi.hypothesis.v1";
    /// `derive([hypothesis_id, program_body_hash])`
    ProgramId => "localrsi.program.v1";
    /// `derive([program_id, entity_key, as_of_ms_le, horizon_ms_le])`
    PredictionId => "localrsi.prediction.v1";
    /// `derive([run_id, job_kind_tag, plan_hash])`
    TrainingJobId => "localrsi.training_job.v1";
    /// `derive([node_name, ca_certificate_der])`
    NodeId => "localrsi.node.v1";
    /// `derive([node_id, training_job_id, assignment_ordinal_le])`
    BatchId => "localrsi.rollout_batch.v1";
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_are_length_prefixed() {
        assert_ne!(
            ContentHash::of_parts("d", &[b"ab", b"c"]),
            ContentHash::of_parts("d", &[b"a", b"bc"])
        );
        assert_ne!(RunId::derive(&[b"x"]).0, AgentId::derive(&[b"x"]).0);
    }

    #[test]
    fn hex_round_trips_and_rejects_garbage() {
        let id = RunId::derive(&[b"seed"]);
        assert_eq!(id.to_string().parse::<RunId>().unwrap(), id);
        let hash = ContentHash::of_parts("d", &[]);
        assert_eq!(
            serde_json::from_str::<ContentHash>(&serde_json::to_string(&hash).unwrap()).unwrap(),
            hash
        );
        assert!("zz".parse::<RunId>().is_err());
        assert!("A".repeat(32).parse::<RunId>().is_err());
        assert!("é".repeat(16).parse::<RunId>().is_err());
    }
}
