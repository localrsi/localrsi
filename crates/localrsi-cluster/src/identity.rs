//! Keys, certificates, join codes and bearer tokens (FR-079).
//!
//! | File in `identity_dir` | On | Content |
//! | :--- | :--- | :--- |
//! | `ca.der`, `ca.key` | Coordinator | Cluster CA |
//! | `epoch` | Coordinator | Number of starts. First half of the lease tokens of `generate` |
//! | `node-<id>.json` | Coordinator | Certificate fingerprint and bearer **hash** of one worker |
//! | `ca.der`, `node.der`, `node.key`, `bearer`, `worker.json` | Worker | Its own identity |
//!
//! Certificates have no useful expiry: a node is removed by revoking it, and no clock is
//! compared between machines.

use std::{io, path::Path};

use localrsi_types::{
    error::{Cause, ClusterError},
    id::{ContentHash, NodeId},
};
use rcgen::{
    BasicConstraints, CertificateParams, CertificateSigningRequestParams, CertifiedIssuer, DnType,
    ExtendedKeyUsagePurpose, IsCa, Issuer, KeyPair, KeyUsagePurpose,
};
use serde::{Deserialize, Serialize};
use tonic::transport::{Certificate, ClientTlsConfig, Identity, ServerTlsConfig};

use crate::files;

/// The only name for which the coordinator has a certificate. Workers check it, so another
/// worker cannot pose as the coordinator.
pub(crate) const COORDINATOR_NAME: &str = "coordinator.localrsi.internal";
const NODE_FILE_SCHEMA: u32 = 1;
const NAME_MAX: usize = 63;

pub(crate) fn transport(cause: impl Into<Cause>) -> ClusterError {
    ClusterError::Transport(cause.into())
}

pub(crate) fn refused(reason: impl Into<String>) -> ClusterError {
    ClusterError::Refused {
        reason: reason.into(),
    }
}

/// Error kinds only: system messages can hold absolute paths.
pub(crate) fn file_error(what: &str, error: &io::Error) -> ClusterError {
    transport(format!("{what}: {}", error.kind()))
}

pub(crate) fn random<const N: usize>() -> Result<[u8; N], ClusterError> {
    let mut bytes = [0; N];
    getrandom::fill(&mut bytes).map_err(|_| transport("the system has no random bytes"))?;
    Ok(bytes)
}

/// Letters, digits, `.`, `_` and `-`, at most 63, not starting with `-` or `.`.
pub(crate) fn valid_name(name: &str) -> bool {
    let plain = |byte: u8| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-');
    (1..=NAME_MAX).contains(&name.len()) && name.bytes().all(plain) && !name.starts_with(['-', '.'])
}

pub(crate) fn fingerprint(certificate_der: &[u8]) -> ContentHash {
    ContentHash::of_parts("localrsi.node_cert.v1", &[certificate_der])
}

/// `tonic` takes PEM only.
fn pem(label: &str, der: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut text = format!("-----BEGIN {label}-----\n");
    for line in der.chunks(48) {
        for group in line.chunks(3) {
            let bits = group
                .iter()
                .fold(0_u32, |bits, byte| bits << 8 | u32::from(*byte))
                << (8 * (3 - group.len()));
            for place in 0..4 {
                if place <= group.len() {
                    let index = (bits >> (18 - 6 * place)) & 63;
                    text.push(char::from(ALPHABET[index as usize]));
                } else {
                    text.push('=');
                }
            }
        }
        text.push('\n');
    }
    text.push_str(&format!("-----END {label}-----\n"));
    text
}

fn certificate_pem(der: &[u8]) -> String {
    pem("CERTIFICATE", der)
}

/// 128 random bits, shown as 26 base32 characters. Never sent, never logged.
#[derive(Clone)]
pub(crate) struct JoinSecret([u8; 16]);

const BASE32: &[u8; 32] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";

impl JoinSecret {
    pub fn generate() -> Result<Self, ClusterError> {
        random().map(Self)
    }

    pub fn code(&self) -> String {
        let value = u128::from_be_bytes(self.0);
        // 26 characters hold 130 bits. The last two are zero.
        (0..26)
            .map(|place| {
                let index = if place < 25 {
                    (value >> (123 - 5 * place)) & 31
                } else {
                    (value << 2) & 31
                };
                char::from(BASE32[index as usize])
            })
            .collect()
    }

    /// Ignores case, spaces and hyphens.
    pub fn parse(code: &str) -> Result<Self, ClusterError> {
        let mut value = 0_u128;
        let mut count = 0;
        for byte in code.bytes().filter(|byte| !matches!(byte, b' ' | b'-')) {
            let digit = BASE32
                .iter()
                .position(|known| *known == byte.to_ascii_uppercase())
                .ok_or(ClusterError::JoinCode)? as u128;
            count += 1;
            value = match count {
                1..=25 => value << 5 | digit,
                26 if digit & 3 == 0 => value << 3 | digit >> 2,
                _ => return Err(ClusterError::JoinCode),
            };
        }
        if count == 26 {
            Ok(Self(value.to_be_bytes()))
        } else {
            Err(ClusterError::JoinCode)
        }
    }

    /// Keyed blake3. Every part is length-prefixed, so no byte can move from one field to the
    /// next. Comparing two [`blake3::Hash`] values, or one with bytes, takes constant time.
    pub fn mac(&self, label: &str, parts: &[&[u8]]) -> blake3::Hash {
        let key = blake3::derive_key("localrsi.cluster.pairing.v1", &self.0);
        let mut hasher = blake3::Hasher::new_keyed(&key);
        for part in std::iter::once(label.as_bytes()).chain(parts.iter().copied()) {
            hasher.update(&(part.len() as u64).to_le_bytes());
            hasher.update(part);
        }
        hasher.finalize()
    }

    /// Both sides compute the token of a node, so it never crosses the plaintext listener.
    pub fn bearer(&self, nonce: &[u8], node: NodeId) -> String {
        self.mac("bearer", &[nonce, &node.0]).to_hex().to_string()
    }
}

/// What the coordinator keeps of a bearer token.
pub(crate) fn bearer_hash(token: &[u8]) -> blake3::Hash {
    blake3::hash(token)
}

/// The cluster CA. Signs one certificate per node.
pub(crate) struct Authority {
    issuer: Issuer<'static, KeyPair>,
    pub certificate_der: Vec<u8>,
}

impl Authority {
    /// Reads the CA from `dir`, or makes one.
    pub fn open(dir: &Path) -> Result<Self, ClusterError> {
        let read = |name: &str| {
            files::read_optional(&dir.join(name)).map_err(|error| file_error(name, &error))
        };
        let (certificate_der, key_pem) = match (read("ca.der")?, read("ca.key")?) {
            (Some(der), Some(key)) => (der, key),
            // The certificate is written last, so a key alone was never used.
            (None, _) => Self::create(dir)?,
            (Some(_), None) => return Err(refused("the key of the cluster CA is missing")),
        };
        let key = std::str::from_utf8(&key_pem)
            .map_err(transport)
            .and_then(|pem| KeyPair::from_pem(pem).map_err(transport))?;
        let issuer =
            Issuer::from_ca_cert_der(&certificate_der.as_slice().into(), key).map_err(transport)?;
        Ok(Self {
            issuer,
            certificate_der,
        })
    }

    fn create(dir: &Path) -> Result<(Vec<u8>, Vec<u8>), ClusterError> {
        let mut params = CertificateParams::new(vec![]).map_err(transport)?;
        params.is_ca = IsCa::Ca(BasicConstraints::Constrained(0));
        params.key_usages = vec![KeyUsagePurpose::KeyCertSign];
        params
            .distinguished_name
            .push(DnType::CommonName, "localrsi cluster CA");
        let key = KeyPair::generate().map_err(transport)?;
        let key_pem = key.serialize_pem().into_bytes();
        let issuer = CertifiedIssuer::self_signed(params, key).map_err(transport)?;
        let der = issuer.der().to_vec();
        for (name, bytes) in [("ca.key", &key_pem), ("ca.der", &der)] {
            files::write_atomic(dir, name, bytes).map_err(|error| file_error(name, &error))?;
        }
        Ok((der, key_pem))
    }

    fn params(name: &str) -> Result<CertificateParams, ClusterError> {
        let mut params = CertificateParams::new(vec![name.to_owned()]).map_err(transport)?;
        params.distinguished_name.push(DnType::CommonName, name);
        params.key_usages = vec![KeyUsagePurpose::DigitalSignature];
        params.extended_key_usages = vec![
            ExtendedKeyUsagePurpose::ServerAuth,
            ExtendedKeyUsagePurpose::ClientAuth,
        ];
        params.use_authority_key_identifier_extension = true;
        Ok(params)
    }

    /// Takes only the public key from the request. Names, usages and CA flags that a worker
    /// asks for are ignored.
    pub fn sign(&self, node: NodeId, csr_der: &[u8]) -> Result<Vec<u8>, ClusterError> {
        let request = CertificateSigningRequestParams::from_der(&csr_der.into())
            .map_err(|_| refused("the key-signing request is not valid"))?;
        let certificate = Self::params(&format!("{node}.worker.localrsi.internal"))?
            .signed_by(&request.public_key, &self.issuer)
            .map_err(transport)?;
        Ok(certificate.der().to_vec())
    }

    /// A new certificate for this start of the coordinator. Clients must present one of ours.
    pub fn server_tls(&self) -> Result<ServerTlsConfig, ClusterError> {
        let key = KeyPair::generate().map_err(transport)?;
        let certificate = Self::params(COORDINATOR_NAME)?
            .signed_by(&key, &self.issuer)
            .map_err(transport)?;
        Ok(ServerTlsConfig::new()
            .identity(Identity::from_pem(certificate.pem(), key.serialize_pem()))
            .client_ca_root(Certificate::from_pem(certificate_pem(
                &self.certificate_der,
            ))))
    }
}

/// Counts starts, so a lease token of an earlier process never equals a new one (CP-145).
pub(crate) fn next_epoch(dir: &Path) -> Result<u64, ClusterError> {
    let failed = |error: io::Error| file_error("epoch", &error);
    let last = match files::read_optional(&dir.join("epoch")).map_err(failed)? {
        None => 0,
        Some(bytes) => std::str::from_utf8(&bytes)
            .ok()
            .and_then(|text| text.trim().parse::<u64>().ok())
            .ok_or_else(|| refused("the epoch file is damaged"))?,
    };
    let next = last
        .checked_add(1)
        .filter(|next| *next < 1 << 32)
        .ok_or_else(|| refused("the epoch file is damaged"))?;
    files::write_atomic(dir, "epoch", next.to_string().as_bytes()).map_err(failed)?;
    Ok(next)
}

/// Coordinator side of one pairing.
#[derive(Serialize, Deserialize)]
pub(crate) struct NodeFile {
    schema_version: u32,
    pub node_id: NodeId,
    pub fingerprint: ContentHash,
    /// Plain blake3 of the token, in hex. The token has 256 random bits, so no salt is needed.
    bearer_hash: String,
}

impl NodeFile {
    pub fn new(node_id: NodeId, fingerprint: ContentHash, token: &str) -> Self {
        Self {
            schema_version: NODE_FILE_SCHEMA,
            node_id,
            fingerprint,
            bearer_hash: bearer_hash(token.as_bytes()).to_hex().to_string(),
        }
    }

    fn name(node: NodeId) -> String {
        format!("node-{node}.json")
    }

    pub fn bearer_hash(&self) -> Result<blake3::Hash, ClusterError> {
        blake3::Hash::from_hex(&self.bearer_hash).map_err(|_| refused("a node file is damaged"))
    }

    pub fn save(&self, dir: &Path) -> Result<(), ClusterError> {
        let bytes = serde_json::to_vec(self).map_err(transport)?;
        files::write_atomic(dir, &Self::name(self.node_id), &bytes)
            .map(|_| ())
            .map_err(|error| file_error("node file", &error))
    }

    pub fn load(dir: &Path, node: NodeId) -> Result<Option<Self>, ClusterError> {
        let bytes = files::read_optional(&dir.join(Self::name(node)))
            .map_err(|error| file_error("node file", &error))?;
        let Some(bytes) = bytes else { return Ok(None) };
        let file: Self =
            serde_json::from_slice(&bytes).map_err(|_| refused("a node file is damaged"))?;
        if file.schema_version == NODE_FILE_SCHEMA && file.node_id == node {
            Ok(Some(file))
        } else {
            Err(refused("a node file is damaged"))
        }
    }

    pub fn delete(dir: &Path, node: NodeId) -> Result<(), ClusterError> {
        match std::fs::remove_file(dir.join(Self::name(node))) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => {
                Err(file_error("node file", &error))
            }
            _ => Ok(()),
        }
    }
}

/// `worker.json`.
#[derive(Serialize, Deserialize)]
struct WorkerFile {
    schema_version: u32,
    node_id: NodeId,
    coordinator: std::net::SocketAddr,
}

/// What `cluster join` leaves behind. Not `Debug`: it holds the private key and the token.
pub(crate) struct WorkerIdentity {
    pub node_id: NodeId,
    pub coordinator: std::net::SocketAddr,
    pub ca_der: Vec<u8>,
    pub certificate_der: Vec<u8>,
    pub key_pem: String,
    pub bearer: String,
}

impl WorkerIdentity {
    pub fn save(&self, dir: &Path) -> Result<(), ClusterError> {
        let record = serde_json::to_vec(&WorkerFile {
            schema_version: NODE_FILE_SCHEMA,
            node_id: self.node_id,
            coordinator: self.coordinator,
        })
        .map_err(transport)?;
        files::private_dir(dir).map_err(|error| file_error("identity directory", &error))?;
        for (name, bytes) in [
            ("ca.der", self.ca_der.as_slice()),
            ("node.der", &self.certificate_der),
            ("node.key", self.key_pem.as_bytes()),
            ("bearer", self.bearer.as_bytes()),
            ("worker.json", &record),
        ] {
            files::write_atomic(dir, name, bytes).map_err(|error| file_error(name, &error))?;
        }
        Ok(())
    }

    pub fn load(dir: &Path) -> Result<Self, ClusterError> {
        let read = |name: &str| {
            files::read_optional(&dir.join(name))
                .map_err(|error| file_error(name, &error))?
                .ok_or_else(|| {
                    refused("this machine is not paired: run `localrsi cluster join` first")
                })
        };
        let text = |name: &str| {
            String::from_utf8(read(name)?).map_err(|_| refused(format!("`{name}` is damaged")))
        };
        let record: WorkerFile = serde_json::from_slice(&read("worker.json")?)
            .map_err(|_| refused("`worker.json` is damaged"))?;
        if record.schema_version != NODE_FILE_SCHEMA {
            return Err(refused("`worker.json` has an unknown schema version"));
        }
        Ok(Self {
            node_id: record.node_id,
            coordinator: record.coordinator,
            ca_der: read("ca.der")?,
            certificate_der: read("node.der")?,
            key_pem: text("node.key")?,
            bearer: text("bearer")?,
        })
    }

    pub fn client_tls(&self) -> ClientTlsConfig {
        ClientTlsConfig::new()
            .domain_name(COORDINATOR_NAME)
            .ca_certificate(Certificate::from_pem(certificate_pem(&self.ca_der)))
            .identity(Identity::from_pem(
                certificate_pem(&self.certificate_der),
                &self.key_pem,
            ))
    }
}

/// A key pair and the request for its certificate, in DER.
pub(crate) fn signing_request(node_name: &str) -> Result<(String, Vec<u8>), ClusterError> {
    let key = KeyPair::generate().map_err(transport)?;
    let mut params = CertificateParams::new(vec![]).map_err(transport)?;
    params
        .distinguished_name
        .push(DnType::CommonName, node_name);
    let request = params.serialize_request(&key).map_err(transport)?;
    Ok((key.serialize_pem(), request.der().to_vec()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_join_code_round_trips_and_rejects_typing_errors() {
        for bytes in [[0; 16], [255; 16], *b"0123456789abcdef"] {
            let secret = JoinSecret(bytes);
            let code = secret.code();
            assert_eq!(code.len(), 26);
            assert_eq!(JoinSecret::parse(&code).unwrap().0, bytes);
            let spaced = format!("{} - {}", code[..13].to_lowercase(), &code[13..]);
            assert_eq!(JoinSecret::parse(&spaced).unwrap().0, bytes);
            for bad in [
                &code[..25],
                &format!("{code}A"),
                &format!("{}!", &code[..25]),
            ] {
                assert!(matches!(
                    JoinSecret::parse(bad),
                    Err(ClusterError::JoinCode)
                ));
            }
        }
        // The unused two bits must be zero, so each secret has one code.
        assert!(JoinSecret::parse(&format!("{}B", "A".repeat(25))).is_err());
    }

    #[test]
    fn a_mac_binds_label_field_boundaries_and_secret() {
        let secret = JoinSecret([7; 16]);
        let mac = secret.mac("join", &[b"ab", b"c"]);
        assert_eq!(mac, secret.mac("join", &[b"ab", b"c"]));
        assert_ne!(mac, secret.mac("join", &[b"a", b"bc"]));
        assert_ne!(mac, secret.mac("accept", &[b"ab", b"c"]));
        assert_ne!(mac, JoinSecret([8; 16]).mac("join", &[b"ab", b"c"]));
        assert!(mac != *b"short".as_slice());
    }

    #[test]
    fn pem_matches_the_encoder_of_rcgen() {
        let key = KeyPair::generate().unwrap();
        let params = CertificateParams::new(vec!["a".to_owned()]).unwrap();
        let certificate = params.self_signed(&key).unwrap();
        let expected = certificate.pem().replace("\r\n", "\n");
        // Line lengths may differ. The content may not.
        let flat = |text: &str| text.replace('\n', "");
        assert_eq!(flat(&certificate_pem(certificate.der())), flat(&expected));
        assert_eq!(
            flat(&pem("X", b"a")),
            "-----BEGIN X-----YQ==-----END X-----"
        );
        assert_eq!(
            flat(&pem("X", b"ab")),
            "-----BEGIN X-----YWI=-----END X-----"
        );
    }

    #[test]
    fn the_authority_survives_a_restart_and_ignores_what_a_request_asks_for() {
        let dir = tempfile::tempdir().unwrap();
        let first = Authority::open(dir.path()).unwrap();
        let second = Authority::open(dir.path()).unwrap();
        assert_eq!(first.certificate_der, second.certificate_der);

        let key = KeyPair::generate().unwrap();
        let mut greedy = CertificateParams::new(vec![COORDINATOR_NAME.to_owned()]).unwrap();
        greedy.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        let request = greedy.serialize_request(&key).unwrap();
        let der = second.sign(NodeId([1; 16]), request.der()).unwrap();
        let holds = |needle: &str| {
            der.windows(needle.len())
                .any(|window| window == needle.as_bytes())
        };
        assert!(!holds(COORDINATOR_NAME));
        assert!(holds("worker.localrsi.internal"));
        assert!(
            Issuer::from_ca_cert_der(&der.as_slice().into(), &key)
                .is_ok_and(|issuer| !issuer.key_usages().contains(&KeyUsagePurpose::KeyCertSign))
        );
        assert!(second.sign(NodeId([1; 16]), b"garbage").is_err());

        std::fs::remove_file(dir.path().join("ca.key")).unwrap();
        assert!(Authority::open(dir.path()).is_err(), "no silent new CA");
    }

    #[test]
    fn cp_145_epochs_only_grow() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(next_epoch(dir.path()).unwrap(), 1);
        assert_eq!(next_epoch(dir.path()).unwrap(), 2);
        std::fs::write(dir.path().join("epoch"), "x").unwrap();
        assert!(next_epoch(dir.path()).is_err());
    }

    #[test]
    fn node_names_are_plain() {
        for good in ["mac-1", "studio.local", "A_b"] {
            assert!(valid_name(good), "{good}");
        }
        for bad in ["", "-x", ".x", "a b", "a/b", "é", &"a".repeat(64)] {
            assert!(!valid_name(bad), "{bad}");
        }
    }
}
