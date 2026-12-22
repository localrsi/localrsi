//! Who may call the cluster listener: a certificate of the cluster CA **and** the bearer token of
//! the same node. Both are needed on every address, loopback included (`07`, N-11).

use std::{
    collections::HashMap,
    sync::{Arc, PoisonError, RwLock},
};

use localrsi_types::id::{ContentHash, NodeId};
use tonic::{Request, Status, metadata::MetadataMap, service::Interceptor};

use crate::identity;

#[derive(Clone, Copy)]
struct Member {
    node: NodeId,
    bearer: blake3::Hash,
}

/// Paired nodes that are not revoked, by certificate fingerprint.
#[derive(Default)]
pub(crate) struct Members(RwLock<HashMap<ContentHash, Member>>);

impl Members {
    /// Replaces an earlier certificate of the same node.
    pub fn admit(&self, node: NodeId, fingerprint: ContentHash, bearer: blake3::Hash) {
        let mut members = self.0.write().unwrap_or_else(PoisonError::into_inner);
        members.retain(|_, member| member.node != node);
        members.insert(fingerprint, Member { node, bearer });
    }

    pub fn expel(&self, node: NodeId) {
        let mut members = self.0.write().unwrap_or_else(PoisonError::into_inner);
        members.retain(|_, member| member.node != node);
    }

    fn identify(&self, fingerprint: ContentHash, token: &str) -> Option<NodeId> {
        // The token is hashed first and `blake3::Hash` compares in constant time, so neither its
        // length nor the place of the first wrong byte shows in the response time.
        let presented = identity::bearer_hash(token.as_bytes());
        let members = self.0.read().unwrap_or_else(PoisonError::into_inner);
        let member = members.get(&fingerprint)?;
        (member.bearer == presented).then_some(member.node)
    }
}

/// The authenticated caller, as an extension of every request that reaches a handler.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Caller(pub NodeId);

/// Runs before every method of the `Cluster` service.
#[derive(Clone)]
pub(crate) struct Gate(pub Arc<Members>);

impl Interceptor for Gate {
    fn call(&mut self, mut request: Request<()>) -> Result<Request<()>, Status> {
        // One answer for every cause, so a caller cannot find out which half was right.
        let refuse = || Status::unauthenticated("a paired certificate and its token are required");
        let certificates = request.peer_certs().ok_or_else(refuse)?;
        let certificate = certificates.first().ok_or_else(refuse)?;
        let token = bearer(request.metadata()).ok_or_else(refuse)?;
        let node = self
            .0
            .identify(identity::fingerprint(certificate), token)
            .ok_or_else(refuse)?;
        request.extensions_mut().insert(Caller(node));
        Ok(request)
    }
}

/// Exactly one `authorization: Bearer <token>`.
fn bearer(metadata: &MetadataMap) -> Option<&str> {
    let mut values = metadata.get_all("authorization").iter();
    let value = values.next()?;
    if values.next().is_some() {
        return None;
    }
    let (scheme, token) = value.to_str().ok()?.split_once(' ')?;
    scheme.eq_ignore_ascii_case("bearer").then_some(token)
}

pub(crate) fn caller<T>(request: &Request<T>) -> Result<NodeId, Status> {
    request
        .extensions()
        .get::<Caller>()
        .map(|caller| caller.0)
        .ok_or_else(|| Status::unauthenticated("no caller"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_member_needs_its_own_certificate_and_its_own_token() {
        let members = Members::default();
        let (a, b) = (NodeId([1; 16]), NodeId([2; 16]));
        let (cert_a, cert_b) = (ContentHash([1; 32]), ContentHash([2; 32]));
        members.admit(a, cert_a, identity::bearer_hash(b"token-a"));
        members.admit(b, cert_b, identity::bearer_hash(b"token-b"));
        assert_eq!(members.identify(cert_a, "token-a"), Some(a));
        for (certificate, token) in [
            (cert_a, "token-b"),
            (cert_b, "token-a"),
            (cert_a, ""),
            (cert_a, "token-a "),
            (ContentHash([3; 32]), "token-a"),
        ] {
            assert_eq!(members.identify(certificate, token), None, "{token}");
        }
        // Pairing again replaces the old certificate.
        members.admit(a, ContentHash([4; 32]), identity::bearer_hash(b"new"));
        assert_eq!(members.identify(cert_a, "token-a"), None);
        members.expel(b);
        assert_eq!(members.identify(cert_b, "token-b"), None);
    }

    #[test]
    fn only_one_well_formed_header_counts() {
        let read = |values: &[&'static str]| {
            let mut metadata = MetadataMap::new();
            for value in values {
                metadata.append("authorization", value.parse().unwrap());
            }
            bearer(&metadata).map(str::to_owned)
        };
        assert_eq!(read(&["Bearer x"]).as_deref(), Some("x"));
        assert_eq!(read(&["bearer x"]).as_deref(), Some("x"));
        for bad in [&[][..], &["x"], &["Basic x"], &["Bearer x", "Bearer x"]] {
            assert_eq!(read(bad), None);
        }
    }

    #[test]
    fn a_connection_without_tls_is_refused_even_with_a_token() {
        let mut request = Request::new(());
        request
            .metadata_mut()
            .insert("authorization", "Bearer x".parse().unwrap());
        let error = Gate(Arc::default()).call(request).unwrap_err();
        assert_eq!(error.code(), tonic::Code::Unauthenticated);
    }
}
