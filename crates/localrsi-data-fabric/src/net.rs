//! Resolve once, check, pin (spec `04`, section 8).
//!
//! A host name is resolved exactly once. Every address of the answer is checked, one is chosen,
//! and every later connection goes to that address. A second lookup could return something else,
//! which is how DNS rebinding works.

use std::{io, net::IpAddr, time::Duration};

use async_trait::async_trait;
use localrsi_redact::net::{AddressClass, classify, select};
use localrsi_types::error::DataError;

use crate::reason::connect;

const RESOLVE_TIMEOUT: Duration = Duration::from_secs(10);

/// Name resolution. Tests replace it with a fixed answer.
#[async_trait]
pub trait Resolve: Send + Sync {
    async fn resolve(&self, host: &str, port: u16) -> io::Result<Vec<IpAddr>>;
}

/// The resolver of the operating system.
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemResolver;

#[async_trait]
impl Resolve for SystemResolver {
    async fn resolve(&self, host: &str, port: u16) -> io::Result<Vec<IpAddr>> {
        let found = tokio::net::lookup_host((host, port)).await?;
        Ok(found.map(|address| address.ip()).collect())
    }
}

/// Whether a host may be on loopback or on a private network.
///
/// Link-local, cloud metadata, multicast and reserved addresses are refused under both.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrivateNetworks {
    /// `localhost`, `127.x.y.z` and `::1` work when written out. A name that resolves to a
    /// private or loopback address is refused.
    #[default]
    Refuse,
    /// For connection strings that the operator typed (spec `04`, table of section 8).
    Allow,
}

/// A checked address. `host` is kept for certificate verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pinned {
    pub host: String,
    pub address: IpAddr,
    pub port: u16,
}

impl Pinned {
    #[must_use]
    pub fn is_loopback(&self) -> bool {
        classify(self.address) == AddressClass::Loopback
    }
}

fn is_name(host: &str) -> bool {
    let plain = |byte: u8| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_');
    !host.is_empty() && host.len() <= 253 && host.bytes().all(plain)
}

/// The last label of a DNS name is never a number. `2130706433`, `0x7f.1` and `0177.0.0.1` are
/// IPv4 addresses to some resolvers and names to others, so they are refused (NET-05).
fn is_disguised_ipv4(host: &str) -> bool {
    let host = host.strip_suffix('.').unwrap_or(host);
    let last = host.rsplit('.').next().unwrap_or_default();
    let hex = last
        .strip_prefix("0x")
        .or_else(|| last.strip_prefix("0X"))
        .is_some_and(|digits| digits.bytes().all(|byte| byte.is_ascii_hexdigit()));
    hex || (!last.is_empty() && last.bytes().all(|byte| byte.is_ascii_digit()))
}

/// Resolves and checks `host`. Calls `resolver` at most once.
pub async fn pin(
    resolver: &dyn Resolve,
    host: &str,
    port: u16,
    private: PrivateNetworks,
) -> Result<Pinned, DataError> {
    let bare = host
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .unwrap_or(host);
    // The parser of `std` takes neither leading zeros nor hexadecimal nor short forms.
    let literal = bare.parse::<IpAddr>().ok();
    let candidates = match literal {
        Some(address) => vec![address],
        None if is_disguised_ipv4(bare) => {
            return Err(connect("the host is an IPv4 address in an unusual form"));
        }
        None if !is_name(bare) => return Err(connect("the host name is malformed")),
        None => {
            let lookup = resolver.resolve(bare, port);
            match tokio::time::timeout(RESOLVE_TIMEOUT, lookup).await {
                Ok(Ok(found)) => found,
                Ok(Err(_)) => return Err(connect(format!("cannot resolve host {bare}"))),
                Err(_) => return Err(connect(format!("resolving host {bare} took too long"))),
            }
        }
    };
    if candidates.is_empty() {
        return Err(connect(format!("host {bare} has no address")));
    }
    let Some(address) = select(&candidates) else {
        return Err(connect(format!(
            "host {bare} has a link-local, metadata or reserved address, which is never allowed"
        )));
    };

    // Written out, not mapped into IPv6: `::ffff:127.0.0.1` is not how anyone writes localhost.
    let says_loopback = bare.eq_ignore_ascii_case("localhost")
        || literal.is_some_and(|address| address.is_loopback());
    for candidate in &candidates {
        let class = classify(*candidate);
        if says_loopback && class != AddressClass::Loopback {
            return Err(connect("localhost does not resolve to a loopback address"));
        }
        let inside = matches!(class, AddressClass::Loopback | AddressClass::Private);
        if inside && !says_loopback && private == PrivateNetworks::Refuse {
            return Err(connect(format!(
                "host {bare} is on a private or loopback network, which was not allowed"
            )));
        }
    }
    Ok(Pinned {
        host: bare.to_owned(),
        address,
        port,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    /// Gives the `n`-th answer to the `n`-th call.
    struct Fake {
        answers: Vec<Vec<&'static str>>,
        calls: AtomicUsize,
    }

    impl Fake {
        fn new(answers: &[&[&'static str]]) -> Self {
            Self {
                answers: answers.iter().map(|answer| answer.to_vec()).collect(),
                calls: AtomicUsize::new(0),
            }
        }
    }

    #[async_trait]
    impl Resolve for Fake {
        async fn resolve(&self, _: &str, _: u16) -> io::Result<Vec<IpAddr>> {
            let call = self.calls.fetch_add(1, Ordering::SeqCst);
            let answer = self.answers.get(call).ok_or(io::ErrorKind::NotFound)?;
            Ok(answer.iter().map(|text| text.parse().unwrap()).collect())
        }
    }

    async fn literal(host: &str, private: PrivateNetworks) -> Result<Pinned, DataError> {
        let resolver = Fake::new(&[]);
        let result = pin(&resolver, host, 5432, private).await;
        assert_eq!(resolver.calls.into_inner(), 0, "{host} is not a name");
        result
    }

    #[tokio::test]
    async fn net_04_private_literals_need_permission() {
        for host in [
            "10.0.0.1",
            "172.16.0.1",
            "172.31.255.254",
            "192.168.1.1",
            "100.64.0.1",
            "fc00::1",
            "fd12:3456::1",
            "[fd12:3456::1]",
            "::ffff:10.0.0.1",
            "::ffff:127.0.0.1",
            "64:ff9b::a00:1",
        ] {
            assert!(
                literal(host, PrivateNetworks::Refuse).await.is_err(),
                "{host}"
            );
            assert!(
                literal(host, PrivateNetworks::Allow).await.is_ok(),
                "{host}"
            );
        }
    }

    #[tokio::test]
    async fn net_05_metadata_and_reserved_are_refused_under_every_policy() {
        for host in [
            "169.254.169.254",
            "169.254.0.1",
            "fe80::1",
            "fd00:ec2::254",
            "::ffff:169.254.169.254",
            "64:ff9b::a9fe:a9fe",
            "2002:a9fe:a9fe::1",
            "0.0.0.0",
            "::",
            "224.0.0.1",
            "255.255.255.255",
            "100.100.100.200",
        ] {
            for private in [PrivateNetworks::Refuse, PrivateNetworks::Allow] {
                assert!(literal(host, private).await.is_err(), "{host} {private:?}");
            }
        }
    }

    #[tokio::test]
    async fn net_05_disguised_addresses_never_reach_the_resolver() {
        for host in [
            "2130706433",
            "0x7f.1",
            "0x7f000001",
            "0177.0.0.1",
            "127.1",
            "010.0.0.1",
            "1.2.3.4.",
            "db/../x",
            "a b",
            "",
            "db%2ecom",
            "[::1",
        ] {
            assert!(
                literal(host, PrivateNetworks::Allow).await.is_err(),
                "{host}"
            );
        }
    }

    #[tokio::test]
    async fn loopback_works_when_written_out() {
        for host in ["127.0.0.1", "127.8.8.8", "::1", "[::1]"] {
            let pinned = literal(host, PrivateNetworks::Refuse).await.unwrap();
            assert!(pinned.is_loopback(), "{host}");
        }
        let resolver = Fake::new(&[&["::1", "127.0.0.1"]]);
        let pinned = pin(&resolver, "localhost", 1, PrivateNetworks::Refuse);
        assert!(pinned.await.unwrap().is_loopback());
        let hijacked = Fake::new(&[&["8.8.8.8"]]);
        let pinned = pin(&hijacked, "localhost", 1, PrivateNetworks::Allow);
        assert!(pinned.await.is_err());
    }

    /// Public first, metadata second: the second answer is never asked for.
    #[tokio::test]
    async fn net_02_a_rebinding_name_is_resolved_once() {
        let resolver = Fake::new(&[&["8.8.8.8"], &["169.254.169.254"]]);
        let pinned = pin(&resolver, "db.example.com", 5432, PrivateNetworks::Refuse)
            .await
            .unwrap();
        assert_eq!(pinned.address, "8.8.8.8".parse::<IpAddr>().unwrap());
        assert_eq!(pinned.host, "db.example.com");
        assert_eq!(resolver.calls.into_inner(), 1);
    }

    #[tokio::test]
    async fn net_04_a_mixed_answer_is_refused() {
        for answer in [
            ["8.8.8.8", "169.254.169.254"],
            ["8.8.8.8", "::ffff:169.254.169.254"],
            ["8.8.8.8", "10.0.0.1"],
            ["8.8.8.8", "127.0.0.1"],
        ] {
            let resolver = Fake::new(&[&answer]);
            let pinned = pin(&resolver, "db.example.com", 1, PrivateNetworks::Refuse).await;
            assert!(pinned.is_err(), "{answer:?}");
        }
    }

    #[tokio::test]
    async fn a_name_on_a_private_network_needs_permission() {
        for address in ["10.1.2.3", "127.0.0.1", "fd00::5"] {
            let resolver = Fake::new(&[&[address], &[address]]);
            let refused = pin(&resolver, "db.corp", 1, PrivateNetworks::Refuse).await;
            assert!(refused.is_err(), "{address}");
            let allowed = pin(&resolver, "db.corp", 1, PrivateNetworks::Allow).await;
            assert!(allowed.is_ok(), "{address}");
        }
        let empty = Fake::new(&[&[]]);
        assert!(
            pin(&empty, "db.corp", 1, PrivateNetworks::Allow)
                .await
                .is_err()
        );
    }
}
