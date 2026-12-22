//! Spec `04` §8 address rules. Pure classification: this module never resolves or connects.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddressClass {
    Public,
    Loopback,
    Private,
    /// Link-local or cloud metadata. Always refused.
    LinkLocal,
    /// Unspecified, multicast, broadcast or reserved. Always refused.
    Reserved,
}

/// Unwraps IPv4 embedded in IPv6 before classifying (NET-05).
#[must_use]
pub fn classify(address: IpAddr) -> AddressClass {
    match address {
        IpAddr::V4(v4) => classify_v4(v4),
        IpAddr::V6(v6) => embedded_v4(v6).map_or_else(|| classify_v6(v6), classify_v4),
    }
}

/// The address to pin, or `None` if **any** candidate is refused (NET-04).
#[must_use]
pub fn select(candidates: &[IpAddr]) -> Option<IpAddr> {
    let refused = |address: &IpAddr| {
        matches!(
            classify(*address),
            AddressClass::LinkLocal | AddressClass::Reserved
        )
    };
    if candidates.iter().any(refused) {
        return None;
    }
    candidates.first().copied()
}

/// `::ffff:0:0/96`, `64:ff9b::/96` and `2002::/16`.
fn embedded_v4(address: Ipv6Addr) -> Option<Ipv4Addr> {
    let v4 = |high: u16, low: u16| {
        let [a, b] = high.to_be_bytes();
        let [c, d] = low.to_be_bytes();
        Some(Ipv4Addr::new(a, b, c, d))
    };
    match address.segments() {
        [0, 0, 0, 0, 0, 0xffff, high, low] | [0x64, 0xff9b, 0, 0, 0, 0, high, low] => v4(high, low),
        [0x2002, high, low, ..] => v4(high, low),
        _ => None,
    }
}

fn classify_v4(address: Ipv4Addr) -> AddressClass {
    match address.octets() {
        // Metadata services outside 169.254/16: Alibaba Cloud, Azure.
        [100, 100, 100, 200] | [168, 63, 129, 16] | [169, 254, ..] => AddressClass::LinkLocal,
        [127, ..] => AddressClass::Loopback,
        [10, ..] | [172, 16..=31, ..] | [192, 168, ..] | [100, 64..=127, ..] => {
            AddressClass::Private
        }
        // "This network", IETF protocol assignments, documentation, 6to4 relays, benchmarking,
        // then multicast, future use and broadcast.
        [0, ..]
        | [192, 0, 0 | 2, _]
        | [198, 51, 100, _]
        | [203, 0, 113, _]
        | [192, 88, 99, _]
        | [198, 18 | 19, ..]
        | [224..=255, ..] => AddressClass::Reserved,
        _ => AddressClass::Public,
    }
}

fn classify_v6(address: Ipv6Addr) -> AddressClass {
    match address.segments() {
        [0, 0, 0, 0, 0, 0, 0, 1] => AddressClass::Loopback,
        // Metadata services of AWS and Google Cloud inside fc00::/7.
        [0xfd00, 0xec2, 0, 0, 0, 0, 0, 0x254] | [0xfd20, 0xce, 0, 0, 0, 0, 0, 0x254] => {
            AddressClass::LinkLocal
        }
        [0xfe80..=0xfebf, ..] => AddressClass::LinkLocal,
        [0xfc00..=0xfdff, ..] => AddressClass::Private,
        // Teredo hides an IPv4 address, and the other three are protocol or documentation ranges.
        [0x2001, 0..=0x1ff | 0xdb8, ..] | [0x3fff, 0..=0xfff, ..] => AddressClass::Reserved,
        // Global unicast. Everything outside 2000::/3 is unassigned, special or multicast.
        [0x2000..=0x3fff, ..] => AddressClass::Public,
        _ => AddressClass::Reserved,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn class(text: &str) -> AddressClass {
        classify(text.parse().unwrap())
    }

    #[test]
    fn net_05_embedded_ipv4_is_unwrapped_first() {
        for text in [
            "::ffff:169.254.169.254",
            "64:ff9b::a9fe:a9fe",
            "2002:a9fe:a9fe::1",
        ] {
            assert_eq!(class(text), AddressClass::LinkLocal, "{text}");
        }
        assert_eq!(class("::ffff:127.0.0.1"), AddressClass::Loopback);
        assert_eq!(class("::ffff:10.0.0.1"), AddressClass::Private);
        assert_eq!(class("64:ff9b::808:808"), AddressClass::Public);
        assert_eq!(class("::ffff:0.0.0.0"), AddressClass::Reserved);
    }

    #[test]
    fn nfr_015_every_range_of_section_8() {
        use AddressClass::{LinkLocal, Loopback, Private, Public, Reserved};
        for (text, expected) in [
            ("127.0.0.1", Loopback),
            ("127.255.255.255", Loopback),
            ("::1", Loopback),
            ("10.0.0.1", Private),
            ("172.16.0.1", Private),
            ("172.31.255.255", Private),
            ("172.32.0.1", Public),
            ("172.15.0.1", Public),
            ("192.168.1.1", Private),
            ("100.64.0.1", Private),
            ("100.127.255.255", Private),
            ("100.128.0.1", Public),
            ("fc00::1", Private),
            ("fdff::1", Private),
            ("169.254.169.254", LinkLocal),
            ("169.253.0.1", Public),
            ("fe80::1", LinkLocal),
            ("febf::1", LinkLocal),
            ("fec0::1", Reserved),
            ("fd00:ec2::254", LinkLocal),
            ("fd20:ce::254", LinkLocal),
            ("100.100.100.200", LinkLocal),
            ("0.0.0.0", Reserved),
            ("::", Reserved),
            ("224.0.0.1", Reserved),
            ("240.0.0.1", Reserved),
            ("255.255.255.255", Reserved),
            ("192.0.2.1", Reserved),
            ("198.18.0.1", Reserved),
            ("ff02::1", Reserved),
            ("2001:db8::1", Reserved),
            ("2001::1", Reserved),
            ("100::1", Reserved),
            ("8.8.8.8", Public),
            ("2606:4700:4700::1111", Public),
        ] {
            assert_eq!(class(text), expected, "{text}");
        }
    }

    #[test]
    fn net_04_one_refused_address_refuses_the_host() {
        let parse = |list: &[&str]| -> Vec<IpAddr> {
            list.iter().map(|text| text.parse().unwrap()).collect()
        };
        assert_eq!(select(&parse(&["8.8.8.8", "169.254.169.254"])), None);
        assert_eq!(select(&parse(&["10.0.0.1", "0.0.0.0"])), None);
        assert_eq!(select(&[]), None);
        let good = parse(&["8.8.8.8", "10.0.0.1"]);
        assert_eq!(select(&good), Some(good[0]));
    }
}
