//! Postgres connection strings (NET-01, NET-06 to NET-09).

use std::{fmt, hint::black_box};

use localrsi_types::error::DataError;

use crate::{net::PrivateNetworks, reason::connect};

const DEFAULT_PORT: u16 = 5432;
const DEFAULT_CONNECT_TIMEOUT_S: u64 = 10;
const MAX_HOSTS: usize = 8;
/// Parameters of libpq that are refused. Only these are repeated in an error.
const LIBPQ_ONLY: [&str; 32] = [
    "channel_binding",
    "client_encoding",
    "fallback_application_name",
    "gssdelegation",
    "gssencmode",
    "gsslib",
    "hostaddr",
    "keepalives",
    "keepalives_count",
    "keepalives_idle",
    "keepalives_interval",
    "krbsrvname",
    "load_balance_hosts",
    "options",
    "passfile",
    "replication",
    "require_auth",
    "requirepeer",
    "requiressl",
    "service",
    "servicefile",
    "ssl_max_protocol_version",
    "ssl_min_protocol_version",
    "sslcert",
    "sslcertmode",
    "sslcompression",
    "sslcrl",
    "sslkey",
    "sslnegotiation",
    "sslpassword",
    "sslrootcert",
    "target_session_attrs",
];

/// Text that is overwritten when dropped. No `Debug`, `Display`, `Clone` or `Serialize`.
pub(crate) struct Secret(Vec<u8>);

impl Secret {
    fn new(text: String) -> Self {
        Self(text.into_bytes())
    }

    pub(crate) fn expose(&self) -> &str {
        std::str::from_utf8(&self.0).unwrap_or_default()
    }
}

impl Drop for Secret {
    fn drop(&mut self) {
        self.0.fill(0);
        // Keeps the compiler from removing a write to memory that is freed next.
        black_box(&self.0);
    }
}

/// What the operator asked for. It is raised to full verification outside loopback (NET-06).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum SslMode {
    Disable,
    #[default]
    Prefer,
    Verify,
}

/// A Postgres connection string. `Debug` prints only the host. No `Display`, no `Serialize`.
pub struct Dsn {
    pub(crate) hosts: Vec<(String, u16)>,
    pub(crate) user: String,
    pub(crate) password: Option<Secret>,
    pub(crate) database: String,
    pub(crate) ssl_mode: SslMode,
    pub(crate) application_name: String,
    pub(crate) connect_timeout_s: u64,
    pub(crate) private_networks: PrivateNetworks,
    pub(crate) accept_writable_role: bool,
    pub(crate) ca_certificate: Option<Vec<u8>>,
}

/// Values of the accepted parameters, before they are combined.
#[derive(Default)]
struct Parts {
    hosts: Option<String>,
    ports: Option<String>,
    user: Option<String>,
    password: Option<Secret>,
    database: Option<String>,
    ssl_mode: Option<SslMode>,
    application_name: Option<String>,
    connect_timeout_s: Option<u64>,
}

fn once<T>(slot: &mut Option<T>, key: &str, value: T) -> Result<(), DataError> {
    if slot.replace(value).is_some() {
        return Err(connect(format!(
            "connection parameter {key} is given twice"
        )));
    }
    Ok(())
}

impl Parts {
    /// NET-07. Anything else is refused by name: `options` could turn off the read-only setting.
    fn set(&mut self, key: &str, value: String) -> Result<(), DataError> {
        match key {
            "host" => once(&mut self.hosts, key, value),
            "port" => once(&mut self.ports, key, value),
            "user" => once(&mut self.user, key, value),
            "password" => once(&mut self.password, key, Secret::new(value)),
            "dbname" => once(&mut self.database, key, value),
            "application_name" => once(&mut self.application_name, key, value),
            "sslmode" => {
                let mode = match value.as_str() {
                    "disable" | "allow" => SslMode::Disable,
                    "prefer" => SslMode::Prefer,
                    "require" | "verify-ca" | "verify-full" => SslMode::Verify,
                    _ => return Err(connect("sslmode has an unknown value")),
                };
                once(&mut self.ssl_mode, key, mode)
            }
            "connect_timeout" => {
                let seconds = value.parse::<u64>().ok().filter(|s| (1..=600).contains(s));
                let seconds =
                    seconds.ok_or_else(|| connect("connect_timeout must be 1 to 600 seconds"))?;
                once(&mut self.connect_timeout_s, key, seconds)
            }
            _ => {
                // A name that libpq does not know may be a piece of a badly quoted password.
                let shown = if LIBPQ_ONLY.contains(&key) {
                    key
                } else {
                    "of an unknown name"
                };
                Err(connect(format!(
                    "connection parameter {shown} is not accepted"
                )))
            }
        }
    }

    fn finish(self) -> Result<Dsn, DataError> {
        let hosts = self.hosts.unwrap_or_default();
        if hosts.is_empty() {
            return Err(connect("the connection string names no host"));
        }
        let hosts = hosts.split(',').map(str::to_owned).collect::<Vec<_>>();
        if hosts.iter().any(String::is_empty) || hosts.len() > MAX_HOSTS {
            return Err(connect("the host list is empty in places or too long"));
        }
        let port = |text: &str| match text {
            "" => Ok(DEFAULT_PORT),
            _ => text
                .parse::<u16>()
                .ok()
                .filter(|port| *port != 0 && text.bytes().all(|byte| byte.is_ascii_digit()))
                .ok_or_else(|| connect("the port is not a number from 1 to 65535")),
        };
        let ports = self.ports.unwrap_or_default();
        let mut ports = ports.split(',').map(port).collect::<Result<Vec<_>, _>>()?;
        if ports.len() == 1 {
            ports.resize(hosts.len(), ports[0]);
        }
        if ports.len() != hosts.len() {
            return Err(connect("the host list and the port list differ in length"));
        }
        let user = self.user.unwrap_or_default();
        if user.is_empty() {
            return Err(connect("the connection string names no user"));
        }
        let database = self
            .database
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| user.clone());
        let texts = [&user, &database];
        if texts.iter().any(|text| text.contains('\0')) {
            return Err(connect("the connection string contains a NUL byte"));
        }
        Ok(Dsn {
            hosts: hosts.into_iter().zip(ports).collect(),
            user,
            password: self.password,
            database,
            ssl_mode: self.ssl_mode.unwrap_or_default(),
            application_name: self
                .application_name
                .unwrap_or_else(|| "localrsi".to_owned()),
            connect_timeout_s: self.connect_timeout_s.unwrap_or(DEFAULT_CONNECT_TIMEOUT_S),
            private_networks: PrivateNetworks::default(),
            accept_writable_role: false,
            ca_certificate: None,
        })
    }
}

impl Dsn {
    /// Accepts only the NET-07 parameters, and reads neither `PGPASSFILE` nor `PG*` variables.
    ///
    /// Both forms of libpq work: `postgres://user@host/db` and `host=... user=... dbname=...`.
    /// The text is overwritten before this returns.
    pub fn parse(text: String) -> Result<Self, DataError> {
        let text = Secret::new(text);
        let source = text.expose().trim();
        let url = ["postgres://", "postgresql://"]
            .iter()
            .find_map(|scheme| source.strip_prefix(scheme));
        match url {
            Some(rest) => parse_url(rest)?.finish(),
            None if source.contains("://") => {
                Err(connect("the connection string is not a postgres:// URL"))
            }
            None => parse_keywords(source)?.finish(),
        }
    }

    /// Permits private and loopback networks. For a connection string from the operator, not
    /// for one that a program file selected (spec `04`, section 8).
    #[must_use]
    pub fn allow_private_networks(mut self) -> Self {
        self.private_networks = PrivateNetworks::Allow;
        self
    }

    /// `--accept-writable-role`: a role with write privileges is not refused (FR-026). The
    /// session stays read-only.
    #[must_use]
    pub fn accept_writable_role(mut self) -> Self {
        self.accept_writable_role = true;
        self
    }

    /// `--ca-cert`: trusts one more certificate authority, given as PEM text (NET-06).
    #[must_use]
    pub fn with_ca_certificate(mut self, pem: Vec<u8>) -> Self {
        self.ca_certificate = Some(pem);
        self
    }
}

impl fmt::Debug for Dsn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let hosts = self.hosts.iter().map(|(host, _)| host.as_str());
        f.debug_struct("Dsn")
            .field("host", &hosts.collect::<Vec<_>>().join(","))
            .finish_non_exhaustive()
    }
}

fn percent_decode(text: &str) -> Result<String, DataError> {
    let malformed = || connect("the connection string has a malformed percent escape");
    let mut out = Vec::with_capacity(text.len());
    let mut bytes = text.bytes();
    while let Some(byte) = bytes.next() {
        if byte != b'%' {
            out.push(byte);
            continue;
        }
        let mut digit = || {
            let digit = char::from(bytes.next()?).to_digit(16)?;
            u8::try_from(digit).ok()
        };
        let (Some(high), Some(low)) = (digit(), digit()) else {
            return Err(malformed());
        };
        out.push(high << 4 | low);
    }
    String::from_utf8(out).map_err(|_| malformed())
}

fn parse_url(rest: &str) -> Result<Parts, DataError> {
    let mut parts = Parts::default();
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let (authority, tail) = rest.split_at(end);
    if tail.contains('#') || (!authority.contains('@') && tail.contains('@')) {
        // The likely cause is a password with a special character. Reading on would take a part
        // of it for a host or a database name, and errors name those.
        return Err(connect(
            "special characters in the user or password must be percent-encoded",
        ));
    }
    let hosts = match authority.rsplit_once('@') {
        Some((user, hosts)) => {
            let (user, password) = match user.split_once(':') {
                Some((user, password)) => (user, Some(password)),
                None => (user, None),
            };
            parts.set("user", percent_decode(user)?)?;
            if let Some(password) = password {
                parts.set("password", percent_decode(password)?)?;
            }
            hosts
        }
        None => authority,
    };
    if !hosts.is_empty() {
        let (mut names, mut ports) = (Vec::new(), Vec::new());
        for host in hosts.split(',') {
            // An IPv6 address has colons of its own and stands in brackets.
            let after = host.rfind(']').map_or(0, |bracket| bracket + 1);
            let (name, port) = match host[after..].rfind(':') {
                Some(colon) => (&host[..after + colon], &host[after + colon + 1..]),
                None => (host, ""),
            };
            names.push(percent_decode(name)?);
            ports.push(port);
        }
        parts.set("host", names.join(","))?;
        if ports.iter().any(|port| !port.is_empty()) {
            parts.set("port", ports.join(","))?;
        }
    }
    let (path, query) = tail.split_once('?').unwrap_or((tail, ""));
    let database = path.strip_prefix('/').unwrap_or(path);
    if !database.is_empty() {
        parts.set("dbname", percent_decode(database)?)?;
    }
    for pair in query.split('&').filter(|pair| !pair.is_empty()) {
        let (key, value) = pair
            .split_once('=')
            .ok_or_else(|| connect("a connection parameter has no value"))?;
        parts.set(&percent_decode(key)?, percent_decode(value)?)?;
    }
    Ok(parts)
}

/// `key = value`, where a value may stand in single quotes and `\` escapes the next character.
fn parse_keywords(text: &str) -> Result<Parts, DataError> {
    let mut parts = Parts::default();
    let mut rest = text.trim_start();
    while !rest.is_empty() {
        let (key, after) = rest
            .split_once('=')
            .ok_or_else(|| connect("the connection string is not `key=value` pairs or a URL"))?;
        let mut value = String::new();
        let mut chars = after.trim_start().chars();
        let quoted = chars.as_str().starts_with('\'');
        if quoted {
            chars.next();
        }
        let mut closed = !quoted;
        loop {
            match chars.next() {
                None => break,
                Some('\'') if quoted => {
                    closed = true;
                    break;
                }
                Some(space) if !quoted && space.is_whitespace() => break,
                Some('\\') => value.extend(chars.next()),
                Some(other) => value.push(other),
            }
        }
        if !closed {
            return Err(connect("a quoted connection parameter does not end"));
        }
        parts.set(key.trim(), value)?;
        rest = chars.as_str().trim_start();
    }
    Ok(parts)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Result<Dsn, DataError> {
        Dsn::parse(text.to_owned())
    }

    /// Built at run time, so that no secret-shaped text is in the repository.
    fn secret() -> String {
        ["hunter", "2", "SECRET"].concat()
    }

    #[test]
    fn net_07_reads_urls_and_keywords() {
        let secret = secret();
        let url = parse(&format!(
            "postgres://ana%40x:{secret}%2F%40@db.example.com:6432/sales?sslmode=require&connect_timeout=3"
        ))
        .unwrap();
        assert_eq!(url.hosts, [("db.example.com".to_owned(), 6432)]);
        assert_eq!(
            (url.user.as_str(), url.database.as_str()),
            ("ana@x", "sales")
        );
        assert_eq!(
            url.password.as_ref().unwrap().expose(),
            format!("{secret}/@")
        );
        assert_eq!((url.ssl_mode, url.connect_timeout_s), (SslMode::Verify, 3));

        let words = parse(&format!(
            r"host = h1,h2 port=1,2 user=ana password='{secret} \'\\' dbname=''"
        ))
        .unwrap();
        assert_eq!(words.hosts, [("h1".to_owned(), 1), ("h2".to_owned(), 2)]);
        assert_eq!(
            words.password.as_ref().unwrap().expose(),
            format!(r"{secret} '\")
        );
        assert_eq!(words.database, "ana", "defaults to the user, as in libpq");

        let six = parse("postgresql://a@[::1]:7,[fe80::1]/d").unwrap();
        assert_eq!(
            six.hosts,
            [("[::1]".to_owned(), 7), ("[fe80::1]".to_owned(), 5432)]
        );
        let socket = parse("postgres:///d?host=/tmp/pg&user=a").unwrap();
        assert_eq!(socket.hosts, [("/tmp/pg".to_owned(), 5432)]);
    }

    #[test]
    fn net_07_refuses_other_parameters_by_name() {
        for name in ["options", "passfile", "hostaddr", "sslrootcert", "service"] {
            let error = parse(&format!("postgres://a@h/d?{name}=x")).unwrap_err();
            assert!(error.to_string().contains(name), "{error}");
            assert!(parse(&format!("host=h user=a {name}=x")).is_err());
        }
        for text in [
            "",
            "postgres://",
            "postgres://h/d",
            "postgres://a@/d",
            "postgres://a@h:0/d",
            "postgres://a@h:99999/d",
            "postgres://a@h:+1/d",
            "postgres://a@h/d?sslmode=no-verify",
            "postgres://a@h/d?user=b",
            "postgres://a@h/%zz",
            "postgres://a@h,,i/d",
            "host=h,i port=1,2,3 user=a",
            "mysql://a@h/d",
            "host=h user='a",
            "host",
        ] {
            assert!(parse(text).is_err(), "{text}");
        }
    }

    #[test]
    fn net_09_no_error_or_debug_output_holds_the_password() {
        let secret = secret();
        for text in [
            format!("postgres://a:{secret}@h/d?options=x"),
            format!("postgres://a:{secret}/x@h/d"),
            format!("postgres://a:{secret}?x@h/d"),
            format!("postgres://a:{secret}#x@h/d"),
            format!("postgres://a:{secret}%zz@h/d"),
            format!("mysql://a:{secret}@h/d"),
            format!("host=h user=a password='{secret}"),
            format!("host=h user=a password={secret} password={secret}"),
            format!("host=h user=a password= {secret} x=1"),
            format!("host=h user=a pass word={secret}"),
            secret.to_string(),
            format!("{secret}=1"),
        ] {
            let error = parse(&text).unwrap_err();
            let shown = format!("{error} {error:?}");
            assert!(!shown.contains(&secret), "{shown}");
        }
        let dsn = parse(&format!("postgres://ana:{secret}@h/d")).unwrap();
        assert_eq!(format!("{dsn:?}"), r#"Dsn { host: "h", .. }"#);
    }
}
