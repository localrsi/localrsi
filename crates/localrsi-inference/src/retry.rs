//! Backoff with full jitter, and `Retry-After`.

use std::time::Duration;

use localrsi_types::id::{ContentHash, StepId};

use crate::{config::RetryPolicy, transport::Headers};

/// Wait before try `tried + 1`, or `None` to give up: the tries are used up, or the server asks
/// for more patience than this layer has.
///
/// The jitter comes on top of what the server asked for. The larger of the two would be the
/// server's wait almost always, and everyone it refused would come back at the same moment (`10b`).
pub(crate) fn delay(
    policy: &RetryPolicy,
    seed: u64,
    step: StepId,
    tried: u32,
    retry_after: Option<Duration>,
) -> Option<Duration> {
    let asked = retry_after.unwrap_or_default();
    if tried >= policy.attempts || asked > policy.max_wait {
        return None;
    }
    let ceiling = policy
        .base
        .saturating_mul(1 << tried.saturating_sub(1).min(16))
        .min(policy.cap);
    Some(asked.saturating_add(ceiling.mul_f64(fraction(seed, step, tried))))
}

/// Uniform in `[0, 1)`, from the seed and the step alone.
fn fraction(seed: u64, step: StepId, tried: u32) -> f64 {
    let hash = ContentHash::of_parts(
        "localrsi.backoff.v1",
        &[&seed.to_le_bytes(), &step.0, &tried.to_le_bytes()],
    );
    let high = u32::from_le_bytes([hash.0[0], hash.0[1], hash.0[2], hash.0[3]]);
    f64::from(high) / (f64::from(u32::MAX) + 1.0)
}

/// Seconds or a date (RFC 9110, section 10.2.3). A date is compared with the server's own `Date`,
/// so a wrong clock on either side does no harm.
pub(crate) fn retry_after(headers: &Headers) -> Option<Duration> {
    if let Some(ms) = headers.get("retry-after-ms").and_then(seconds) {
        return Some(ms / 1000);
    }
    let value = headers.get("retry-after")?;
    seconds(value).or_else(|| {
        let wait = http_date(value)?.saturating_sub(http_date(headers.get("date")?)?);
        Some(Duration::from_secs(wait))
    })
}

fn seconds(text: &str) -> Option<Duration> {
    let value: f64 = text.trim().parse().ok()?;
    Duration::try_from_secs_f64(value).ok()
}

/// `Sun, 06 Nov 1994 08:49:37 GMT` as seconds since 1970.
fn http_date(text: &str) -> Option<u64> {
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let mut words = text.split_once(", ")?.1.split(' ');
    let day: u64 = words.next()?.parse().ok()?;
    let name = words.next()?;
    let month = MONTHS.iter().position(|month| *month == name)? as u64;
    let year: u64 = words.next()?.parse().ok()?;
    let mut clock = words
        .next()?
        .split(':')
        .map(|part| part.parse::<u64>().ok());
    let (hour, minute, second) = (clock.next()??, clock.next()??, clock.next()??);
    if !(1970..=9999).contains(&year) || !(1..=31).contains(&day) || hour > 23 || minute > 59 {
        return None;
    }
    // Days of the civil calendar, with years that start in March.
    let (y, m) = if month < 2 {
        (year - 1, month + 10)
    } else {
        (year, month - 2)
    };
    let days = 365 * y + y / 4 - y / 100 + y / 400 + (153 * m + 2) / 5 + day - 1 - 719_468;
    Some(days * 86_400 + hour * 3600 + minute * 60 + second)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn headers(pairs: &[(&str, &str)]) -> Headers {
        let mut headers = Headers::default();
        for (name, value) in pairs {
            headers.add(name, value);
        }
        headers
    }

    #[test]
    fn retry_after_has_three_forms() {
        let ms = |pairs: &[(&str, &str)]| retry_after(&headers(pairs)).map(|d| d.as_millis());
        assert_eq!(ms(&[("Retry-After", "2")]), Some(2000));
        assert_eq!(ms(&[("Retry-After", "0.25")]), Some(250));
        assert_eq!(
            ms(&[("retry-after-ms", "40"), ("Retry-After", "9")]),
            Some(40)
        );
        let date = ("Date", "Tue, 29 Feb 2028 23:59:50 GMT");
        assert_eq!(
            ms(&[("Retry-After", "Wed, 01 Mar 2028 00:00:05 GMT"), date]),
            Some(15_000)
        );
        assert_eq!(
            ms(&[("Retry-After", "Tue, 29 Feb 2028 00:00:00 GMT"), date]),
            Some(0)
        );
        for bad in [
            "-1",
            "NaN",
            "inf",
            "soon",
            "Wed, 99 Foo 2028 00:00:05 GMT",
            "1e300",
        ] {
            assert_eq!(ms(&[("Retry-After", bad), date]), None, "{bad}");
        }
        assert_eq!(
            http_date("Sun, 06 Nov 1994 08:49:37 GMT"),
            Some(784_111_777)
        );
        assert_eq!(http_date("Thu, 01 Jan 1970 00:00:00 GMT"), Some(0));
    }

    #[test]
    fn jitter_is_full_bounded_and_seeded() {
        let policy = RetryPolicy {
            attempts: 9,
            ..RetryPolicy::default()
        };
        let mut below_half = 0;
        for n in 0..200u32 {
            let step = StepId::derive(&[&n.to_le_bytes()]);
            let wait = delay(&policy, 7, step, 1, None).unwrap();
            assert_eq!(Some(wait), delay(&policy, 7, step, 1, None));
            assert!(wait < policy.base);
            below_half += u32::from(wait < policy.base / 2);
            assert!(delay(&policy, 7, step, 8, None).unwrap() <= policy.cap);
        }
        assert!((70..130).contains(&below_half), "{below_half}");
    }

    #[test]
    fn the_server_sets_the_minimum_and_can_end_the_retries() {
        let policy = RetryPolicy::default();
        let step = StepId::derive(&[b"s"]);
        let asked = Duration::from_secs(3);
        assert!(delay(&policy, 0, step, 1, Some(asked)).unwrap() >= asked);
        // `10b`: and the jitter is added to it, or everyone comes back at the same moment.
        let alone = delay(&policy, 0, step, 1, None).unwrap();
        assert!(alone > Duration::ZERO);
        assert_eq!(delay(&policy, 0, step, 1, Some(asked)), Some(asked + alone));
        let mut waits: Vec<_> = (0..64u32)
            .map(|n| StepId::derive(&[&n.to_le_bytes()]))
            .map(|step| delay(&policy, 0, step, 1, Some(asked)).unwrap())
            .collect();
        waits.sort_unstable();
        waits.dedup();
        assert!(waits.len() > 60, "{}", waits.len());
        assert_eq!(
            delay(&policy, 0, step, 1, Some(Duration::from_secs(60))),
            None
        );
        assert_eq!(delay(&policy, 0, step, policy.attempts, None), None);
    }
}
