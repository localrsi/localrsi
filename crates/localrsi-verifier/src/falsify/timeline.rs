//! When the blocks of a forecast happened (`05` section 6.4, P2-H4).
//!
//! A block label comes from the claim's own SQL, so its byte order means nothing: `10` sorts
//! before `2`. Here a label is a date, a timestamp, a month or a whole number, or the blocks have
//! no order. FB-1 checks the same labels against the event time of the rows ([`super::baseline::chronology`]),
//! on Discovery and on the Vault, because a label may still be made up.

use std::collections::BTreeSet;

use localrsi_types::error::VerifyError;

use crate::math::invalid;

const DAY: i64 = 86_400;

/// The scale that a label is on. Labels of one claim share it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scale {
    /// Unix seconds.
    Seconds,
    /// Months since year 0.
    Months,
    /// A number of unknown periods.
    Count,
}

/// Blocks in the order of time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Timeline {
    /// For each label, the number of steps after the first block. The step is the largest one
    /// that every distance between two blocks is a multiple of.
    pub(crate) periods: Vec<i64>,
    /// Numbers of steps after which a series may repeat: the ones of the calendar, and every
    /// short one, because a season does not have to be on it.
    pub(crate) seasons: Vec<i64>,
}

fn digits(text: &str) -> Option<i64> {
    let valid = !text.is_empty() && text.len() <= 15 && text.bytes().all(|b| b.is_ascii_digit());
    valid.then(|| text.parse().ok())?
}

fn field(text: &str, range: std::ops::Range<usize>, low: i64, high: i64) -> Option<i64> {
    digits(text.get(range)?).filter(|value| (low..=high).contains(value))
}

/// Days since 1970 of a date that exists.
fn days(year: i64, month: i64, day: i64) -> Option<i64> {
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let length = match month {
        2 => 28 + i64::from(leap),
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    };
    if day > length {
        return None;
    }
    // Years start in March, so that the leap day is last.
    let y = if month <= 2 { year - 1 } else { year };
    let of_year = (153 * ((month + 9) % 12) + 2) / 5 + day - 1;
    Some(365 * y + y.div_euclid(4) - y.div_euclid(100) + y.div_euclid(400) + of_year - 719_468)
}

/// Seconds east of UTC: `Z`, `+00`, `+05:30` or nothing.
fn offset(text: &str) -> Option<i64> {
    if text.is_empty() || text == "Z" {
        return Some(0);
    }
    let sign = match text.as_bytes()[0] {
        b'+' => 1,
        b'-' => -1,
        _ => return None,
    };
    let hours = field(text, 1..3, 0, 15)?;
    let minutes = match text.len() {
        3 => 0,
        5 => field(text, 3..5, 0, 59)?,
        6 if text.as_bytes()[3] == b':' => field(text, 4..6, 0, 59)?,
        _ => return None,
    };
    Some(sign * (hours * 3600 + minutes * 60))
}

/// `2024-01`, `2024-01-31`, `2024-01-31 10:00:00+00`, `2024-01-31T10:00`, `17`.
fn read(label: &str) -> Option<(Scale, i64)> {
    let label = label.trim();
    if !label.is_ascii() {
        return None;
    }
    let bytes = label.as_bytes();
    if bytes.len() < 7 || bytes[4] != b'-' {
        // A database may print a whole double with its `.0`.
        let whole = label.strip_suffix(".0").unwrap_or(label);
        let value = whole
            .strip_prefix('-')
            .map_or_else(|| digits(whole), |rest| digits(rest).map(|value| -value))?;
        return Some((Scale::Count, value));
    }
    let (year, month) = (field(label, 0..4, 0, 9999)?, field(label, 5..7, 1, 12)?);
    if bytes.len() == 7 {
        return Some((Scale::Months, year * 12 + month - 1));
    }
    if bytes[7] != b'-' {
        return None;
    }
    let date = days(year, month, field(label, 8..10, 1, 31)?)? * DAY;
    if bytes.len() == 10 {
        return Some((Scale::Seconds, date));
    }
    if !matches!(bytes[10], b' ' | b'T') || bytes.get(13) != Some(&b':') {
        return None;
    }
    let mut seconds = field(label, 11..13, 0, 23)? * 3600 + field(label, 14..16, 0, 59)? * 60;
    let mut rest = &label[16..];
    if rest.starts_with(':') {
        seconds += field(rest, 1..3, 0, 60)?;
        rest = &rest[3..];
        if let Some(fraction) = rest.strip_prefix('.') {
            rest = fraction.trim_start_matches(|c: char| c.is_ascii_digit());
        }
    }
    Some((Scale::Seconds, date + seconds - offset(rest)?))
}

const fn common_divisor(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// The month of a date, if it is the first moment of one.
fn first_of_month(seconds: i64) -> Option<i64> {
    let day = seconds.div_euclid(DAY);
    // Close enough to find the month, which is then checked.
    let months = (day + 719_468) as f64 / 30.436_875;
    (-2..=2)
        .map(|near| months as i64 + 2 + near)
        .find(|month| days(month.div_euclid(12), month.rem_euclid(12) + 1, 1) == Some(day))
        .filter(|_| seconds.rem_euclid(DAY) == 0)
}

impl Timeline {
    pub(crate) fn read(labels: &[String]) -> Result<Self, VerifyError> {
        let unreadable = || {
            invalid(
                "a block label must be a date, a timestamp, a month like 2024-01 or a whole \
                 number, and all labels of the same kind",
            )
        };
        let found = labels
            .iter()
            .map(|label| read(label))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(unreadable)?;
        let Some((mut scale, _)) = found.first().copied() else {
            return Err(unreadable());
        };
        if found.iter().any(|(other, _)| *other != scale) {
            return Err(unreadable());
        }
        let mut at: Vec<i64> = found.into_iter().map(|(_, at)| at).collect();
        // Months are not equally long, so their first days are no steps of one length.
        if scale == Scale::Seconds
            && at.iter().any(|value| *value != at[0])
            && let Some(months) = at.iter().map(|s| first_of_month(*s)).collect::<Option<_>>()
        {
            (scale, at) = (Scale::Months, months);
        }
        let distinct: BTreeSet<i64> = at.iter().copied().collect();
        let first = distinct.first().copied().unwrap_or(0);
        let step = distinct
            .iter()
            .fold(0, |step, value| common_divisor(step, value - first))
            .max(1);
        let periods: Vec<i64> = at.iter().map(|value| (value - first) / step).collect();
        let last = periods.iter().copied().max().unwrap_or(0);
        let calendar: &[i64] = match scale {
            Scale::Seconds => &[DAY, 7 * DAY, 28 * DAY, 91 * DAY, 364 * DAY, 365 * DAY],
            Scale::Months => &[3, 12],
            Scale::Count => &[],
        };
        let calendar = calendar
            .iter()
            .filter(|length| *length % step == 0)
            .map(|length| length / step);
        let seasons: BTreeSet<i64> = (2..=7).chain(calendar).collect();
        Ok(Self {
            periods,
            seasons: (seasons.into_iter())
                .filter(|season| (2..=last).contains(season))
                .collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn timeline(labels: &[&str]) -> Result<Timeline, VerifyError> {
        let labels: Vec<String> = labels.iter().map(|label| (*label).to_owned()).collect();
        Timeline::read(&labels)
    }

    #[test]
    fn labels_are_ordered_by_what_they_say_and_not_by_their_bytes() {
        let numbers = timeline(&["1", "10", "2", "3.0"]).unwrap();
        assert_eq!(numbers.periods, [0, 9, 1, 2]);
        let weeks = timeline(&["2024-01-08", "2023-12-25", "2024-01-22 00:00:00+00"]).unwrap();
        assert_eq!(weeks.periods, [1, 0, 2]);
        let zones = timeline(&[
            "2024-03-01T01:00:00+01:00",
            "2024-03-01 01:00:00Z",
            "2024-03-01T02:00:00.250",
        ]);
        assert_eq!(zones.unwrap().periods, [0, 1, 2]);
        let months = timeline(&["2024-02-01", "2023-12-01", "2024-05-01"]).unwrap();
        assert_eq!(months.periods, [2, 0, 5]);
        assert_eq!(
            timeline(&["2023-12", "2024-02"]).unwrap().periods,
            [0, 1],
            "two months are one step"
        );
    }

    #[test]
    fn seasons_follow_the_calendar_of_the_step() {
        let days_from = |step: i64, n: i64| {
            let labels: Vec<String> = (0..n)
                .map(|i| {
                    // 2024-01-01 and on, written as days of one long January would not parse.
                    let day = 19_723 + i * step;
                    let month = (0..24_400)
                        .rev()
                        .find(|m| days(m / 12, m % 12 + 1, 1).is_some_and(|first| first <= day))
                        .unwrap();
                    let first = days(month / 12, month % 12 + 1, 1).unwrap();
                    format!(
                        "{:04}-{:02}-{:02}",
                        month / 12,
                        month % 12 + 1,
                        day - first + 1
                    )
                })
                .collect();
            Timeline::read(&labels).unwrap().seasons
        };
        assert_eq!(days_from(1, 60), [2, 3, 4, 5, 6, 7, 28]);
        assert_eq!(days_from(7, 80), [2, 3, 4, 5, 6, 7, 13, 52]);
    }

    #[test]
    fn a_label_that_names_no_time_has_no_order() {
        for labels in [
            &["w001", "w002"][..],
            &["2024-01-01", "7"],
            &["2024-02-30"],
            &["2024-13"],
            &["!"],
            &[""],
            &["2024-01-01 25:00"],
            &["2024-01-01 10:00 CET"],
            &[],
        ] {
            assert!(timeline(labels).is_err(), "{labels:?}");
        }
    }
}
