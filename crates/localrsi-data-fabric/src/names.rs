//! What a column name suggests. Names are split into words, so `OrderID`, `order_id` and
//! `ORDER-ID` read the same. Hints only: every use is confirmed by data or shown to the operator.

use localrsi_types::data::{LogicalType, MeasureKind};

/// Lowercase words of `snake_case`, `camelCase` and `kebab-case` names.
pub(crate) fn words(name: &str) -> Vec<String> {
    let mut words = vec![String::new()];
    let letters = name.chars().collect::<Vec<_>>();
    for (at, letter) in letters.iter().enumerate() {
        if !letter.is_alphanumeric() {
            words.push(String::new());
            continue;
        }
        let before = at.checked_sub(1).and_then(|before| letters.get(before));
        let after = letters.get(at + 1);
        // `orderId` splits before `I`, and `IPAddress` before `A`.
        let starts = letter.is_uppercase()
            && before.is_some_and(|before| {
                before.is_lowercase()
                    || before.is_ascii_digit()
                    || (before.is_uppercase() && after.is_some_and(|after| after.is_lowercase()))
            });
        if starts {
            words.push(String::new());
        }
        if let Some(word) = words.last_mut() {
            word.extend(letter.to_lowercase());
        }
    }
    words.retain(|word| !word.is_empty());
    words
}

/// `customers -> customer`, `categories -> category`, `status -> status`.
pub(crate) fn singular(word: &str) -> String {
    if let Some(stem) = word.strip_suffix("ies").filter(|stem| stem.len() > 1) {
        return format!("{stem}y");
    }
    for ending in ["sses", "xes", "ches", "shes"] {
        if word.ends_with(ending) {
            return word[..word.len() - 2].to_owned();
        }
    }
    let kept = ["ss", "us", "is"]
        .iter()
        .any(|ending| word.ends_with(ending));
    match word.strip_suffix('s') {
        Some(stem) if !kept && !stem.is_empty() => stem.to_owned(),
        _ => word.to_owned(),
    }
}

/// Words with the last one in the singular.
pub(crate) fn stem(name: &str) -> Vec<String> {
    let mut words = words(name);
    if let Some(last) = words.last_mut() {
        *last = singular(last);
    }
    words
}

fn has(words: &[String], list: &[&str]) -> bool {
    words.iter().any(|word| list.contains(&word.as_str()))
}

fn ends(words: &[String], list: &[&str]) -> bool {
    words
        .last()
        .is_some_and(|word| list.contains(&word.as_str()))
}

/// `customer_id`, `sku`, `uuid`.
pub(crate) fn is_key(name: &str) -> bool {
    let words = words(name);
    ends(
        &words,
        &[
            "id", "key", "code", "uuid", "guid", "no", "number", "sku", "nr", "ref", "pk",
        ],
    )
}

/// How likely the column says when the row happened. `None` for a time that is not that.
pub(crate) fn event_time(name: &str) -> Option<u8> {
    let words = words(name);
    // Set later than the row, or about something else.
    let other = [
        "updated",
        "modified",
        "changed",
        "deleted",
        "last",
        "latest",
        "expires",
        "expiry",
        "expiration",
        "expired",
        "due",
        "birth",
        "birthday",
        "birthdate",
        "born",
        "dob",
        "death",
        "end",
        "ended",
        "until",
        "to",
        "estimated",
        "expected",
        "limit",
        "synced",
        "loaded",
        "ingested",
        "etl",
        "delivered",
        "closed",
        "cancelled",
        "canceled",
        "resolved",
        "completed",
        "finished",
        "churned",
        "next",
        "scheduled",
    ];
    if has(&words, &other) {
        return None;
    }
    let first = [
        "event",
        "created",
        "creation",
        "occurred",
        "purchase",
        "purchased",
        "placed",
        "start",
        "started",
        "recorded",
        "logged",
        "observed",
        "signup",
        "registered",
        "transaction",
        "measured",
        "opened",
        "admission",
        "admitted",
        "played",
    ];
    if has(&words, &first) {
        return Some(3);
    }
    let plain = ["ts", "date", "time", "timestamp", "datetime", "day", "at"];
    if words.len() == 1 && ends(&words, &plain) {
        return Some(2);
    }
    Some(1)
}

/// A value that is computed or changed after the row was created (VLT-05).
pub(crate) fn is_mutable(name: &str) -> bool {
    let words = words(name);
    has(
        &words,
        &[
            "lifetime",
            "ltv",
            "last",
            "latest",
            "current",
            "updated",
            "modified",
            "cumulative",
            "churned",
            "balance",
        ],
    )
}

/// The same for a table that other events point at, where an aggregate or a status describes the
/// future of the row.
pub(crate) fn is_mutable_on_parent(name: &str) -> bool {
    let words = words(name);
    let counted = has(
        &words,
        &["n", "num", "total", "avg", "average", "count", "sum"],
    );
    let state = [
        "status", "state", "tier", "segment", "score", "level", "rank", "active", "flag",
    ];
    // `state` alone is more often a part of an address.
    let state = has(&words, &state) && name.to_lowercase() != "state";
    is_mutable(name) || counted || state
}

/// Someone or something with a history of its own.
pub(crate) fn is_subject(name: &str) -> bool {
    let words = stem(name);
    words.iter().any(|word| {
        [
            "customer",
            "user",
            "patient",
            "account",
            "member",
            "client",
            "person",
            "driver",
            "subject",
            "player",
            "employee",
            "student",
            "household",
            "company",
            "device",
            "visitor",
            "subscriber",
            "guest",
            "passenger",
            "tenant",
            "borrower",
            "applicant",
            "buyer",
            "shopper",
            "participant",
            "respondent",
            "policyholder",
            "athlete",
        ]
        .contains(&word.as_str())
    })
}

/// Lexicon of spec `04`, section 2.5.
pub(crate) fn is_personal(name: &str) -> bool {
    let words = words(name);
    let joined = words.concat();
    let whole = [
        "email",
        "emails",
        "mail",
        "phone",
        "telephone",
        "mobile",
        "cellphone",
        "fax",
        "ssn",
        "passport",
        "iban",
        "surname",
        "firstname",
        "lastname",
        "fullname",
        "middlename",
        "maidenname",
        "forename",
        "givenname",
        "familyname",
        "nickname",
        "username",
        "address",
        "street",
        "birthdate",
        "birthday",
        "dob",
        "ip",
        "ipv4",
        "ipv6",
        "password",
        "passwd",
        "cardnumber",
        "creditcard",
        "cvv",
        "cvc",
        "taxid",
        "nationalid",
        "socialsecurity",
        "driverslicense",
        "licenseplate",
        "bic",
        "accountnumber",
        "bankaccount",
    ];
    if has(&words, &whole) {
        return true;
    }
    let pairs = [
        "emailaddress",
        "phonenumber",
        "mobilenumber",
        "socialsecurity",
        "passportnumber",
        "cardnumber",
        "creditcard",
        "cardno",
        "firstname",
        "lastname",
        "fullname",
        "middlename",
        "maidenname",
        "givenname",
        "familyname",
        "dateofbirth",
        "birthdate",
        "ipaddress",
        "taxid",
        "nationalid",
        "driverslicense",
        "driverlicense",
        "licenseplate",
        "accountnumber",
        "bankaccount",
        "routingnumber",
        "streetaddress",
        "macaddress",
        "customername",
        "patientname",
        "contactname",
        "personname",
        "cardholder",
    ];
    pairs.iter().any(|pair| joined.contains(pair))
}

/// Kind of a numeric column by its name and range.
pub(crate) fn measure(name: &str, logical_type: &LogicalType, binary: bool) -> Option<MeasureKind> {
    match logical_type {
        LogicalType::Bool => return Some(MeasureKind::Binary),
        LogicalType::Int | LogicalType::Float | LogicalType::Decimal { .. } => {}
        _ => return None,
    }
    if is_key(name) {
        return None;
    }
    if binary {
        return Some(MeasureKind::Binary);
    }
    let intensive = [
        "rate",
        "ratio",
        "price",
        "pct",
        "percent",
        "percentage",
        "share",
        "avg",
        "average",
        "mean",
        "median",
        "score",
        "rating",
        "temperature",
        "temp",
        "age",
        "lat",
        "latitude",
        "lng",
        "lon",
        "longitude",
        "year",
        "month",
        "week",
        "day",
        "hour",
        "position",
        "rank",
        "grid",
        "speed",
        "margin",
        "probability",
        "index",
        "level",
        "bmi",
        "ph",
        "density",
        "round",
        "zip",
        "postal",
        "prefix",
    ];
    Some(if has(&words(name), &intensive) {
        MeasureKind::Intensive
    } else {
        MeasureKind::Additive
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_split_into_words() {
        for (name, expected) in [
            ("customer_id", "customer id"),
            ("customerId", "customer id"),
            ("OrderID", "order id"),
            ("IPAddress", "ip address"),
            ("ORDER-DATE", "order date"),
            ("address2", "address2"),
            ("", ""),
        ] {
            assert_eq!(words(name).join(" "), expected, "{name}");
        }
        assert_eq!(singular("categories"), "category");
        assert_eq!(singular("statuses"), "statuse");
        assert_eq!(singular("status"), "status");
        assert_eq!(singular("addresses"), "address");
        assert_eq!(singular("boxes"), "box");
    }

    #[test]
    fn event_times_rank_above_other_times() {
        assert_eq!(event_time("created_at"), Some(3));
        assert_eq!(event_time("order_purchase_timestamp"), Some(3));
        assert_eq!(event_time("ts"), Some(2));
        assert_eq!(event_time("approved_at"), Some(1));
        for name in [
            "updated_at",
            "dob",
            "order_estimated_delivery_date",
            "valid_to",
        ] {
            assert_eq!(event_time(name), None, "{name}");
        }
    }

    #[test]
    fn personal_names() {
        for name in [
            "email",
            "Email",
            "contact_email",
            "phoneNumber",
            "ssn",
            "first_name",
            "LastName",
            "street_address",
            "date_of_birth",
            "client_ip",
            "iban",
            "credit_card_number",
            "customer_name",
        ] {
            assert!(is_personal(name), "{name}");
        }
        for name in [
            "id",
            "region",
            "amount",
            "product_name",
            "zip_code_prefix",
            "description",
            "shipping",
            "constructor_name",
            "emailed",
            "created_at",
        ] {
            assert!(!is_personal(name), "{name}");
        }
    }

    #[test]
    fn mutable_columns() {
        for name in ["lifetime_value", "last_seen_at", "current_plan"] {
            assert!(is_mutable(name), "{name}");
        }
        for name in ["n_orders", "order_count", "status", "total_spend"] {
            assert!(is_mutable_on_parent(name) && !is_mutable(name), "{name}");
        }
        assert!(!is_mutable_on_parent("state") && !is_mutable_on_parent("region"));
    }

    #[test]
    fn measures() {
        let int = LogicalType::Int;
        assert_eq!(measure("amount", &int, false), Some(MeasureKind::Additive));
        assert_eq!(
            measure("unit_price", &int, false),
            Some(MeasureKind::Intensive)
        );
        assert_eq!(measure("churned", &int, true), Some(MeasureKind::Binary));
        assert_eq!(measure("customer_id", &int, false), None);
        assert_eq!(measure("region", &LogicalType::Text, false), None);
    }
}
