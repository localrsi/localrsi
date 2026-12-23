use localrsi_types::num::FiniteF64;
use proptest::prelude::*;

use super::*;
use crate::math::Random;

const FINDING: HypothesisId = HypothesisId([1; 16]);
const OTHER: HypothesisId = HypothesisId([2; 16]);

fn value(label: &str, value: f64, unit: NumberUnit) -> GroundedValue {
    GroundedValue {
        label: label.to_owned(),
        value: FiniteF64::new(value).unwrap(),
        unit,
        finding: Some(FINDING),
        receipt: ContentHash::of_parts("test", &[label.as_bytes()]),
        denominator: None,
    }
}

fn plain(label: &str, v: f64) -> GroundedValue {
    value(label, v, NumberUnit::Plain)
}

fn part(label: &str, v: f64, denominator: &str) -> GroundedValue {
    GroundedValue {
        denominator: Some(denominator.to_owned()),
        ..plain(label, v)
    }
}

fn money(v: f64, code: &str) -> GroundedValue {
    let code = code.to_owned();
    value("revenue", v, NumberUnit::Currency { code })
}

fn report(text: &str, values: &[GroundedValue]) -> GroundingReport {
    let names = [
        "public.orders",
        "orders.amount_2023",
        "table_7",
        "fifty_plus",
    ];
    let names: Vec<String> = names.iter().map(|name| (*name).to_owned()).collect();
    ground(text, Some(FINDING), values, &names).unwrap()
}

fn passes(text: &str, values: &[GroundedValue]) -> bool {
    let report = report(text, values);
    assert!(report.total > 0, "no number found in {text:?}");
    report.is_fully_grounded()
}

fn check(cases: &[(&str, &[GroundedValue], bool)]) {
    for (text, values, wanted) in cases {
        let report = report(text, values);
        assert!(report.total > 0, "no number found in {text:?}");
        assert_eq!(report.is_fully_grounded(), *wanted, "{text:?}: {report:#?}");
    }
}

/// Every row of the table in section 8.3.
#[test]
fn gr_table() {
    let pair = [
        part("certified", 9.0, "finalists"),
        plain("finalists", 23.0),
    ];
    let mut three = pair.to_vec();
    three.push(plain("candidates", 31.0));
    let p = |v| [value("p", v, NumberUnit::PValue)];
    let usd = [money(4_751_203.11, "USD")];
    let interval = [plain("ci_low", 0.1004), plain("ci_high", 0.1196)];
    check(&[
        ("9 of 23 finalists (39.1%) passed", &pair, true),
        ("9 of 23 finalists (39.2%) passed", &pair, false),
        ("9 of 31 finalists passed", &three, false),
        ("p = 3.75e-7", &p(3.7512e-7), true),
        ("p = 3.75e-7", &p(3.7512e-6), false),
        ("p = 0.000", &p(3.7e-7), false),
        ("$4.75M", &usd, true),
        ("€4.75M", &usd, false),
        (
            "rose 5%",
            &[value("change", 5.0, NumberUnit::PercentPoint)],
            false,
        ),
        ("fell 12.3%", &[plain("change", 0.123)], false),
        ("between 10 and 12%", &interval, true),
        ("about 2 million", &[plain("users", 1_960_000.0)], true),
    ]);
    // The other examples of the section.
    check(&[
        ("$4.75M", &[money(4_758_000.0, "USD")], false),
        ("fell 12.3%", &[plain("change", -0.123)], true),
        (
            "rose 5 pp",
            &[value("change", 5.0, NumberUnit::PercentPoint)],
            true,
        ),
        ("p < 0.05", &p(0.049), true),
        ("p < 0.5", &p(0.049), false),
        ("p < 0.001", &p(1e-9), true),
        ("p < 0.002", &p(1e-9), false),
        ("p < 0.01", &p(0.02), false),
    ]);
}

/// The forms of section 8.1, each with the value it denotes.
#[test]
fn gr_forms() {
    let one = |text: &str| {
        let found = report(text, &[]);
        assert_eq!(found.citations.len(), 1, "{text:?}: {found:#?}");
        let citation = found.citations[0].clone();
        let start = citation.byte_offset as usize;
        assert_eq!(&text[start..start + citation.raw.len()], citation.raw);
        (citation.parsed.map(|p| p.to_string()), citation.unit)
    };
    let usd = || NumberUnit::Currency {
        code: "USD".to_owned(),
    };
    let coded = |code: &str| NumberUnit::Currency {
        code: code.to_owned(),
    };
    for (text, wanted, unit) in [
        ("1842", "1842", NumberUnit::Plain),
        ("1,234,567", "1234567", NumberUnit::Plain),
        ("0.0123", "0.0123", NumberUnit::Plain),
        ("-4.2", "-4.2", NumberUnit::Plain),
        ("−4.2", "-4.2", NumberUnit::Plain),
        ("3.75e-7", "0.000000375", NumberUnit::Plain),
        ("1.2E+05", "12e4", NumberUnit::Plain),
        ("3.75 × 10^-7", "0.000000375", NumberUnit::Plain),
        ("8.45×10^-6", "0.00000845", NumberUnit::Plain),
        ("3.75×10⁻⁷", "0.000000375", NumberUnit::Plain),
        ("12.3%", "12.3", NumberUnit::Percent),
        ("12.3 percent", "12.3", NumberUnit::Percent),
        ("42.5 %", "42.5", NumberUnit::Percent),
        ("2.1 pp", "2.1", NumberUnit::PercentPoint),
        ("2.1 percentage points", "2.1", NumberUnit::PercentPoint),
        ("35 bps", "0.35", NumberUnit::PercentPoint),
        ("$4.75M", "475e4", usd()),
        ("$1.4M", "14e5", usd()),
        ("-$4.75", "-4.75", usd()),
        ("$-4.75", "-4.75", usd()),
        ("US$3k", "3e3", usd()),
        ("€1.2bn", "12e8", coded("EUR")),
        ("₹38,860", "3886e1", coded("INR")),
        ("USD 3k", "3e3", usd()),
        ("3,000 USD", "3e3", usd()),
        ("4.75 million", "475e4", NumberUnit::Plain),
        ("5 million dollars", "5e6", usd()),
        ("$(1,234)", "-1234", usd()),
        ("(1,234)", "1234", NumberUnit::Plain),
        ("| (1,234) |", "-1234", NumberUnit::Plain),
        ("9/23", "9", NumberUnit::Plain),
        ("9 of 23", "9", NumberUnit::Plain),
        ("9 out of 23", "9", NumberUnit::Plain),
        ("3.2x", "3.2", NumberUnit::Plain),
        ("3.2×", "3.2", NumberUnit::Plain),
        ("p = 0.03", "0.03", NumberUnit::PValue),
        ("p-value of 0.03", "0.03", NumberUnit::PValue),
        ("twelve", "12", NumberUnit::Plain),
        ("Twenty", "2e1", NumberUnit::Plain),
        ("2024-03-05", "17095968e5", NumberUnit::Date),
        ("March 5, 2024", "17095968e5", NumberUnit::Date),
        ("5 March 2024", "17095968e5", NumberUnit::Date),
        ("1970-01-01T00:01", "6e4", NumberUnit::Date),
    ] {
        let (parsed, found) = one(text);
        // Compared as numbers: the canonical text of 1e3 and 1000 differs.
        let wanted: ExactDecimal = wanted.parse().unwrap();
        assert_eq!(parsed, Some(wanted.to_string()), "{text:?}");
        assert_eq!(found, unit, "{text:?}");
    }
    for ambiguous in [
        "5m",
        "1.234,56",
        "1,23,456",
        "12,34",
        "1,2345",
        "NaN",
        "inf",
        "-Infinity",
        "∞",
        "½",
        "1.2.3",
        "1/2/2024",
        "2024-13-05",
        "C$5",
        "€5 USD",
        ".5",
        "1e9999",
        "٣",
    ] {
        assert_eq!(one(ambiguous).0, None, "{ambiguous:?}");
    }
    for (text, wanted) in [
        ("10–12%", ["10", "12"]),
        ("10-12%", ["10", "12"]),
        ("between 10 and 12%", ["10", "12"]),
        ("10 to 12%", ["10", "12"]),
        ("10 to 12 percent", ["10", "12"]),
    ] {
        let found = report(text, &[]);
        let parsed = found
            .citations
            .iter()
            .map(|c| c.parsed.unwrap().to_string());
        assert_eq!(
            parsed.collect::<Vec<_>>(),
            wanted.map(|w| {
                let w: ExactDecimal = w.parse().unwrap();
                w.to_string()
            }),
            "{text:?}"
        );
        assert!(
            found
                .citations
                .iter()
                .all(|c| c.unit == NumberUnit::Percent),
            "{text:?}"
        );
    }
}

#[test]
fn gr_scope_labels_and_direction() {
    let run_level = GroundedValue {
        finding: None,
        ..plain("m_run", 5000.0)
    };
    let foreign = GroundedValue {
        finding: Some(OTHER),
        ..plain("orders", 1842.0)
    };
    // GR-04.
    assert!(passes("5,000 hypotheses", std::slice::from_ref(&run_level)));
    assert!(!passes("1842 orders", std::slice::from_ref(&foreign)));
    let run_text = ground("5,000 tests and 1842", None, &[run_level, foreign], &[]).unwrap();
    assert_eq!((run_text.grounded, run_text.total), (1, 2));
    // GR-05.
    let regions = [plain("n_regions", 3.0)];
    check(&[
        ("3 regions", &regions, true),
        (
            "one of three regions",
            &[part("hit", 1.0, "n_regions"), regions[0].clone()],
            true,
        ),
        ("three regions", &regions, true),
        ("3 stores", &regions, false),
        ("the region. 3 stores", &regions, false),
        ("30 stores", &[plain("n_regions", 30.0)], true),
    ]);
    // GR-06.
    let (up, down) = ([plain("lift", 0.123)], [plain("lift", -0.123)]);
    for (text, positive) in [
        ("Revenue rose by about 12.3%", true),
        ("a 12.3% increase", true),
        ("12.3% higher", true),
        ("up 12.3%", true),
        ("fell 12.3%", false),
        ("a decline of 12.3%", false),
        ("12.3% lower", false),
        ("dropped by 12.3 percent", false),
    ] {
        assert_eq!(passes(text, &up), positive, "{text}");
        assert_eq!(passes(text, &down), !positive, "{text}");
    }
    // A level after "to" has no sign.
    check(&[
        ("Conversion fell to 12.3%", &up, true),
        ("rose -12.3%", &down, false),
    ]);
}

#[test]
fn gr_derived_numbers() {
    let sums = [money(4_000_000.0, "USD"), {
        let mut before = money(3_200_000.0, "USD");
        before.label = "revenue_before".to_owned();
        before
    }];
    check(&[
        ("revenue rose 25.0%", &sums, true),
        ("revenue rose 24.0%", &sums, false),
        ("revenue fell 25.0%", &sums, false),
        ("revenue rose by $800,000", &sums, true),
        ("revenue rose by $810,000", &sums, false),
        ("1.25x the earlier revenue", &sums, true),
        ("1.35x the earlier revenue", &sums, false),
    ]);
    let rates = [plain("rate_after", 0.182), plain("rate_before", 0.091)];
    check(&[
        ("rose 9.1 pp", &rates, true),
        ("rose 9.2 pp", &rates, false),
        ("the rate doubled", &rates, true),
        ("the rate halved", &rates, true),
        ("the rate tripled", &rates, false),
    ]);
    // Both receipts of a derivation are listed.
    let found = report("rose 9.1 pp", &rates);
    assert_eq!(found.citations[0].receipts.len(), 2);
}

/// GR-11: two fractions with the same numerator must keep their own denominators.
#[test]
fn gr_clause_scoped_fractions() {
    let values = [
        part("churned_a", 22.0, "n_a"),
        plain("n_a", 206.0),
        part("churned_b", 22.0, "n_b"),
        plain("n_b", 195.0),
        plain("other", 0.4),
    ];
    check(&[
        ("22/206 (10.7%) against 22/195 (11.3%)", &values, true),
        ("22/206 (11.3%) against 22/195 (10.7%)", &values, false),
        ("22 of 206 churned, while 22 of 195 did", &values, true),
        ("22/206 users (40.0%)", &values, false),
        ("22/206 users; 40.0% elsewhere", &values, true),
        ("206/22", &values, false),
        ("22/0", &values, false),
        ("22/207", &values, false),
        ("23 of 206", &values, false),
    ]);
}

#[test]
fn gr_exempt_tokens() {
    let nothing: &[GroundedValue] = &[];
    for text in [
        "see `orders.amount_2023` and ``table_7``",
        "1. first\n2) second",
        "## 3.2 Results",
        "column x1 of table_2 in Q3 for F-0001",
        "section 5.2",
        "a two-sided test; no one knows",
        "the second half of the year",
        "R² improved",
        "the info in infinite nanoseconds",
        "see `public.orders`, `Orders` and `fifty_plus`",
        "a non-zero effect in a zero-inflated count",
    ] {
        let found = report(text, nothing);
        assert_eq!(found.total, 0, "{text:?}: {found:#?}");
    }
    // Hiding a number needs more than a hyphen, and dates are not exempt.
    check(&[
        ("by-45%", nothing, false),
        ("on 2024-03-05", nothing, false),
        ("an open ` tick 42", nothing, false),
        // P2-M6: a code span hides a name, never a number.
        ("see `x = 42`", nothing, false),
        ("revenue fell `50%`", nothing, false),
        ("``a ` 7``", nothing, false),
    ]);
    let day = [value(
        "cutoff",
        1_709_596_800_000.0 + 3_600_000.0,
        NumberUnit::Date,
    )];
    check(&[
        ("on 2024-03-05", &day, true),
        ("on March 6, 2024", &day, false),
        ("in March 2024", &day, true),
        ("in 2024", &day, true),
        ("in 2023", &day, false),
    ]);
}

/// A printed form of a value, with the receipts that support it.
fn print(random: &mut Random, form: usize, i: usize) -> (String, Vec<GroundedValue>) {
    let label = format!("v{i}");
    let (named, plain_value) = (
        |v, unit| vec![value(&label, v, unit)],
        |v| vec![plain(&label, v)],
    );
    let usd = NumberUnit::Currency {
        code: "USD".to_owned(),
    };
    let large = 10f64.powf(4.0 + 5.0 * random.unit());
    let share = 0.1 + 0.8 * random.unit();
    let groups = |v: f64| {
        let digits = format!("{v:.0}");
        let mut text = String::new();
        for (i, c) in digits.chars().enumerate() {
            if i > 0 && (digits.len() - i) % 3 == 0 {
                text.push(',');
            }
            text.push(c);
        }
        text
    };
    match form {
        0 => (format!("{large:.0} rows"), plain_value(large)),
        1 => (format!("{} rows", groups(large)), plain_value(large)),
        2 => (format!("a mean of {share:.4}"), plain_value(share)),
        3 => (
            format!("a share of {:.2}%", share * 100.0),
            plain_value(share),
        ),
        4 => {
            let p = 10f64.powf(-12.0 * random.unit() - 2.0);
            (format!("p = {p:.2e}"), named(p, NumberUnit::PValue))
        }
        5 => {
            let p = 10f64.powf(-12.0 * random.unit() - 2.0);
            let text = format!("{p:.2e}");
            let (mantissa, exponent) = text.split_once('e').unwrap();
            let text = format!("p = {mantissa} × 10^{exponent}");
            (text, named(p, NumberUnit::PValue))
        }
        6 => (
            format!("${:.2}M", large / 1e6 + 10.0),
            named(large + 1e7, usd),
        ),
        7 => (format!("USD {}", groups(large)), named(large, usd)),
        8 => (
            format!("up {:.2} pp", share * 10.0),
            named(share * 10.0, NumberUnit::PercentPoint),
        ),
        9 => (format!("fell {:.2}%", share * 100.0), plain_value(-share)),
        10 => {
            let b = 100 + random.below(900);
            let a = 10 + random.below(b - 10);
            let share = a as f64 / b as f64 * 100.0;
            let total = format!("n{i}");
            (
                format!("{a} of {b} users ({share:.1}%)"),
                vec![part(&label, a as f64, &total), plain(&total, b as f64)],
            )
        }
        _ => (
            format!("{:.2} million users", large / 1e6 + 10.0),
            plain_value(large + 1e7),
        ),
    }
}
const FORMS: usize = 12;

/// Random values survive every printed form.
#[test]
fn gr_round_trip() {
    let mut random = Random::new("test.round_trip", &[]);
    for i in 0..6000 {
        let (text, values) = print(&mut random, i % FORMS, i);
        assert!(passes(&text, &values), "{text:?} {values:?}");
    }
}

/// NFR-021: one changed digit in a report of twelve numbers is caught at least 99% of the time.
#[test]
fn gr_mutation_prop() {
    let mut random = Random::new("test.mutation", &[]);
    let (mut caught, mut tried) = (0, 0);
    for _ in 0..400 {
        let mut sentences = Vec::new();
        let mut values = Vec::new();
        for form in 0..FORMS {
            let (sentence, receipts) = print(&mut random, form, form);
            sentences.push(sentence);
            values.extend(receipts);
        }
        let text = sentences.join(".\n");
        assert!(passes(&text, &values), "{text}");
        let digits: Vec<usize> = (0..text.len())
            .filter(|i| text.as_bytes()[*i].is_ascii_digit())
            .collect();
        for _ in 0..10 {
            let at = digits[random.below(digits.len())];
            // The 10 in "× 10^" is notation.
            if text[at.saturating_sub(4)..].starts_with(" 10^")
                || text[at..].starts_with("10^")
                || text[at..].starts_with("0^")
            {
                continue;
            }
            let old = text.as_bytes()[at];
            let new = b'0' + (old - b'0' + 1 + random.below(9) as u8) % 10;
            let mut mutated = text.clone().into_bytes();
            mutated[at] = new;
            let mutated = String::from_utf8(mutated).unwrap();
            tried += 1;
            caught += usize::from(!report(&mutated, &values).is_fully_grounded());
        }
    }
    let rate = caught as f64 / tried as f64;
    println!("caught {caught} of {tried}");
    assert!(tried > 3000 && rate >= 0.99, "{rate}");
}

proptest! {
    /// Any text: no panic, and every citation is a real slice of the text in order.
    #[test]
    fn gr_any_text_is_safe(text in "[ -~\n₹€×⁻⁷–−²½|`$%(),./0-9eE]{0,120}") {
        let found = report(&text, &[plain("a", 5.0), part("b", 1.0, "a")]);
        let mut end = 0;
        for citation in &found.citations {
            let start = citation.byte_offset as usize;
            prop_assert!(start >= end);
            end = start + citation.raw.len();
            prop_assert_eq!(&text[start..end], &citation.raw);
        }
        prop_assert!(found.grounded <= found.total);
    }

    #[test]
    fn gr_any_unicode_is_safe(text in "\\PC{0,60}") {
        report(&text, &[]);
    }
}

/// `11e`, P2-M6: a word in backticks is a number unless the schema has a column of that name, and
/// `zero` is a number.
#[test]
fn gr_number_words_cannot_hide() {
    let nothing: &[GroundedValue] = &[];
    let half = [plain("revenue_change", -0.5)];
    let none = [plain("churned", 0.0), plain("churn_rate", 0.0)];
    check(&[
        // Astra's two sentences.
        ("Revenue fell by `fifty` percent", nothing, false),
        ("Revenue fell by zero percent", nothing, false),
        ("Revenue fell by `fifty` percent", &half, false),
        ("Revenue fell by fifty percent", &half, true),
        ("``thirty-five`` percent of users", nothing, false),
        ("`two hundred` users left", nothing, false),
        ("`orders.fifty` users left", nothing, false),
        ("Zero users churned", &none, true),
        ("zero of the users churned", &[plain("churned", 3.0)], false),
        ("a churn of zero percent", &none, true),
        ("zero stores", &none, false),
        // A p-value is never zero.
        ("p = zero", &[value("p", 1e-9, NumberUnit::PValue)], false),
    ]);
    // The same word is a name where the schema has it.
    let text = "users with `fifty` set";
    let known = ground(text, None, nothing, &["flags.fifty".to_owned()]).unwrap();
    assert_eq!(known.total, 0);
    let unknown = ground(text, None, nothing, &[]).unwrap();
    assert_eq!((unknown.total, unknown.grounded), (1, 0));
}

/// `11e`: a text without a number has not been checked against anything.
#[test]
fn gr_no_number_is_not_grounded() {
    for text in ["", "Revenue fell a lot", "see `public.orders`"] {
        let found = report(text, &[]);
        assert_eq!((found.total, found.grounded), (0, 0));
        assert!(!found.is_fully_grounded(), "{text:?}");
    }
}

/// The scan is linear: a long text of digits, ticks and brackets finishes.
#[test]
fn gr_long_input() {
    for unit in [
        "`",
        "1,",
        "(",
        "9/",
        "$-",
        "a1",
        "between 1 and ",
        "#1.\n",
        "p = ",
    ] {
        let text = unit.repeat(200_000 / unit.len());
        let found = report(&text, &[]);
        assert_eq!(found.grounded, 0);
    }
}

/// P2-M6: number words past twenty, hyphenated compounds, hundreds and dozens are numbers, and a
/// vague plural is a number that nothing grounds.
#[test]
fn gr_written_numbers() {
    let nothing: &[GroundedValue] = &[];
    let half = [plain("revenue_change", -0.5)];
    let most = [plain("revenue_change", -0.35)];
    let five = [plain("revenue_change", -0.05)];
    check(&[
        // The repro: no number for the lexer, so the sentence printed as grounded.
        ("Revenue fell by fifty percent", nothing, false),
        ("Revenue fell by fifty percent", &half, true),
        ("Revenue fell by thirty-five percent", &most, true),
        // Not "five percent".
        ("Revenue fell by thirty-five percent", &five, false),
        (
            "two hundred and fifty users",
            &[plain("n_users", 250.0)],
            true,
        ),
        ("two hundred fifty users", &[plain("n_users", 250.0)], true),
        (
            "two hundred and fifty users",
            &[plain("n_users", 200.0)],
            false,
        ),
        ("five hundred rows", &[plain("n_rows", 500.0)], true),
        ("five hundred rows", &[plain("n_rows", 700.0)], false),
        ("a dozen regions", &[plain("n_regions", 12.0)], true),
        ("two dozen regions", &[plain("n_regions", 24.0)], true),
        ("a hundred stores", &[plain("n_stores", 100.0)], true),
        ("Ninety-nine stores", &[plain("n_stores", 99.0)], true),
        (
            "forty thousand orders",
            &[plain("n_orders", 40_000.0)],
            true,
        ),
        ("thousands of rows", nothing, false),
        ("thousands of rows", &[plain("n_rows", 3_000.0)], false),
        ("dozens of regions", &[plain("n_regions", 36.0)], false),
    ]);
    let found = report("Revenue fell by thirty-five percent", &most);
    assert_eq!(found.total, 1);
    assert_eq!(found.citations[0].raw, "thirty-five percent");
    // Words that only look like numbers stay words.
    for text in [
        "a two-sided test; no one knows",
        "a hundredth",
        "the fiftieth day",
    ] {
        assert_eq!(report(text, nothing).total, 0, "{text:?}");
    }
}

/// P2-L4: in a bounded change the verb gives the sign and the bound the size.
#[test]
fn gr_bounded_changes() {
    let fell = [plain("revenue_change", -0.07)];
    let slipped = [plain("revenue_change", -0.03)];
    let rose = [plain("revenue_change", 0.07)];
    check(&[
        ("Revenue fell more than 5%", &fell, true),
        ("Revenue fell by at least 5%", &fell, true),
        ("Revenue fell more than 5%", &slipped, false),
        ("Revenue fell more than 5%", &rose, false),
        ("Revenue fell less than 5%", &slipped, true),
        ("Revenue fell less than 5%", &fell, false),
        ("Revenue rose more than 5%", &rose, true),
        ("Revenue rose more than 5%", &fell, false),
        // Within a factor of ten of the bound (GR-08).
        ("Revenue fell more than 0.5%", &fell, false),
    ]);
}
