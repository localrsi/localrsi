//! SYS-4 of `localrsi bench systems` without the rest of the CLI: the same corpora, one call per
//! timing, and the gates G-B4-05 (the worst repetition counts) and G-B4-06.
//!
//! ```sh
//! cargo rustc --release -p localrsi-redact --example sys4 -- -C opt-level=z
//! target/release/examples/sys4
//! ```
//!
//! The last flag matters. The CLI is linked with fat LTO at `"z"`, and that step does not
//! vectorize loops. Cargo links the tests, benches and examples of this package at level 3. With
//! a lowercase copy that relied on the vectorizer, one and the same scanner ran at 2.2 GB/s there
//! and at 1.2 GB/s in the CLI (M3 Pro, `transcript`).
//!
//! Arguments: MiB per corpus (128), repetitions (5), the largest size of the linearity series in
//! MiB (64, or 0 to skip it), and one corpus or family to run alone.

use std::time::Instant;

use localrsi_redact::ByteRedactor;
use localrsi_types::redact::Redactor;

struct Mix(u64);

impl Mix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
}

/// Synthetic secrets of every class, assembled at run time so the source holds none.
fn secrets() -> Vec<String> {
    let key = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASC".repeat(3);
    vec![
        format!(
            "-----BEGIN {} KEY-----\n{key}\n-----END {} KEY-----",
            "PRIVATE", "PRIVATE"
        ),
        format!(
            "Authorization: {} sk_live_{}",
            "Bearer", "Q1w2E3r4T5y6U7i8O9p0"
        ),
        format!("{}=hunter2-{}", "password", "correct-horse"),
        format!(
            "postgres://{}:{}@db.example.com:5432/app",
            "admin", "s3cr3t@word"
        ),
        format!(
            "{}.{}.{}",
            "eyJhbGciOiJIUzI1NiJ9",
            "eyJzdWIiOiIxMjM0NTY3ODkwIn0",
            "dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
        ),
        format!("Cookie: {}=abcdef0123456789", "session"),
        format!("{{\"{}\":\"AKIA{}\"}}", "access_key", "IOSFODNN7EXAMPLE"),
    ]
}

fn transcript(bytes: usize) -> String {
    const LINES: [&str; 8] = [
        "I will compare weekly revenue per region before looking at the discount change.\n",
        "The effect disappears once we condition on customer segment, so it is likely a mix shift.\n",
        "SELECT region, date_trunc('week', ordered_at) AS week, sum(amount) FROM orders GROUP BY 1, 2\n",
        "{\"role\":\"tool\",\"columns\":[\"region\",\"week\",\"sum\"],\"rows\":[[\"north\",\"2026-03-02\",18234.50]]}\n",
        "{\"role\":\"assistant\",\"step\":14,\"content\":\"The refund rate doubled in the north region.\"}\n",
        "Permutation test with 10000 resamples gives p = 3.1e-07 for a difference of 4.2 points.\n",
        "warning: 312 of 90211 rows have a null shipping date, all of them created after 2026-03-09.\n",
        "Der Umsatz ist im März gefallen, während die Zahl der Bestellungen gleich geblieben ist.\n",
    ];
    let secrets = secrets();
    let mut random = Mix(7);
    let mut text = String::with_capacity(bytes + 4096);
    let mut placed = 0;
    while text.len() < bytes {
        text.push_str(LINES[random.below(LINES.len() as u64) as usize]);
        if text.len() / 65_536 > placed {
            text.push_str(&secrets[placed % secrets.len()]);
            text.push('\n');
            placed += 1;
        }
    }
    text
}

fn dense(bytes: usize) -> String {
    let mut random = Mix(11);
    let mut text = String::with_capacity(bytes + 4096);
    while text.len() < bytes {
        let n = random.next();
        text.push_str(&format!(
            "{{\"ts\":{},\"max_tokens\":4096,\"total_tokens\":{},\"tokenizer\":\"bpe\",\"url\":\"https://api.example.com/v1/{}\",\"access\":\"private\",\"pass\":true,\"cookies\":3,\"msg\":\"basic secretary access\",\"password\":\"x{:x}\",\"api_version\":2,\"token\":null,\"level\":\"info\",\"duration_ms\":{},\"note\":\"request finished after one retry\"}}\n",
            1_760_000_000 + n % 100_000,
            n % 9000,
            n % 977,
            n >> 40,
            n % 811,
        ));
    }
    text
}

/// The adversarial families A1 to A5 of `06` section 5.3.
fn family(name: &str, bytes: usize) -> String {
    let unit = match name {
        "a1" => format!("-----BEGIN {} KEY-----\n", "PRIVATE"),
        "a2" => "password=".to_owned(),
        "a3" => "eyJ".to_owned() + &"abcdefghijklmnopqrstuvwxyz0123456789-_".repeat(4),
        "a4" => "\\\\\\\\\\\\\\\\\"".to_owned(),
        _ => "://".to_owned() + &"@".repeat(30),
    };
    let mut text = String::with_capacity(bytes + unit.len());
    if name == "a3" {
        text.push_str("eyJ");
        while text.len() < bytes {
            text.push_str("abcdefghijklmnopqrstuvwxyz0123456789-_");
        }
    } else {
        while text.len() < bytes {
            text.push_str(&unit);
        }
    }
    text.truncate(bytes.min(text.len()));
    while !text.is_char_boundary(text.len()) {
        text.pop();
    }
    text
}

fn time_redaction(text: &str) -> f64 {
    let started = Instant::now();
    let (out, _) = ByteRedactor.redact_str(text);
    let seconds = started.elapsed().as_secs_f64();
    std::hint::black_box(out.len());
    seconds.max(1e-9)
}

fn corpus(name: &str, bytes: usize) -> String {
    match name {
        "transcript" => transcript(bytes),
        "dense" => dense(bytes),
        other => family(other, bytes),
    }
}

/// Least-squares slope of log(time) on log(bytes).
fn slope(points: &[(f64, f64)]) -> f64 {
    let n = points.len() as f64;
    let mean = |of: fn(&(f64, f64)) -> f64| points.iter().map(of).sum::<f64>() / n;
    let (x, y) = (mean(|p| p.0), mean(|p| p.1));
    let over: f64 = points.iter().map(|p| (p.0 - x) * (p.1 - y)).sum();
    over / points.iter().map(|p| (p.0 - x).powi(2)).sum::<f64>()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let number = |i: usize, default| args.get(i).and_then(|a| a.parse().ok()).unwrap_or(default);
    let (mib, repetitions, largest) = (number(0, 128), number(1, 5), number(2, 64));
    let chosen = |name: &&str| args.get(3).is_none_or(|only| only == name);

    for name in ["transcript", "dense"].iter().filter(|name| chosen(name)) {
        let text = corpus(name, mib << 20);
        let speeds: Vec<f64> = (0..repetitions)
            .map(|_| text.len() as f64 / 1e9 / time_redaction(&text))
            .collect();
        let worst = speeds.iter().copied().fold(f64::INFINITY, f64::min);
        println!("{name:<11} worst {worst:.2} GB/s of {speeds:.2?}");
    }
    let families = ["transcript", "dense", "a1", "a2", "a3", "a4", "a5"];
    for name in families.iter().filter(|name| largest > 0 && chosen(name)) {
        let sizes = (0..usize::BITS)
            .map(|n| 1 << n)
            .take_while(|n| *n <= largest);
        let times: Vec<(f64, f64)> = sizes
            .map(|mib| {
                let text = corpus(name, mib << 20);
                let runs = (0..3).map(|_| time_redaction(&text));
                (text.len() as f64, runs.fold(f64::INFINITY, f64::min))
            })
            .collect();
        let ratio = times
            .windows(2)
            .map(|w| w[1].1 / w[0].1)
            .fold(0.0, f64::max);
        let logs: Vec<_> = times.iter().skip(1).map(|p| (p.0.ln(), p.1.ln())).collect();
        let speeds: Vec<f64> = times.iter().map(|p| p.0 / 1e9 / p.1).collect();
        println!(
            "{name:<11} worst doubling {ratio:.2}, slope {:.3}, GB/s by size {speeds:.2?}",
            slope(&logs)
        );
    }
}
