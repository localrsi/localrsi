//! Criterion view of NFR-006 (benchmark row SYS-3): one group per size band. `rewrite` is what
//! the limit covers, `seal_verify` is the round-trip check, `lookup` is a repeated query.
//!
//! `tests/latency.rs` checks the limits on 10,000 distinct queries.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use localrsi_types::data::Partition;

#[path = "../tests/common/mod.rs"]
mod common;

const TYPICAL: &str = "WITH recent AS (SELECT customer_id, sum(amount) AS total, count(*) AS n \
    FROM orders WHERE event_ts >= '2026-03-01' AND status IN ('paid', 'pending') \
    GROUP BY customer_id) SELECT c.region, avg(r.total) AS mean_total, \
    (SELECT max(amount) FROM orders) AS top FROM recent r JOIN customers c \
    ON c.customer_id = r.customer_id WHERE r.n > 1 GROUP BY c.region ORDER BY 2 DESC LIMIT 20";

/// Queries of the generator closest to these sizes.
const SIZES: [usize; 5] = [100, 256, 512, 1_024, 2_048];

fn seal(criterion: &mut Criterion) {
    let policy = common::policy();
    let mut queries = vec![("typical".to_owned(), TYPICAL.to_owned())];
    for size in SIZES {
        let candidates = (0..5_000).map(common::generator::valid);
        if let Some(query) = candidates
            .filter(|sql| sql.len() <= size)
            .max_by_key(String::len)
        {
            queries.push((format!("{size}B"), query));
        }
    }
    let mut group = criterion.benchmark_group("seal");
    for (name, sql) in &queries {
        group.throughput(Throughput::Bytes(sql.len() as u64));
        group.bench_with_input(BenchmarkId::new("rewrite", name), sql, |bencher, sql| {
            bencher.iter(|| policy.rewrite(black_box(sql), Partition::Discovery, 10_000));
        });
        let draft = policy.rewrite(sql, Partition::Discovery, 10_000).unwrap();
        group.bench_with_input(
            BenchmarkId::new("seal_verify", name),
            &draft,
            |bencher, draft| {
                bencher.iter(|| black_box(draft).verify());
            },
        );
        group.bench_with_input(BenchmarkId::new("lookup", name), sql, |bencher, sql| {
            bencher.iter(|| policy.seal(black_box(sql), Partition::Discovery, 10_000));
        });
    }
    group.finish();
}

criterion_group!(benches, seal);
criterion_main!(benches);
