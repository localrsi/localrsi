//! NFR-007 microbenchmarks. `B4` runs the 1 GB corpora.

#[path = "../tests/common/mod.rs"]
mod common;

use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use localrsi_redact::ByteRedactor;
use localrsi_types::redact::Redactor;

fn redact(c: &mut Criterion) {
    let bytes = 8 << 20;
    let mut group = c.benchmark_group("redact");
    for (name, text) in [
        ("transcript", common::transcript(bytes)),
        ("dense", common::dense(bytes)),
        ("clean", common::clean(bytes)),
    ] {
        group.throughput(Throughput::Bytes(text.len() as u64));
        group.bench_function(format!("whole/{name}"), |b| {
            b.iter(|| black_box(ByteRedactor.redact_str(black_box(&text))));
        });
        group.bench_function(format!("stream/{name}"), |b| {
            let mut out = Vec::with_capacity(text.len() + 1024);
            b.iter(|| {
                out.clear();
                let mut stream = ByteRedactor.stream();
                for chunk in text.as_bytes().chunks(4096) {
                    let _ = stream.push(chunk, &mut out);
                }
                black_box(stream.finish(&mut out))
            });
        });
    }
    let short = "The refund rate doubled in the north region after 9 March.";
    group.throughput(Throughput::Bytes(short.len() as u64));
    group.bench_function("whole/short", |b| {
        b.iter(|| black_box(ByteRedactor.redact_str(black_box(short))));
    });
    group.finish();
}

criterion_group!(benches, redact);
criterion_main!(benches);
