//! What transforms compute, what they may not do, and what the Gate learns about them (`04`
//! sections 7.2 to 7.4).

mod support;

use std::{sync::Arc, time::Instant};

use arrow_array::{
    Array, Date32Array, Decimal128Array, Float64Array, Int64Array, StringArray,
    TimestampMicrosecondArray, cast::AsArray, types::Int64Type,
};
use localrsi_sandbox::WorkerSandbox;
use localrsi_types::{
    data::LogicalType,
    error::{SandboxError, SandboxLimitKind},
    sandbox::*,
    time::UnixMillis,
};
use support::*;

const IDENTITY: &str = "return {'y': columns['x']}";

fn limits() -> SandboxLimits {
    SandboxLimits::default()
}

fn values(result: &TransformResult) -> Vec<Option<i64>> {
    let column = result.batch.column(0).as_primitive::<Int64Type>();
    column.iter().collect()
}

#[tokio::test]
async fn a_transform_computes_columns() {
    let sandbox = sandbox(1);
    let spec = body("total = sum(columns['x'])\nreturn {'y': [v * total for v in columns['x']]}");
    sandbox.check(&spec).await.unwrap();
    let first = sandbox.execute(&spec, &limits(), ints(1..4)).await.unwrap();
    assert_eq!(values(&first), [Some(6), Some(12), Some(18)]);
    assert_eq!(first.receipt.rows, 3);
    assert_eq!(first.receipt.code_hash, spec.code_hash);
    // Another sandbox agrees on every hash.
    let other = support::sandbox(1);
    let second = other.execute(&spec, &limits(), ints(1..4)).await.unwrap();
    assert_eq!(second.receipt.input_hash, first.receipt.input_hash);
    assert_eq!(second.receipt.output_hash, first.receipt.output_hash);
    let third = other.execute(&spec, &limits(), ints(1..5)).await.unwrap();
    assert_ne!(third.receipt.input_hash, first.receipt.input_hash);
    assert_ne!(third.receipt.output_hash, first.receipt.output_hash);
    let none = other.execute(&spec, &limits(), ints([])).await.unwrap();
    assert_eq!(none.batch.num_rows(), 0);
}

#[tokio::test]
async fn columns_keep_their_types() {
    let decimal = LogicalType::Decimal {
        precision: 12,
        scale: 2,
    };
    let prices = Decimal128Array::from(vec![Some(1050), None])
        .with_precision_and_scale(12, 2)
        .unwrap();
    let input = table(vec![
        ("name", Arc::new(StringArray::from(vec!["é", "b"]))),
        ("price", Arc::new(prices)),
        ("rate", Arc::new(Float64Array::from(vec![0.5, 1e-300]))),
        ("day", Arc::new(Date32Array::from(vec![19_722, 0]))),
        (
            "at",
            Arc::new(TimestampMicrosecondArray::from(vec![0, 1]).with_timezone("UTC")),
        ),
        ("hidden", Arc::new(Int64Array::from(vec![1, 2]))),
    ]);
    let columns = vec![
        column("name", LogicalType::Text),
        column("price", decimal),
        column("rate", LogicalType::Float),
        column("day", LogicalType::Date),
        column("at", LogicalType::Timestamp { utc: true }),
    ];
    // A column that is not declared does not reach the program.
    let source = "import datetime\n\
        def transform(columns):\n\
        \x20   assert sorted(columns) == ['at', 'day', 'name', 'price', 'rate']\n\
        \x20   assert columns['day'][0] == datetime.date(2023, 12, 31)\n\
        \x20   return {\n\
        \x20       'name': [v.upper() for v in columns['name']],\n\
        \x20       'price': [None if v is None else v * 2 for v in columns['price']],\n\
        \x20       'rate': columns['rate'],\n\
        \x20       'day': [v + datetime.timedelta(days=1) for v in columns['day']],\n\
        \x20       'at': columns['at'],\n\
        \x20   }\n";
    let spec = typed(source, columns.clone(), columns);
    let found = sandbox(1).execute(&spec, &limits(), input.clone()).await;
    let batch = found.unwrap().batch;
    assert_eq!(batch.column(0).as_string::<i32>().value(0), "É");
    let prices = batch
        .column(1)
        .as_primitive::<arrow_array::types::Decimal128Type>();
    assert_eq!(
        (prices.value_as_string(0).as_str(), prices.is_null(1)),
        ("21.00", true)
    );
    assert_eq!(batch.column(2), input.column(2));
    let days = batch
        .column(3)
        .as_primitive::<arrow_array::types::Date32Type>();
    assert_eq!(days.values()[..], [19_723, 1]);
    assert_eq!(batch.column(4), input.column(4));
}

/// The corpus of `04` section 7.4. Each program ends with the expected outcome, and the next one
/// finds a working sandbox.
#[tokio::test]
async fn hostile_programs_end_with_a_typed_error() {
    use SandboxLimitKind::{Memory, Output, Recursion};
    let sandbox = sandbox(1);
    let ends = async |source: &str| {
        let result = sandbox.execute(&body(source), &limits(), ints(0..3)).await;
        let next = sandbox
            .execute(&body(IDENTITY), &limits(), ints(0..3))
            .await;
        assert_eq!(values(&next.unwrap()), [Some(0), Some(1), Some(2)]);
        result
    };
    for (source, expected) in [
        ("def f():\n    return f()\nf()", Recursion),
        (
            "x = ()\nfor i in range(100000):\n    x = (x,)\nhash(x)",
            Recursion,
        ),
        ("[0] * 10**12", Memory),
        ("s = 'ab'\nwhile True:\n    s = s + s", Memory),
        (
            "x = []\nwhile True:\n    x.append('a' * 1000 + str(len(x)))",
            Memory,
        ),
        ("2 ** 10**9", Memory),
        ("'%1000000000d' % 3", Memory),
        ("list(range(10**10))", Memory),
        ("print('a' * 100000)", Output),
        ("while True:\n    print('a')", Output),
        // Catching the exception does not help.
        (
            "try:\n    'a' * 10**10\nexcept BaseException:\n    pass\nreturn {'y': columns['x']}",
            Memory,
        ),
        (
            "try:\n    print('a' * 100000)\nexcept BaseException:\n    pass\nreturn {'y': columns['x']}",
            Output,
        ),
    ] {
        let result = ends(source).await;
        assert_eq!(limit(&result), Some(expected), "{source}: {result:?}");
    }
    for source in [
        "open('/etc/passwd').read()",
        "try:\n    open('/etc/passwd')\nexcept BaseException:\n    pass\nreturn {'y': columns['x']}",
        "import os\nos.listdir('/')",
        "import os\nos.getenv('HOME')",
        "import pathlib\npathlib.Path('/tmp/x').write_text('x')",
        "__import__('os')",
    ] {
        let result = ends(source).await;
        assert!(
            matches!(result, Err(SandboxError::HostCallDenied { .. })),
            "{source}: {result:?}"
        );
    }
    for (source, expected) in [
        ("import os\nos.system('ls')", "AttributeError"),
        (
            "().__class__.__bases__[0].__subclasses__()",
            "AttributeError",
        ),
        ("import numpy", "ModuleNotFoundError"),
        ("import subprocess", "ModuleNotFoundError"),
        ("import socket", "ModuleNotFoundError"),
        ("return missing", "NameError"),
        ("1 / 0", "ZeroDivisionError"),
        ("raise SystemExit", "SystemExit"),
    ] {
        let result = ends(source).await;
        assert!(
            matches!(&result, Err(SandboxError::Runtime { exception, .. }) if exception == expected),
            "{source}: {result:?}"
        );
    }
    for source in [
        "return 1",
        "return {}",
        "return {'y': [1]}",
        "return {'y': ['a'] * 3}",
        "x = []\nx.append(x)\nreturn {'y': x}",
    ] {
        let result = ends(source).await;
        assert!(
            matches!(result, Err(SandboxError::OutputMismatch { .. })),
            "{source}: {result:?}"
        );
    }
}

#[tokio::test]
async fn time_limits_hold_inside_the_interpreter() {
    let short = SandboxLimits {
        cpu_ms: 200,
        ..limits()
    };
    let sandbox = sandbox(2);
    for source in [
        "while True:\n    pass",
        "sum(range(10**12))",
        "import math\nmath.factorial(10**7)",
        "while True:\n    try:\n        while True:\n            pass\n    except BaseException:\n        pass",
        "while True:\n    try:\n        missing\n    except NameError:\n        pass",
    ] {
        let started = Instant::now();
        let result = sandbox.execute(&body(source), &short, ints(0..3)).await;
        assert_eq!(
            limit(&result),
            Some(SandboxLimitKind::Cpu),
            "{source}: {result:?}"
        );
        assert!(started.elapsed().as_secs() < 4, "{source}");
    }
}

/// SBX-03: 128 MiB are there, and not much more.
#[tokio::test]
async fn the_memory_limit_is_where_it_should_be() {
    let sandbox = sandbox(1);
    let hold = |mib: u32| {
        body(&format!(
            "x = ['a' * (1 << 20) + str(i) for i in range({mib})]\nreturn {{'y': columns['x']}}"
        ))
    };
    // Also when an earlier job used as much.
    for _ in 0..5 {
        let result = sandbox.execute(&hold(110), &limits(), ints(0..3)).await;
        assert!(result.is_ok(), "{result:?}");
    }
    let result = sandbox.execute(&hold(130), &limits(), ints(0..3)).await;
    assert_eq!(limit(&result), Some(SandboxLimitKind::Memory));
}

#[tokio::test]
async fn sizes_are_checked_on_both_sides() {
    let sandbox = sandbox(1);
    let run = async |spec: &TransformSpec, limits: SandboxLimits, rows: i64| {
        limit(&sandbox.execute(spec, &limits, ints(0..rows)).await)
    };
    let few = SandboxLimits {
        input_cells: 10,
        ..limits()
    };
    assert_eq!(run(&body(IDENTITY), few, 10).await, None);
    assert_eq!(
        run(&body(IDENTITY), few, 11).await,
        Some(SandboxLimitKind::Input)
    );
    let text = vec![column("y", LogicalType::Text)];
    let big = typed(
        "def transform(columns):\n    return {'y': ['a' * 3000000 for v in columns['x']]}",
        vec![column("x", LogicalType::Int)],
        text,
    );
    assert_eq!(run(&big, limits(), 5).await, None);
    assert_eq!(run(&big, limits(), 6).await, Some(SandboxLimitKind::Output));
    let deep = spec(&format!("x = {}{}", "[".repeat(65), "]".repeat(65)));
    assert_eq!(
        run(&deep, limits(), 1).await,
        Some(SandboxLimitKind::Source)
    );
    let long = spec(&"# comment\n".repeat(7000));
    assert_eq!(
        run(&long, limits(), 1).await,
        Some(SandboxLimitKind::Source)
    );
}

/// SBX-11 and SBX-15.
#[tokio::test]
async fn nothing_differs_between_two_runs() {
    let source = "import random, time, datetime\n\
        time.sleep(1000)\n\
        now = int(datetime.datetime.now(datetime.timezone.utc).timestamp())\n\
        assert now == int(time.time())\n\
        words = {str(i) for i in range(100)}\n\
        return {'y': [now, random.randint(0, 10**9), list(words).index('7')]}";
    let run = async |seed, now| {
        let sandbox = sandbox(1).with_surroundings(seed, UnixMillis(now));
        let started = Instant::now();
        let result = sandbox.execute(&body(source), &limits(), ints(0..3)).await;
        assert!(started.elapsed().as_secs() < 60);
        values(&result.unwrap())
    };
    let first = run(1, 1_700_000_000_123).await;
    assert_eq!(first[0], Some(1_700_000_000));
    assert_eq!(run(1, 1_700_000_000_123).await, first);
    let other = run(2, 0).await;
    assert_eq!(other[0], Some(0));
    assert_ne!(other[1], first[1]);
}

#[tokio::test]
async fn inputs_must_fit_their_declaration() {
    let sandbox = sandbox(1);
    let run = async |inputs: Vec<TransformColumn>| {
        let int = vec![column("y", LogicalType::Int)];
        let spec = typed("def transform(columns):\n    return columns", inputs, int);
        let nulls = Int64Array::from(vec![Some(1), None]);
        let result = sandbox
            .execute(&spec, &limits(), table(vec![("x", Arc::new(nulls))]))
            .await;
        match result {
            Err(SandboxError::Runtime { exception, .. }) => exception,
            other => format!("{other:?}"),
        }
    };
    let strict = TransformColumn {
        nullable: false,
        ..column("x", LogicalType::Int)
    };
    for wrong in [
        column("z", LogicalType::Int),
        column("x", LogicalType::Text),
        strict,
    ] {
        assert_eq!(run(vec![wrong]).await, "InputMismatch");
    }
}

/// Section 7.4: messages can quote cells, so they are redacted and short, or absent.
#[tokio::test]
async fn messages_are_redacted_or_dropped() {
    let spec = body("raise ValueError('hunter2' + 'é' * 5000)");
    let message =
        async |sandbox: WorkerSandbox| match sandbox.execute(&spec, &limits(), ints(0..3)).await {
            Err(SandboxError::Runtime { exception, message }) => (exception, message.to_string()),
            other => panic!("{other:?}"),
        };
    let (exception, text) = message(sandbox(1)).await;
    assert_eq!((exception.as_str(), text.as_str()), ("ValueError", ""));
    let (_, text) = message(sandbox(1).with_redactor(Arc::new(Plain("hunter2")))).await;
    assert!(text.starts_with("line 2: [REDACTED]éé"), "{text}");
    assert_eq!(text.chars().count(), 256);
}

/// SBX-13: a worker for each call, gone afterwards, and no text that a row could have shaped.
#[tokio::test]
async fn the_gate_learns_only_the_output_or_the_kind_of_error() {
    let gate = WorkerSandbox::for_gate(binary()).with_redactor(Arc::new(Plain("")));
    let run = async |source: &str| {
        let result = gate.execute(&body(source), &limits(), ints(41..43)).await;
        assert!(gate.idle_workers().is_empty());
        result
    };
    let good = run("return {'y': [v + 1 for v in columns['x']]}")
        .await
        .unwrap();
    assert_eq!(values(&good), [Some(42), Some(43)]);
    for source in [
        "raise ValueError(str(columns['x'][0]))",
        "raise [KeyError, TypeError][columns['x'][0] % 2]",
        "return missing",
    ] {
        let Err(SandboxError::Runtime { exception, message }) = run(source).await else {
            panic!("{source}");
        };
        assert_eq!(
            (exception.as_str(), message.to_string().as_str()),
            ("Exception", "")
        );
    }
    let Err(SandboxError::OutputMismatch { reason }) = run("return {'y': ['a', 'b']}").await else {
        panic!("a wrong output");
    };
    assert_eq!(reason, "the output does not fit its declaration");
    let Err(SandboxError::HostCallDenied { name }) =
        run("open('/tmp/' + str(columns['x'][0]))").await
    else {
        panic!("a host call");
    };
    assert_eq!(name, "a host function");
    assert_eq!(
        limit(&run("[0] * 10**12").await),
        Some(SandboxLimitKind::Memory)
    );
}

#[tokio::test]
async fn check_compiles_and_does_not_run() {
    let sandbox = sandbox(1);
    sandbox.check(&body("while True:\n    pass")).await.unwrap();
    sandbox.check(&spec("while True:\n    pass")).await.unwrap();
    let wrong = sandbox.check(&spec("def transform(columns:")).await;
    assert!(
        matches!(wrong, Err(SandboxError::Syntax { .. })),
        "{wrong:?}"
    );
    let other = LogicalType::Other {
        name: "point".to_owned(),
    };
    let wrong = typed(
        "def transform(c): return c",
        vec![],
        vec![column("y", other)],
    );
    assert!(sandbox.check(&wrong).await.is_err());
}

/// More rows than one batch of the stream.
#[tokio::test]
async fn long_inputs_arrive_in_order() {
    let spec = body("return {'y': [v * 2 for v in columns['x']]}");
    let patient = SandboxLimits {
        cpu_ms: 20_000,
        wall_ms: 60_000,
        ..limits()
    };
    let rows = 150_000;
    let result = sandbox(1)
        .execute(&spec, &patient, ints(0..rows))
        .await
        .unwrap();
    let found = result.batch.column(0).as_primitive::<Int64Type>();
    assert!(found.values().iter().copied().eq((0..rows).map(|v| v * 2)));
}
