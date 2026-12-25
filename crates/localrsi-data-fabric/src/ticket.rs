//! The open vault: runs the frozen measurements once (FR-047, VLT-31).

use std::{collections::BTreeMap, sync::Arc};

use arrow_array::{
    Array, RecordBatch,
    cast::AsArray,
    types::{Float64Type, Int64Type},
};
use arrow_schema::DataType;
use async_trait::async_trait;
use datafusion::arrow::compute::{cast, concat_batches};
use localrsi_sql_vault::{SealPolicy, SealedSql, SealedVault};
use localrsi_types::{
    data::{
        CacheOutcome, LabeledHoldout, Partition, QueryLimits, QueryReceipt, VaultEvidence,
        VaultSplitReport,
    },
    error::{Classify, DataError, ErrorClass},
    id::ContentHash,
    num::FiniteF64,
    schema,
    verify::{
        EvidenceSet, Finalist, FrozenComparison, FrozenFinalists, Moments, SampleShape, StatTest,
        TestSample,
    },
};

use crate::{
    backend::Backend,
    meter::Meter,
    reason::{lost_task, split},
    source::run,
};

/// Larger than for an agent: a measurement may return one row per entity.
const LIMITS: QueryLimits = QueryLimits {
    max_rows: 5_000_000,
    max_result_bytes: 1024 * 1024 * 1024,
    timeout_ms: 600_000,
};

pub(crate) struct OpenVault {
    pub(crate) report: VaultSplitReport,
    pub(crate) policy: Arc<SealPolicy>,
    pub(crate) backend: Backend,
    pub(crate) memory: Arc<Meter>,
}

/// Another attempt could succeed, so nothing may be concluded from the failure.
fn is_transient(error: &DataError) -> bool {
    matches!(error.class(), ErrorClass::Transient | ErrorClass::Security)
}

impl OpenVault {
    /// Parsing and rewriting recurse with the depth of the query, and here they would run below
    /// the futures of the gate, the certification and the whole run. They get the empty stack of a
    /// blocking thread instead, where CPU work belongs anyway.
    async fn seal(&self, sql: &str) -> Result<SealedSql, DataError> {
        let (policy, sql) = (Arc::clone(&self.policy), sql.to_owned());
        let sealed = tokio::task::spawn_blocking(move || {
            policy.seal(&sql, Partition::SealedVault, LIMITS.max_rows)
        });
        Ok(sealed.await.map_err(lost_task)??)
    }

    async fn ask(&self, sql: &str) -> Result<localrsi_types::data::QueryResult, DataError> {
        let sealed = self.seal(sql).await?;
        let result = run(&self.backend, &sealed, &LIMITS, &self.memory).await?;
        // A `LIMIT` of the author is part of the measurement. Ours would falsify it.
        if result.receipt.truncated && sealed.receipt().row_limit == LIMITS.max_rows {
            return Err(DataError::ResultTooLarge {
                limit_bytes: LIMITS.max_result_bytes,
            });
        }
        Ok(result)
    }

    async fn measure(
        &self,
        finalist: &Finalist,
    ) -> Result<(Option<TestSample>, QueryReceipt), DataError> {
        let measurement = &finalist.claim.measurement;
        let result = self.ask(measurement.sql.get()).await?;
        let batch = concat_batches(&result.schema, &result.batches)?;
        Ok((sample(measurement.shape, &batch), result.receipt))
    }

    /// For a measurement that fails on vault rows. It has no result, and the certificate says so.
    async fn failed(&self, finalist: &Finalist) -> Result<QueryReceipt, DataError> {
        let sealed = self.seal(finalist.claim.measurement.sql.get()).await?;
        let rewrite = sealed.receipt();
        Ok(QueryReceipt {
            schema_version: schema::QUERY_RECEIPT,
            sealed_hash: rewrite.sealed_hash,
            split_hash: rewrite.split_hash,
            partition: rewrite.partition,
            result_hash: ContentHash::of_parts("localrsi.no_result.v1", &[]),
            rows: 0,
            bytes: 0,
            truncated: false,
            elapsed_us: 0,
            cache: CacheOutcome::Miss,
        })
    }
}

#[async_trait]
impl SealedVault for OpenVault {
    fn report(&self) -> &VaultSplitReport {
        &self.report
    }

    async fn evaluate(
        self: Box<Self>,
        frozen: &FrozenFinalists,
        tests: &[Option<StatTest>],
    ) -> Result<Vec<VaultEvidence>, DataError> {
        let mut evidence = Vec::with_capacity(frozen.finalists.len());
        for (at, finalist) in frozen.finalists.iter().enumerate() {
            // P2-M4: refused before the Vault opened, so nothing about it is read. `11e`, 1.7:
            // code between the query and the test could write the groups from the outcomes, so
            // a claim with any has no sample, whatever its registration says.
            let refused = tests.get(at).copied().flatten().is_none()
                || finalist.claim.measurement.transform.is_some();
            if refused {
                evidence.push(VaultEvidence {
                    hypothesis_id: finalist.registration.hypothesis_id,
                    claim_hash: finalist.registration.claim_hash,
                    sample: None,
                    checks: EvidenceSet::new(),
                    receipt: self.failed(finalist).await?,
                });
                continue;
            }
            let (sample, receipt) = match self.measure(finalist).await {
                Ok(measured) => measured,
                Err(error) if is_transient(&error) => return Err(error),
                Err(_) => (None, self.failed(finalist).await?),
            };
            let mut checks: EvidenceSet = BTreeMap::new();
            for query in &finalist.vault_checks.queries {
                match self.ask(query.sql.get()).await {
                    Ok(result) => {
                        checks.insert(query.key.clone(), result);
                    }
                    Err(error) if is_transient(&error) => return Err(error),
                    // The verifier reports the missing key.
                    Err(_) => {}
                }
            }
            evidence.push(VaultEvidence {
                hypothesis_id: finalist.registration.hypothesis_id,
                claim_hash: finalist.registration.claim_hash,
                sample,
                checks,
                receipt,
            });
        }
        Ok(evidence)
    }

    async fn open_comparison(
        self: Box<Self>,
        _frozen: &FrozenComparison,
    ) -> Result<LabeledHoldout, DataError> {
        Err(split("this vault was opened for finalists"))
    }
}

/// Reads a result as test input. `None` if the columns do not fit, or if too few rows are left
/// to form a sample. A row with a `NULL` or a non-finite number is dropped (NUM-07).
fn sample(shape: SampleShape, batch: &RecordBatch) -> Option<TestSample> {
    let rows = Rows::new(batch);
    match shape {
        SampleShape::GroupedMoments => {
            rows.named(&["grp", "n", "mean", "variance"])?;
            let groups = rows.text(0)?;
            let (n, mean, variance) = (rows.integers(1)?, rows.floats(2)?, rows.floats(3)?);
            let moments = (0..rows.count).filter_map(|row| {
                let moments = Moments {
                    n: u64::try_from(n[row]?).ok()?,
                    mean: mean[row]?,
                    variance: variance[row]?,
                };
                Some((groups[row].clone()?, moments))
            });
            let [a, b] = pair(moments)?;
            Some(TestSample::Moments { a, b })
        }
        SampleShape::GroupedCounts => {
            rows.named(&["grp", "n", "successes"])?;
            let groups = rows.text(0)?;
            let (n, successes) = (rows.integers(1)?, rows.integers(2)?);
            let counts = (0..rows.count).filter_map(|row| {
                let counts = (
                    u64::try_from(n[row]?).ok()?,
                    u64::try_from(successes[row]?).ok()?,
                );
                Some((groups[row].clone()?, counts)).filter(|(_, (n, hits))| hits <= n)
            });
            let [a, b] = pair(counts)?;
            Some(TestSample::Counts { a, b })
        }
        SampleShape::Contingency => {
            rows.named(&["row_label", "col_label", "n"])?;
            let (down, across, n) = (rows.text(0)?, rows.text(1)?, rows.integers(2)?);
            let mut cells = BTreeMap::new();
            for row in 0..rows.count {
                if let (Some(r), Some(c), Some(n)) = (&down[row], &across[row], n[row]) {
                    let cell: &mut u64 = cells.entry((r.clone(), c.clone())).or_default();
                    *cell = cell.checked_add(u64::try_from(n).ok()?)?;
                }
            }
            let labels = |pick: fn(&(String, String)) -> &String| {
                let mut labels = cells
                    .keys()
                    .map(|key| pick(key).clone())
                    .collect::<Vec<_>>();
                labels.sort();
                labels.dedup();
                labels
            };
            let (down, across) = (labels(|key| &key.0), labels(|key| &key.1));
            // A huge table is a wrong query, not a test.
            if down.len() < 2 || across.len() < 2 || down.len() * across.len() > 1_000_000 {
                return None;
            }
            let mut counts = Vec::with_capacity(down.len() * across.len());
            for r in &down {
                for c in &across {
                    counts.push(cells.get(&(r.clone(), c.clone())).copied().unwrap_or(0));
                }
            }
            Some(TestSample::Contingency {
                rows: u32::try_from(down.len()).ok()?,
                cols: u32::try_from(across.len()).ok()?,
                counts,
            })
        }
        SampleShape::GroupedValues => {
            rows.named(&["grp", "value"])?;
            let (groups, values) = (rows.text(0)?, rows.floats(1)?);
            let mut split = BTreeMap::<String, Vec<FiniteF64>>::new();
            for (group, value) in groups.into_iter().zip(values) {
                if let (Some(group), Some(value)) = (group, value) {
                    split.entry(group).or_default().push(value);
                }
            }
            let [a, b] = pair(split.into_iter())?;
            Some(TestSample::Values { a, b })
        }
        SampleShape::Pairs => {
            rows.named(&["x", "y"])?;
            let columns = rows.complete(0)?;
            let [x, y] = <[_; 2]>::try_from(columns).ok()?;
            (!x.is_empty()).then_some(TestSample::Pairs { x, y })
        }
        SampleShape::Design => {
            let regressors = batch.num_columns().checked_sub(1)?;
            let expected = (1..=regressors)
                .map(|k| format!("x{k}"))
                .collect::<Vec<_>>();
            let expected = std::iter::once("y").chain(expected.iter().map(String::as_str));
            rows.named(&expected.collect::<Vec<_>>())?;
            if !(1..=32).contains(&regressors) {
                return None;
            }
            let mut columns = rows.complete(0)?;
            let y = columns.remove(0);
            (!y.is_empty()).then_some(TestSample::Design {
                y,
                regressors: columns,
            })
        }
        SampleShape::PairedLosses => {
            // P2-H4: outcomes and predictions; the verifier computes both losses. The labels go to
            // it as they are, and it reads their order in time from them.
            rows.named(&["block", "outcome", "prediction"])?;
            let blocks = rows.text(0)?;
            let (outcome, prediction) = (rows.floats(1)?, rows.floats(2)?);
            let mut complete = Vec::with_capacity(rows.count);
            for row in 0..rows.count {
                if let (Some(name), Some(y), Some(p)) =
                    (&blocks[row], outcome[row], prediction[row])
                {
                    complete.push((name.clone(), y, p));
                }
            }
            // A missing prediction is not a perfect one: above 5% the rows left say nothing.
            if (rows.count - complete.len()) * 100 > rows.count * 5 {
                return None;
            }
            complete.sort_by(|a, b| {
                a.0.cmp(&b.0)
                    .then(a.1.get().total_cmp(&b.1.get()))
                    .then(a.2.get().total_cmp(&b.2.get()))
            });
            let (mut block, mut outcomes, mut predictions) = (Vec::new(), Vec::new(), Vec::new());
            for (name, y, p) in complete {
                block.push(name);
                outcomes.push(y);
                predictions.push(p);
            }
            (!block.is_empty()).then_some(TestSample::PairedLosses {
                block,
                outcome: outcomes,
                prediction: predictions,
            })
        }
    }
}

/// Exactly two groups. `a` has the smaller name in byte order.
fn pair<T>(groups: impl Iterator<Item = (String, T)>) -> Option<[T; 2]> {
    let mut groups = groups.collect::<Vec<_>>();
    groups.sort_by(|a, b| a.0.cmp(&b.0));
    match <[_; 2]>::try_from(groups) {
        Ok([(a, first), (b, second)]) if a != b => Some([first, second]),
        _ => None,
    }
}

struct Rows<'b> {
    batch: &'b RecordBatch,
    count: usize,
}

impl<'b> Rows<'b> {
    fn new(batch: &'b RecordBatch) -> Self {
        Self {
            batch,
            count: batch.num_rows(),
        }
    }

    fn named(&self, expected: &[&str]) -> Option<()> {
        let schema = self.batch.schema();
        let names = schema.fields().iter().map(|field| field.name().as_str());
        names.eq(expected.iter().copied()).then_some(())
    }

    fn text(&self, column: usize) -> Option<Vec<Option<String>>> {
        let array = cast(self.batch.column(column), &DataType::Utf8).ok()?;
        let values = array.as_string_opt::<i32>()?.iter();
        Some(values.map(|value| value.map(str::to_owned)).collect())
    }

    fn integers(&self, column: usize) -> Option<Vec<Option<i64>>> {
        let array = cast(self.batch.column(column), &DataType::Int64).ok()?;
        Some(array.as_primitive_opt::<Int64Type>()?.iter().collect())
    }

    fn floats(&self, column: usize) -> Option<Vec<Option<FiniteF64>>> {
        let source = self.batch.column(column);
        // Text that happens to parse is not a number.
        if !source.data_type().is_numeric() {
            return None;
        }
        let array = cast(source, &DataType::Float64).ok()?;
        let values = array.as_primitive_opt::<Float64Type>()?.iter();
        Some(values.map(|value| FiniteF64::new(value?).ok()).collect())
    }

    /// Numeric columns from `first` on, without the rows in which one of them is missing.
    fn complete(&self, first: usize) -> Option<Vec<Vec<FiniteF64>>> {
        let columns = first..self.batch.num_columns();
        let columns = columns
            .map(|column| self.floats(column))
            .collect::<Option<Vec<_>>>()?;
        let mut kept = vec![Vec::with_capacity(self.count); columns.len()];
        for row in 0..self.count {
            let values = columns
                .iter()
                .map(|column| column[row])
                .collect::<Option<Vec<_>>>();
            for (out, value) in kept.iter_mut().zip(values.into_iter().flatten()) {
                out.push(value);
            }
        }
        Some(kept)
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::{ArrayRef, Float64Array, Int64Array, StringArray};

    use super::*;

    fn batch(columns: Vec<(&str, ArrayRef)>) -> RecordBatch {
        RecordBatch::try_from_iter(columns).unwrap()
    }

    fn text(values: &[&str]) -> ArrayRef {
        Arc::new(StringArray::from(values.to_vec()))
    }

    fn floats(values: &[Option<f64>]) -> ArrayRef {
        Arc::new(Float64Array::from(values.to_vec()))
    }

    fn ints(values: &[i64]) -> ArrayRef {
        Arc::new(Int64Array::from(values.to_vec()))
    }

    fn f(value: f64) -> FiniteF64 {
        FiniteF64::new(value).unwrap()
    }

    #[test]
    fn group_a_is_the_smaller_name() {
        let rows = batch(vec![
            ("grp", text(&["treated", "control"])),
            ("n", ints(&[10, 20])),
            ("successes", ints(&[4, 5])),
        ]);
        let sample = sample(SampleShape::GroupedCounts, &rows);
        assert!(
            sample
                == Some(TestSample::Counts {
                    a: (20, 5),
                    b: (10, 4)
                })
        );
    }

    #[test]
    fn incomplete_rows_are_dropped() {
        let rows = batch(vec![
            ("x", floats(&[Some(1.0), None, Some(3.0), Some(f64::NAN)])),
            ("y", floats(&[Some(2.0), Some(9.0), Some(6.0), Some(1.0)])),
        ]);
        let expected = TestSample::Pairs {
            x: vec![f(1.0), f(3.0)],
            y: vec![f(2.0), f(6.0)],
        };
        assert!(sample(SampleShape::Pairs, &rows) == Some(expected));
    }

    #[test]
    fn a_contingency_table_is_row_major_with_zeros() {
        let rows = batch(vec![
            ("row_label", text(&["b", "a", "a"])),
            ("col_label", text(&["y", "x", "y"])),
            ("n", ints(&[1, 2, 3])),
        ]);
        let expected = TestSample::Contingency {
            rows: 2,
            cols: 2,
            counts: vec![2, 3, 0, 1],
        };
        assert!(sample(SampleShape::Contingency, &rows) == Some(expected));
    }

    #[test]
    fn a_wrong_shape_gives_no_sample() {
        let rows = batch(vec![
            ("grp", text(&["a", "b"])),
            ("value", text(&["1", "2"])),
        ]);
        assert!(
            sample(SampleShape::GroupedValues, &rows).is_none(),
            "text is not a number"
        );
        assert!(sample(SampleShape::Pairs, &rows).is_none(), "other names");
        let three = batch(vec![
            ("grp", text(&["a", "b", "c"])),
            ("value", floats(&[Some(1.0), Some(2.0), Some(3.0)])),
        ]);
        assert!(
            sample(SampleShape::GroupedValues, &three).is_none(),
            "three groups"
        );
        let design = batch(vec![
            ("y", floats(&[Some(1.0)])),
            ("x2", floats(&[Some(1.0)])),
        ]);
        assert!(sample(SampleShape::Design, &design).is_none());
    }
}
