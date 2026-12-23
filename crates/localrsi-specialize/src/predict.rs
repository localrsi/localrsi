//! Models as [`Predictor`]s: the Vault Gate calls them with feature rows and nothing else.

use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

use arrow_array::{ArrayRef, Float64Array, RecordBatch, StringArray};
use async_trait::async_trait;
use futures_util::StreamExt;
use localrsi_types::{
    columns::prediction_schema,
    error::{DataError, SidecarError, SwarmError},
    id::ContentHash,
    sidecar::{
        SidecarHost, SidecarItem, SidecarReply, SidecarRequest, SidecarSession, SidecarSpec,
    },
    verify::Predictor,
};
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

use crate::{
    conformal::Calibration,
    frame::{Column, Frame, times},
    math::config,
    metric::{Prediction, Truth},
};

const CALL_MS: u64 = 600_000;

/// Predictions in the contract's schema. `interval` adds the calibrated bounds.
pub(crate) fn to_batch(
    predictions: &[Prediction],
    interval: Option<&Calibration>,
) -> Result<RecordBatch, SwarmError> {
    let bound = |upper: bool| -> Float64Array {
        predictions
            .iter()
            .map(|p| {
                let (low, high) = interval?.interval(p.point?);
                Some(if upper { high } else { low })
            })
            .collect()
    };
    let columns: Vec<ArrayRef> = vec![
        Arc::new(
            predictions
                .iter()
                .map(|p| p.point)
                .collect::<Float64Array>(),
        ),
        Arc::new(bound(false)),
        Arc::new(bound(true)),
        Arc::new(
            predictions
                .iter()
                .map(|p| p.label.as_deref())
                .collect::<StringArray>(),
        ),
        Arc::new(
            predictions
                .iter()
                .map(|p| p.score)
                .collect::<Float64Array>(),
        ),
    ];
    RecordBatch::try_new(Arc::new(prediction_schema()), columns)
        .map_err(|e| DataError::Arrow(e).into())
}

/// Reads predictions back, and checks that there is one finite answer per row.
pub(crate) fn from_batches(
    batches: &[RecordBatch],
    rows: usize,
) -> Result<Vec<Prediction>, SwarmError> {
    let bad = |reason: &str| {
        SwarmError::Trainer(
            SidecarError::Protocol {
                reason: reason.to_owned(),
            }
            .into(),
        )
    };
    let schema = prediction_schema();
    if batches
        .iter()
        .any(|b| b.schema().fields() != schema.fields())
    {
        return Err(bad("predictions have another schema"));
    }
    let frame = Frame::read(batches)?;
    if frame.rows != rows {
        return Err(bad(
            "the number of predictions differs from the number of rows",
        ));
    }
    if frame.columns.iter().any(|c| c.non_finite > 0) {
        return Err(bad("a prediction is not finite"));
    }
    if rows == 0 {
        return Ok(vec![]);
    }
    let (point, label, score) = (
        frame.column("point")?,
        frame.column("label")?,
        frame.column("score")?,
    );
    (0..rows)
        .map(|r| {
            let p = Prediction {
                point: point.number(r),
                label: label.text(r).map(str::to_owned),
                score: score.number(r),
            };
            if p.point.is_none() && p.label.is_none() {
                return Err(bad("a row has no prediction"));
            }
            if p.score.is_some_and(|s| !(0.0..=1.0).contains(&s)) {
                return Err(bad("a probability is outside 0 to 1"));
            }
            Ok(p)
        })
        .collect()
}

/// A model of this crate. `frame` holds feature columns only.
#[async_trait]
pub(crate) trait Model: Send + Sync {
    fn hash(&self) -> ContentHash;
    async fn answer(&self, frame: &Frame) -> Result<Vec<Prediction>, SwarmError>;
}

/// The model with its calibration, in the form the gate takes.
pub(crate) struct Served {
    pub model: Arc<dyn Model>,
    pub calibration: Option<Calibration>,
}

#[async_trait]
impl Predictor for Served {
    fn artifact(&self) -> ContentHash {
        match &self.calibration {
            Some(c) => ContentHash::of_parts(
                "localrsi.calibrated.v1",
                &[&self.model.hash().0, &c.hash().0],
            ),
            None => self.model.hash(),
        }
    }

    async fn predict(&self, features: RecordBatch) -> Result<RecordBatch, SwarmError> {
        let frame = Frame::read(&[features])?;
        let answers = self.model.answer(&frame).await?;
        if answers.len() != frame.rows {
            return Err(config("the model did not answer every row"));
        }
        to_batch(&answers, self.calibration.as_ref())
    }
}

// ---------------------------------------------------------------- baselines

/// Majority class, or median for a number: the best constant under the metric (SP-06).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Constant {
    pub point: Option<f64>,
    pub label: Option<String>,
    /// Share of the positive class. The same for every row, so it ranks nothing.
    pub score: Option<f64>,
}

#[async_trait]
impl Model for Constant {
    fn hash(&self) -> ContentHash {
        ContentHash::of_parts("localrsi.constant.v1", &[format!("{self:?}").as_bytes()])
    }

    async fn answer(&self, frame: &Frame) -> Result<Vec<Prediction>, SwarmError> {
        let one = Prediction {
            point: self.point,
            label: self.label.clone(),
            score: self.score,
        };
        Ok(vec![one; frame.rows])
    }
}

/// Median of the values, for a number.
fn middle(values: impl Iterator<Item = f64>) -> Option<f64> {
    let mut sorted: Vec<f64> = values.collect();
    sorted.sort_by(f64::total_cmp);
    sorted.get(sorted.len() / 2).copied()
}

impl Constant {
    pub fn fit(truth: &[Truth], positive: Option<&str>) -> Result<Self, SwarmError> {
        let mut counts: BTreeMap<&str, u64> = BTreeMap::new();
        for t in truth {
            if let Truth::Label(name) = t {
                *counts.entry(name).or_default() += 1;
            }
        }
        if counts.is_empty() {
            let numbers = truth.iter().filter_map(|t| match t {
                Truth::Number(v) => Some(*v),
                Truth::Label(_) => None,
            });
            let point = middle(numbers).ok_or_else(|| config("there is no label to learn from"))?;
            return Ok(Self {
                point: Some(point),
                label: None,
                score: None,
            });
        }
        // The first of equally frequent classes, by name.
        let label = counts
            .iter()
            .max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0)))
            .map(|(l, _)| *l);
        let of = positive
            .or(label)
            .and_then(|name| counts.get(name))
            .copied()
            .unwrap_or(0);
        Ok(Self {
            point: None,
            label: label.map(str::to_owned),
            score: Some(of as f64 / truth.len() as f64),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Rule {
    AtMost(f64),
    Is(String),
}

/// The best split on one feature, with a constant on each side (`05` section 6.4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Stump {
    feature: String,
    rule: Rule,
    yes: Constant,
    /// Also for missing values.
    no: Constant,
}

fn follows(column: &Column, rule: &Rule, row: usize) -> bool {
    match rule {
        Rule::AtMost(cut) => column.number(row).is_some_and(|v| v <= *cut),
        Rule::Is(level) => column.render(row).as_ref() == Some(level),
    }
}

impl Stump {
    /// `None` when no split separates anything.
    pub fn fit(
        frame: &Frame,
        truth: &[Truth],
        positive: Option<&str>,
    ) -> Result<Option<Self>, SwarmError> {
        // Each class is one coordinate and a number is a single one, so Gini impurity and squared
        // error are the same sum.
        let mut classes: BTreeMap<&str, usize> = BTreeMap::new();
        for t in truth {
            if let Truth::Label(name) = t {
                let next = classes.len();
                classes.entry(name).or_insert(next);
            }
        }
        let width = classes.len().max(1);
        let value = |t: &Truth| match t {
            Truth::Label(name) => (classes.get(name.as_str()).copied().unwrap_or(0), 1.0),
            Truth::Number(v) => (0, *v),
        };
        let least = (truth.len() / 100).max(5);
        let mut best: Option<(f64, &Column, Rule)> = None;
        for column in &frame.columns {
            let mut rules: Vec<Rule> = vec![];
            if column.is_text() {
                let mut levels: BTreeMap<String, usize> = BTreeMap::new();
                for level in (0..frame.rows).filter_map(|r| column.render(r)) {
                    *levels.entry(level).or_default() += 1;
                }
                let mut levels: Vec<(String, usize)> =
                    levels.into_iter().filter(|(_, n)| *n >= least).collect();
                levels.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
                rules.extend(
                    levels
                        .into_iter()
                        .take(32)
                        .map(|(level, _)| Rule::Is(level)),
                );
            } else {
                let mut values: Vec<f64> =
                    (0..frame.rows).filter_map(|r| column.number(r)).collect();
                values.sort_by(f64::total_cmp);
                let cuts = (1..32).filter_map(|q| values.get(values.len() * q / 32).copied());
                let mut cuts: Vec<f64> = cuts.collect();
                cuts.dedup();
                rules.extend(cuts.into_iter().map(Rule::AtMost));
            }
            for rule in rules {
                let mut sides = [(0usize, vec![0.0f64; width]), (0usize, vec![0.0f64; width])];
                for (row, t) in truth.iter().enumerate() {
                    let side = &mut sides[usize::from(follows(column, &rule, row))];
                    let (class, v) = value(t);
                    side.0 += 1;
                    side.1[class] += v;
                }
                if sides.iter().any(|(n, _)| *n < least) {
                    continue;
                }
                // Within-side squares are smallest where these are largest.
                let gain: f64 = sides
                    .iter()
                    .map(|(n, s)| s.iter().map(|v| v * v).sum::<f64>() / *n as f64)
                    .sum();
                if best.as_ref().is_none_or(|(top, _, _)| gain > *top) {
                    best = Some((gain, column, rule));
                }
            }
        }
        let Some((_, column, rule)) = best else {
            return Ok(None);
        };
        let side = |want: bool| {
            let rows: Vec<Truth> = truth
                .iter()
                .enumerate()
                .filter(|(row, _)| follows(column, &rule, *row) == want)
                .map(|(_, t)| t.clone())
                .collect();
            Constant::fit(&rows, positive)
        };
        let (yes, no) = (side(true)?, side(false)?);
        Ok(Some(Self {
            feature: column.name.clone(),
            rule,
            yes,
            no,
        }))
    }
}

#[async_trait]
impl Model for Stump {
    fn hash(&self) -> ContentHash {
        ContentHash::of_parts("localrsi.stump.v1", &[format!("{self:?}").as_bytes()])
    }

    async fn answer(&self, frame: &Frame) -> Result<Vec<Prediction>, SwarmError> {
        let column = frame.column(&self.feature)?;
        Ok((0..frame.rows)
            .map(|row| {
                let side = if follows(column, &self.rule, row) {
                    &self.yes
                } else {
                    &self.no
                };
                Prediction {
                    point: side.point,
                    label: side.label.clone(),
                    score: side.score,
                }
            })
            .collect())
    }
}

/// Repeats the last season of the history, per group. A season of 1 repeats the last value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Seasonal {
    time: String,
    groups: Vec<String>,
    /// Milliseconds between two observations.
    step: f64,
    season: usize,
    /// Per group: the time of the last value, and the last season, oldest first.
    history: BTreeMap<String, (f64, Vec<f64>)>,
    fallback: f64,
}

fn group_name(frame: &Frame, groups: &[String], row: usize) -> Result<String, SwarmError> {
    let mut key = vec![];
    for name in groups {
        frame.column(name)?.key(row, &mut key);
    }
    // A hash, because the artifact is stored and an entity may be a person.
    Ok(ContentHash::of_parts("localrsi.series.v1", &[&key]).to_string())
}

impl Seasonal {
    /// `values[i]` is the target of row `rows[i]`. `rows` are the rows of the fit history.
    pub fn fit(
        frame: &Frame,
        time: &str,
        groups: &[String],
        rows: &[usize],
        values: &[f64],
    ) -> Result<Self, SwarmError> {
        let clock = times(frame.column(time)?);
        let mut series: BTreeMap<String, Vec<(f64, f64)>> = BTreeMap::new();
        for (row, value) in rows.iter().zip(values) {
            if let Some(at) = clock.get(*row).copied().flatten() {
                series
                    .entry(group_name(frame, groups, *row)?)
                    .or_default()
                    .push((at, *value));
            }
        }
        let mut steps = vec![];
        for s in series.values_mut() {
            s.sort_by(|a, b| a.0.total_cmp(&b.0));
            steps.extend(s.windows(2).map(|w| w[1].0 - w[0].0).filter(|d| *d > 0.0));
        }
        steps.sort_by(f64::total_cmp);
        let step = steps
            .get(steps.len() / 2)
            .copied()
            .ok_or_else(|| config("the series has one time only"))?;
        // The season with the smallest error on the history itself.
        let error = |season: usize| -> f64 {
            let misses: Vec<f64> = series
                .values()
                .filter(|s| s.len() >= 3 * season)
                .flat_map(|s| s.iter().zip(&s[season..]).map(|(a, b)| (a.1 - b.1).abs()))
                .collect();
            crate::math::mean(&misses).unwrap_or(f64::INFINITY)
        };
        let mut season = 1;
        for candidate in [4, 7, 12, 24, 52] {
            if error(candidate) < 0.95 * error(season) {
                season = candidate;
            }
        }
        let fallback =
            middle(values.iter().copied()).ok_or_else(|| config("the history is empty"))?;
        let history = series
            .into_iter()
            .filter_map(|(name, s)| {
                let last = s.last()?.0;
                let tail = s[s.len().saturating_sub(season)..]
                    .iter()
                    .map(|p| p.1)
                    .collect();
                Some((name, (last, tail)))
            })
            .collect();
        Ok(Self {
            time: time.to_owned(),
            groups: groups.to_vec(),
            step,
            season,
            history,
            fallback,
        })
    }
}

impl Seasonal {
    /// The forecast of each row, `None` where the series has no history and the fallback answers.
    fn forecasts(&self, frame: &Frame) -> Result<Vec<Option<f64>>, SwarmError> {
        let clock = times(frame.column(&self.time)?);
        (0..frame.rows)
            .map(|row| {
                let known = self.history.get(&group_name(frame, &self.groups, row)?);
                Ok(match (known, clock[row]) {
                    (Some((last, tail)), Some(at)) if !tail.is_empty() => {
                        let ahead = ((at - last) / self.step).round().max(1.0) as usize;
                        Some(tail[(ahead - 1) % tail.len()])
                    }
                    _ => None,
                })
            })
            .collect()
    }

    /// Rows of `frame` on which the forecast is the fallback, a constant (`11b`, P2-M7).
    pub fn fallback_rows(&self, frame: &Frame) -> Result<usize, SwarmError> {
        Ok(self
            .forecasts(frame)?
            .iter()
            .filter(|f| f.is_none())
            .count())
    }
}

#[async_trait]
impl Model for Seasonal {
    fn hash(&self) -> ContentHash {
        ContentHash::of_parts("localrsi.seasonal.v1", &[format!("{self:?}").as_bytes()])
    }

    async fn answer(&self, frame: &Frame) -> Result<Vec<Prediction>, SwarmError> {
        Ok(self
            .forecasts(frame)?
            .into_iter()
            .map(|point| Prediction {
                point: Some(point.unwrap_or(self.fallback)),
                ..Prediction::default()
            })
            .collect())
    }
}

// ---------------------------------------------------------------- tabular worker

pub(crate) struct Tabular {
    pub features: Vec<String>,
    pub artifact: ContentHash,
    pub worker: Arc<Worker>,
}

/// The `ml-zoo` process. Opened on first use, and again after a failure.
pub(crate) struct Worker {
    host: Arc<dyn SidecarHost>,
    spec: SidecarSpec,
    session: Mutex<Option<Box<dyn SidecarSession>>>,
}

impl Worker {
    pub fn new(host: Arc<dyn SidecarHost>, spec: SidecarSpec) -> Self {
        Self {
            host,
            spec,
            session: Mutex::new(None),
        }
    }

    pub async fn call(
        &self,
        request: SidecarRequest,
        input: Vec<RecordBatch>,
    ) -> Result<(Vec<SidecarReply>, Vec<RecordBatch>), SidecarError> {
        let mut slot = self.session.lock().await;
        let result = async {
            let session = match slot.as_mut() {
                Some(session) => session,
                None => slot.insert(self.host.open(self.spec.clone()).await?),
            };
            let mut stream = session.call(request, input, CALL_MS).await?;
            let (mut replies, mut batches, mut done) = (vec![], vec![], false);
            while let Some(item) = stream.next().await {
                match item? {
                    SidecarItem::Reply(SidecarReply::Done) => done = true,
                    SidecarItem::Reply(SidecarReply::Failed { error }) => {
                        return Err(SidecarError::Remote(error));
                    }
                    SidecarItem::Reply(reply) => replies.push(reply),
                    SidecarItem::Batch(batch) => batches.push(batch),
                }
            }
            if done {
                Ok((replies, batches))
            } else {
                Err(SidecarError::Protocol {
                    reason: "the worker ended without `Done`".to_owned(),
                })
            }
        }
        .await;
        // `Failed` leaves the worker in order. Anything else does not.
        if !matches!(result, Ok(_) | Err(SidecarError::Remote(_))) {
            *slot = None;
        }
        result
    }
}

#[async_trait]
impl Model for Tabular {
    fn hash(&self) -> ContentHash {
        self.artifact
    }

    async fn answer(&self, frame: &Frame) -> Result<Vec<Prediction>, SwarmError> {
        let rows: Vec<usize> = (0..frame.rows).collect();
        let mut out = Vec::with_capacity(rows.len());
        // Chunks stay below the frame limit, and rows keep their order.
        for chunk in rows.chunks(10_000) {
            let batch = select(frame, &self.features, chunk)?.to_batch()?;
            let request = SidecarRequest::PredictTabular {
                artifact: self.artifact,
            };
            let (_, batches) = self
                .worker
                .call(request, vec![batch])
                .await
                .map_err(|e| SwarmError::Trainer(e.into()))?;
            out.extend(from_batches(&batches, chunk.len())?);
        }
        Ok(out)
    }
}

/// The named columns of some rows, in the order of the names.
pub(crate) fn select(frame: &Frame, names: &[String], rows: &[usize]) -> Result<Frame, SwarmError> {
    let columns: HashMap<&str, usize> = frame
        .columns
        .iter()
        .enumerate()
        .map(|(i, c)| (c.name.as_str(), i))
        .collect();
    let picked = names
        .iter()
        .map(|name| {
            columns
                .get(name.as_str())
                .map(|i| frame.columns[*i].clone())
                .ok_or_else(|| config(format!("the data has no column `{name}`")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Frame {
        rows: frame.rows,
        columns: picked,
    }
    .take(rows))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::f;

    fn series(rows: usize) -> (Frame, Vec<f64>) {
        named_series(rows, "a")
    }

    fn named_series(rows: usize, shop: &str) -> (Frame, Vec<f64>) {
        let day = |i: usize| 1_700_000_000_000.0 + i as f64 * 86_400_000.0;
        let target: Vec<f64> = (0..rows).map(|i| 10.0 + (i % 7) as f64 * 3.0).collect();
        let batch = RecordBatch::try_from_iter([
            (
                "day",
                Arc::new((0..rows).map(|i| Some(day(i))).collect::<Float64Array>()) as ArrayRef,
            ),
            (
                "shop",
                Arc::new(StringArray::from(vec![shop; rows])) as ArrayRef,
            ),
        ])
        .unwrap();
        (Frame::read(&[batch]).unwrap(), target)
    }

    #[tokio::test]
    async fn sp06_the_seasonal_baseline_finds_the_week() {
        let (frame, target) = series(100);
        let fit: Vec<usize> = (0..70).collect();
        let model = Seasonal::fit(&frame, "day", &["shop".into()], &fit, &target[..70]).unwrap();
        assert_eq!(model.season, 7);
        let future = frame.take(&(75..100).collect::<Vec<_>>());
        let answers = model.answer(&future).await.unwrap();
        for (a, want) in answers.iter().zip(&target[75..]) {
            assert_eq!(a.point, Some(*want));
        }
        // An unknown shop gets the median, and no name is stored.
        assert!(!format!("{model:?}").contains("\"a\""));
        assert_eq!(model.fallback_rows(&future).unwrap(), 0);
        // P2-M7: a shop without history is counted.
        let (other, _) = named_series(100, "b");
        let other = other.take(&(75..100).collect::<Vec<_>>());
        assert_eq!(model.fallback_rows(&other).unwrap(), 25);
    }

    #[tokio::test]
    async fn predictions_round_trip_and_bad_ones_are_refused() {
        let calibration = Calibration {
            q_hat: f(2.0),
            coverage: crate::testing::u(0.8),
            points: 100,
            by_group: BTreeMap::new(),
            approximate: false,
        };
        let model = Constant {
            point: Some(5.0),
            label: None,
            score: None,
        };
        let served = Served {
            model: Arc::new(model.clone()),
            calibration: Some(calibration),
        };
        assert_ne!(served.artifact(), model.hash());
        let (frame, _) = series(3);
        let out = served.predict(frame.to_batch().unwrap()).await.unwrap();
        assert_eq!(*out.schema(), prediction_schema());
        let read = Frame::read(std::slice::from_ref(&out)).unwrap();
        assert_eq!(
            (read.columns[1].number(0), read.columns[2].number(0)),
            (Some(3.0), Some(7.0))
        );
        assert_eq!(
            from_batches(std::slice::from_ref(&out), 3).unwrap()[2].point,
            Some(5.0)
        );
        assert!(from_batches(&[out], 4).is_err());
        let nothing = to_batch(&[Prediction::default()], None).unwrap();
        assert!(from_batches(&[nothing], 1).is_err());
        let odd = Prediction {
            label: Some("x".into()),
            score: Some(1.5),
            point: None,
        };
        assert!(from_batches(&[to_batch(&[odd], None).unwrap()], 1).is_err());
    }
}
