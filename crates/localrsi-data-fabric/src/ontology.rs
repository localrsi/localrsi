//! The ontology: the reviewed file, the inferred graph, and what fits into a prompt
//! (FR-012 to FR-014).

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write as _,
};

use localrsi_redact::ByteRedactor;
use localrsi_types::{
    data::{
        Cardinality, ColumnAccess, Inference, LogicalType, MeasureKind, OntologyEntity,
        OntologyGraph, OntologyMeasure, OntologyRelation, QueryLimits, TableClass, TableRef,
        TableSchema, VaultSplitSpec, VisibleSchema, VisibleTable,
    },
    error::DataError,
    num::UnitF64,
    redact::Redacted,
    schema,
};
use serde::{Deserialize, Serialize};
use serde_saphyr::Spanned;

use crate::{backend::Backend, postgres::DeclaredLink, reason::connect, sql, survey::Survey};

const DAY_MS: u64 = 86_400_000;

/// Class of a table by decision of the operator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Placement {
    Temporal {
        column: String,
    },
    Entity {
        column: String,
    },
    Inherits {
        columns: Vec<String>,
        parent: TableRef,
        parent_columns: Vec<String>,
    },
    Static {
        reason: String,
    },
    Hidden,
}

/// A checked ontology file. Supplied values win over inferred ones.
#[derive(Debug, Clone, Default)]
pub(crate) struct Overrides {
    pub(crate) primary_entity: Option<TableRef>,
    pub(crate) anchor: Option<TableRef>,
    pub(crate) embargo_ms: u64,
    pub(crate) placements: BTreeMap<TableRef, Placement>,
    pub(crate) clear: BTreeSet<(TableRef, String)>,
    pub(crate) withheld: BTreeSet<(TableRef, String)>,
    keys: BTreeMap<TableRef, Vec<String>>,
    event_times: BTreeMap<TableRef, String>,
    pub(crate) relations: Vec<DeclaredLink>,
    measures: BTreeMap<(TableRef, String), MeasureKind>,
}

type Name = Spanned<String>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Document {
    version: u32,
    primary_entity: Option<Name>,
    anchor: Option<Name>,
    embargo_days: Option<u32>,
    #[serde(default)]
    tables: Vec<Table>,
    #[serde(default)]
    relations: Vec<Relation>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Class {
    Temporal,
    Entity,
    Inherits,
    Static,
    Hidden,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Table {
    name: Name,
    class: Option<Class>,
    /// Split key of `temporal` and `entity`.
    column: Option<Name>,
    parent: Option<Name>,
    #[serde(default)]
    columns: Vec<Name>,
    #[serde(default)]
    parent_columns: Vec<Name>,
    reason: Option<String>,
    #[serde(default)]
    primary_key: Vec<Name>,
    event_time: Option<Name>,
    #[serde(default)]
    withheld: Vec<Name>,
    #[serde(default)]
    clear: Vec<Name>,
    #[serde(default)]
    additive: Vec<Name>,
    #[serde(default)]
    intensive: Vec<Name>,
    #[serde(default)]
    binary: Vec<Name>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Relation {
    from: Name,
    columns: Vec<Name>,
    to: Name,
    to_columns: Vec<Name>,
}

/// Looks names up and reports the line of an unknown one (FR-013).
struct Names<'t>(&'t [TableSchema]);

impl<'t> Names<'t> {
    fn table(&self, name: &Name) -> Result<&'t TableSchema, DataError> {
        let found = self.0.iter().find(|table| {
            table.table.to_string() == name.value
                || (table.table.schema.is_none() && format!("public.{}", table.table) == name.value)
        });
        found.ok_or_else(|| {
            connect(format!(
                "ontology file, line {}: unknown table `{}`",
                name.referenced.line(),
                name.value
            ))
        })
    }

    fn column(&self, table: &TableSchema, name: &Name) -> Result<String, DataError> {
        let mut columns = table.columns.iter();
        if columns.any(|column| column.name == name.value) {
            return Ok(name.value.clone());
        }
        Err(connect(format!(
            "ontology file, line {}: table `{}` has no column `{}`",
            name.referenced.line(),
            table.table,
            name.value
        )))
    }

    fn columns(&self, table: &TableSchema, names: &[Name]) -> Result<Vec<String>, DataError> {
        names.iter().map(|name| self.column(table, name)).collect()
    }
}

impl Overrides {
    pub(crate) fn parse(text: &str, tables: &[TableSchema]) -> Result<Self, DataError> {
        let document = serde_saphyr::from_str::<Document>(text).map_err(|error| {
            // Its message can quote the file, so only the place is kept.
            let line = error.location().map_or(0, |location| location.line());
            connect(format!(
                "ontology file, line {line}: not valid YAML, or an unknown or repeated field"
            ))
        })?;
        if document.version != 1 {
            return Err(connect("ontology file: `version` must be 1"));
        }
        let names = Names(tables);
        let known = |name: &Option<Name>| {
            let table = name.as_ref().map(|name| names.table(name)).transpose();
            table.map(|table| table.map(|table| table.table.clone()))
        };
        let mut out = Self {
            primary_entity: known(&document.primary_entity)?,
            anchor: known(&document.anchor)?,
            embargo_ms: u64::from(document.embargo_days.unwrap_or(0)) * DAY_MS,
            ..Self::default()
        };
        for entry in &document.tables {
            out.add_table(&names, entry)?;
        }
        for relation in &document.relations {
            let (from, to) = (names.table(&relation.from)?, names.table(&relation.to)?);
            if relation.columns.is_empty() || relation.columns.len() != relation.to_columns.len() {
                return Err(connect(format!(
                    "ontology file, line {}: `columns` and `to_columns` differ in length",
                    relation.from.referenced.line()
                )));
            }
            out.relations.push(DeclaredLink {
                from: from.table.clone(),
                from_columns: names.columns(from, &relation.columns)?,
                to: to.table.clone(),
                to_columns: names.columns(to, &relation.to_columns)?,
            });
        }
        Ok(out)
    }

    fn add_table(&mut self, names: &Names<'_>, entry: &Table) -> Result<(), DataError> {
        let table = names.table(&entry.name)?;
        let line = entry.name.referenced.line();
        let reference = table.table.clone();
        let missing = |what: &str| connect(format!("ontology file, line {line}: {what}"));
        let key = || {
            let column = entry.column.as_ref();
            let column = column.ok_or_else(|| missing("this class needs `column`"))?;
            names.column(table, column)
        };
        if let Some(class) = &entry.class {
            let placement = match class {
                Class::Hidden => Placement::Hidden,
                Class::Static => Placement::Static {
                    reason: entry
                        .reason
                        .clone()
                        .unwrap_or_else(|| "confirmed in the ontology file".to_owned()),
                },
                Class::Temporal => Placement::Temporal { column: key()? },
                Class::Entity => Placement::Entity { column: key()? },
                Class::Inherits => {
                    let parent = entry.parent.as_ref();
                    let parent = parent.ok_or_else(|| missing("`inherits` needs `parent`"))?;
                    let parent = names.table(parent)?;
                    Placement::Inherits {
                        columns: names.columns(table, &entry.columns)?,
                        parent_columns: names.columns(parent, &entry.parent_columns)?,
                        parent: parent.table.clone(),
                    }
                }
            };
            if self
                .placements
                .insert(reference.clone(), placement)
                .is_some()
            {
                return Err(missing("the table is listed twice"));
            }
        }
        if !entry.primary_key.is_empty() {
            let key = names.columns(table, &entry.primary_key)?;
            self.keys.insert(reference.clone(), key);
        }
        if let Some(column) = &entry.event_time {
            let column = names.column(table, column)?;
            self.event_times.insert(reference.clone(), column);
        }
        let pairs = |list: &[Name]| {
            let columns = names.columns(table, list)?.into_iter();
            Ok::<_, DataError>(columns.map(|column| (reference.clone(), column)))
        };
        self.withheld.extend(pairs(&entry.withheld)?);
        self.clear.extend(pairs(&entry.clear)?);
        for (list, kind) in [
            (&entry.additive, MeasureKind::Additive),
            (&entry.intensive, MeasureKind::Intensive),
            (&entry.binary, MeasureKind::Binary),
        ] {
            self.measures.extend(pairs(list)?.map(|pair| (pair, kind)));
        }
        Ok(())
    }

    /// The operator's `--group` and `--time` (`specialize`, `11b` P2-H1), as placements of every
    /// table that has the column. A group alone makes an entity split by that column, a time
    /// makes a temporal split. Both make a temporal split in which each entity is on one side
    /// too, so a table with only one of the two columns is refused. Refused as well when the
    /// ontology file splits such a table otherwise, or when no table has the column. Static and
    /// hidden tables are kept.
    pub(crate) fn pin(
        &mut self,
        tables: &[TableSchema],
        pins: &crate::fabric::SplitPins,
    ) -> Result<(), DataError> {
        let holding = |column: &str| {
            let tables = tables.iter().filter(|table| {
                let mut columns = table.columns.iter();
                columns.any(|entry| entry.name == column)
            });
            tables.map(|table| table.table.clone()).collect::<Vec<_>>()
        };
        let missing = |flag: &str, column: &str| {
            connect(format!(
                "no table has the column `{column}` that {flag} names"
            ))
        };
        let grouped = pins.group.as_deref().map(holding).unwrap_or_default();
        let timed = pins.time.as_deref().map(holding).unwrap_or_default();
        if let Some(group) = pins.group.as_deref().filter(|_| grouped.is_empty()) {
            return Err(missing("--group", group));
        }
        if let Some(time) = pins.time.as_deref().filter(|_| timed.is_empty()) {
            return Err(missing("--time", time));
        }
        // Reference data and hidden tables stay as the ontology file declares them.
        let kept = |placements: &BTreeMap<TableRef, Placement>, table: &TableRef| {
            let found = placements.get(table);
            matches!(found, Some(Placement::Static { .. } | Placement::Hidden))
        };
        if let (Some(group), Some(time)) = (&pins.group, &pins.time) {
            let lacks = |table: &&TableRef| {
                grouped.contains(table) != timed.contains(table) && !kept(&self.placements, table)
            };
            if let Some(table) = grouped.iter().chain(&timed).find(lacks) {
                let why = crate::plan::both_needed(table, group, time);
                return Err(crate::reason::split(why));
            }
        }
        // Whether the table has the placement now.
        let mut place = |table: TableRef, placement: Placement| -> Result<bool, DataError> {
            match self.placements.get(&table) {
                _ if kept(&self.placements, &table) => Ok(false),
                Some(found) if *found != placement => Err(connect(format!(
                    "the ontology file gives `{table}` another split class than --group or --time"
                ))),
                _ => {
                    self.placements.insert(table, placement);
                    Ok(true)
                }
            }
        };
        match (&pins.group, &pins.time) {
            (Some(group), None) => {
                for table in grouped {
                    let column = group.clone();
                    place(table, Placement::Entity { column })?;
                }
            }
            (_, Some(time)) => {
                for table in timed {
                    let column = time.clone();
                    if place(table.clone(), Placement::Temporal { column })? {
                        self.anchor.get_or_insert_with(|| table.clone());
                        self.event_times.insert(table, time.clone());
                    }
                }
            }
            (None, None) => {}
        }
        Ok(())
    }

    /// Puts supplied keys and times into the survey. A key that is not unique is refused: the
    /// guards rely on it when they decide the side of a child row.
    pub(crate) async fn apply(
        &self,
        source: &Backend,
        survey: &mut Survey,
    ) -> Result<(), DataError> {
        for table in &mut survey.tables {
            let reference = table.schema.table.clone();
            if let Some(key) = self.keys.get(&reference) {
                let columns = key.iter().map(|column| sql::identifier(column));
                let filled = key
                    .iter()
                    .map(|column| format!("{} IS NOT NULL", sql::identifier(column)));
                let statement = format!(
                    "SELECT COUNT(*) AS n FROM (SELECT DISTINCT {} FROM {} WHERE {}) AS d",
                    columns.collect::<Vec<_>>().join(", "),
                    sql::relation(&reference),
                    filled.collect::<Vec<_>>().join(" AND ")
                );
                let limits = QueryLimits {
                    timeout_ms: 3_600_000,
                    ..QueryLimits::default()
                };
                let answer = source.fetch(&statement, 1, &limits).await?;
                if sql::count(&answer.batch, 0, 0) != table.rows {
                    return Err(connect(format!(
                        "ontology file: the primary key of `{reference}` is not unique"
                    )));
                }
                table.schema.primary_key.clone_from(key);
            }
            let timed = match self.placements.get(&reference) {
                Some(Placement::Temporal { column }) => Some(column),
                _ => self.event_times.get(&reference),
            };
            if let Some(column) = timed {
                table.event_time = Some(column.clone());
            }
        }
        Ok(())
    }
}

fn unit(value: f64) -> UnitF64 {
    UnitF64::new(value).unwrap_or(UnitF64::ZERO)
}

/// Share of the child's values that the parent has, on Discovery rows. Asked through the guard
/// like any agent query (VLT-40).
pub(crate) type Contained = BTreeMap<usize, f64>;

/// Builds the graph that agents see. Withheld columns and hidden tables are not in it.
/// `contained` is by position in `survey.links`.
pub(crate) fn graph(
    catalog: &localrsi_types::data::SchemaCatalog,
    split: Option<&VaultSplitSpec>,
    survey: &Survey,
    contained: &Contained,
    binary: &BTreeSet<(TableRef, String)>,
    overrides: &Overrides,
) -> OntologyGraph {
    let shown = |table: &TableRef| {
        split.is_none_or(|split| split.tables.iter().any(|entry| entry.table == *table))
    };
    let clear = |table: usize, names: &[String]| {
        let columns = &catalog.tables[table].columns;
        names.iter().all(|name| {
            let mut columns = columns.iter();
            columns.any(|c| c.name == *name && c.access == ColumnAccess::Clear)
        })
    };
    let mut graph = OntologyGraph {
        schema_version: schema::ONTOLOGY,
        catalog_fingerprint: catalog.dataset_fingerprint,
        entities: Vec::new(),
        relations: Vec::new(),
        measures: Vec::new(),
    };
    for (at, table) in catalog.tables.iter().enumerate() {
        if !shown(&table.table) {
            continue;
        }
        let surveyed = &survey.tables[at];
        let reference = &table.table;
        let key = if clear(at, &table.primary_key) {
            table.primary_key.clone()
        } else {
            Vec::new()
        };
        let event_time = surveyed.event_time.clone();
        let event_time = event_time.filter(|name| clear(at, std::slice::from_ref(name)));
        if !key.is_empty() || event_time.is_some() {
            let supplied = overrides.keys.contains_key(reference)
                || overrides.event_times.contains_key(reference);
            let mut evidence = Vec::new();
            if !key.is_empty() {
                evidence.push("unique_key".to_owned());
            }
            if event_time.is_some() {
                evidence.push("native_time".to_owned());
            }
            graph.entities.push(OntologyEntity {
                name: crate::names::stem(&reference.name).join("_"),
                table: reference.clone(),
                key,
                event_time,
                inference: Inference {
                    confidence: unit(if supplied { 1.0 } else { 0.9 }),
                    declared: supplied,
                    evidence,
                },
            });
        }
        for column in &table.columns {
            let pair = (reference.clone(), column.name.clone());
            let supplied = overrides.measures.get(&pair).copied();
            let foreign = survey
                .links
                .iter()
                .any(|link| link.from == at && link.from_columns.contains(&column.name));
            let is_key = foreign || table.primary_key.contains(&column.name);
            let inferred = || {
                let is_binary = binary.contains(&pair);
                crate::names::measure(&column.name, &column.logical_type, is_binary)
            };
            let kind = supplied.or_else(|| if is_key { None } else { inferred() });
            if let Some(kind) = kind.filter(|_| column.access == ColumnAccess::Clear) {
                graph.measures.push(OntologyMeasure {
                    table: reference.clone(),
                    column: column.name.clone(),
                    kind,
                    inference: Inference {
                        confidence: unit(if supplied.is_some() { 1.0 } else { 0.7 }),
                        declared: supplied.is_some(),
                        evidence: vec!["type_and_name".to_owned()],
                    },
                });
            }
        }
    }
    for (at, link) in survey.links.iter().enumerate() {
        let (from, to) = (&catalog.tables[link.from], &catalog.tables[link.to]);
        let visible = shown(&from.table)
            && shown(&to.table)
            && clear(link.from, &link.from_columns)
            && clear(link.to, &link.to_columns);
        if !visible {
            continue;
        }
        let share = contained.get(&at).copied();
        let mut evidence = vec![
            if link.declared {
                "declared"
            } else {
                "name_match"
            }
            .to_owned(),
        ];
        if let Some(share) = share {
            evidence.push(format!("containment={share:.3}"));
        }
        if link.unique {
            // The verifier joins a parent only by a key that is known to be unique.
            evidence.push("unique_target".to_owned());
        }
        let confidence = if link.declared {
            1.0
        } else {
            link.name_score * share.unwrap_or(1.0).clamp(0.5, 1.0)
        };
        graph.relations.push(OntologyRelation {
            from: from.table.clone(),
            from_columns: link.from_columns.clone(),
            to: to.table.clone(),
            to_columns: link.to_columns.clone(),
            cardinality: if !link.unique {
                Cardinality::ManyToMany
            } else if from.primary_key == link.from_columns {
                Cardinality::OneToOne
            } else {
                Cardinality::ManyToOne
            },
            inference: Inference {
                confidence: unit(confidence),
                declared: link.declared,
                evidence,
            },
        });
    }
    graph
}

// ---------------------------------------------------------------- the file, written

#[derive(Serialize)]
struct Written<'g> {
    version: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    embargo_days: Option<u64>,
    tables: Vec<WrittenTable<'g>>,
    relations: Vec<WrittenRelation<'g>>,
}

#[derive(Default, Serialize)]
struct WrittenTable<'g> {
    name: String,
    class: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    column: Option<&'g str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    parent: Option<String>,
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    columns: &'g [String],
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    parent_columns: &'g [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<&'g str>,
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    primary_key: &'g [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    event_time: Option<&'g str>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    withheld: Vec<&'g str>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    additive: Vec<&'g str>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    intensive: Vec<&'g str>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    binary: Vec<&'g str>,
}

#[derive(Serialize)]
struct WrittenRelation<'g> {
    from: String,
    columns: &'g [String],
    to: String,
    to_columns: &'g [String],
}

/// The inferred ontology in the format that [`Overrides::parse`] reads. For the operator: it
/// names withheld columns.
pub(crate) fn to_yaml(
    catalog: &localrsi_types::data::SchemaCatalog,
    split: &VaultSplitSpec,
    graph: &OntologyGraph,
) -> Result<String, DataError> {
    let mut tables = Vec::new();
    for table in &catalog.tables {
        let reference = &table.table;
        let mut entries = split.tables.iter();
        let class = entries.find(|entry| entry.table == *reference);
        let entity = graph
            .entities
            .iter()
            .find(|entity| entity.table == *reference);
        let measures = |kind: MeasureKind| {
            let measures = graph.measures.iter();
            measures
                .filter(|measure| measure.table == *reference && measure.kind == kind)
                .map(|measure| measure.column.as_str())
                .collect::<Vec<_>>()
        };
        let withheld = table
            .columns
            .iter()
            .filter(|c| c.access == ColumnAccess::Withheld);
        let mut written = WrittenTable {
            name: reference.to_string(),
            class: "hidden",
            primary_key: &table.primary_key,
            event_time: entity.and_then(|entity| entity.event_time.as_deref()),
            withheld: withheld.map(|column| column.name.as_str()).collect(),
            additive: measures(MeasureKind::Additive),
            intensive: measures(MeasureKind::Intensive),
            binary: measures(MeasureKind::Binary),
            ..WrittenTable::default()
        };
        match class.map(|entry| &entry.class) {
            None => {}
            Some(TableClass::Temporal { column }) => {
                (written.class, written.column) = ("temporal", Some(column.as_str()));
            }
            Some(TableClass::Entity { column }) => {
                (written.class, written.column) = ("entity", Some(column.as_str()));
            }
            Some(TableClass::Static { reason }) => {
                (written.class, written.reason) = ("static", Some(reason.as_str()));
            }
            Some(TableClass::Inherits {
                columns,
                parent,
                parent_columns,
            }) => {
                written.class = "inherits";
                written.parent = Some(parent.to_string());
                (written.columns, written.parent_columns) = (columns, parent_columns);
            }
        }
        tables.push(written);
    }
    let embargo = match split.rule {
        localrsi_types::data::SplitRule::Temporal { embargo_ms, .. } if embargo_ms > 0 => {
            Some(embargo_ms / DAY_MS)
        }
        _ => None,
    };
    let relations = graph.relations.iter().map(|relation| WrittenRelation {
        from: relation.from.to_string(),
        columns: &relation.from_columns,
        to: relation.to.to_string(),
        to_columns: &relation.to_columns,
    });
    let document = Written {
        version: 1,
        embargo_days: embargo,
        tables,
        relations: relations.collect(),
    };
    serde_saphyr::to_string(&document).map_err(|_| connect("the ontology cannot be written"))
}

// ---------------------------------------------------------------- neighborhoods

/// Tables that belong together, for one island of the swarm.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Neighborhood {
    /// Most connected table of the group.
    pub center: TableRef,
    /// Sorted. Includes `center`.
    pub tables: Vec<TableRef>,
}

/// Groups the visible tables along the join graph. Each table is in exactly one group, and a
/// group has at most `max_tables` tables. The result depends on nothing but the arguments.
///
/// Starting with the most connected table, a group takes its neighbors, then theirs, until it is
/// full. Reference tables that many groups need appear in one of them only;
/// [`pack_schema`] adds the direct neighbors of a group again.
#[must_use]
pub fn neighborhoods(
    visible: &VisibleSchema,
    graph: &OntologyGraph,
    max_tables: usize,
) -> Vec<Neighborhood> {
    let mut edges = visible
        .tables
        .iter()
        .map(|table| (table.table.clone(), BTreeSet::new()))
        .collect::<BTreeMap<_, BTreeSet<TableRef>>>();
    for relation in &graph.relations {
        if relation.from == relation.to {
            continue;
        }
        for (a, b) in [
            (&relation.from, &relation.to),
            (&relation.to, &relation.from),
        ] {
            if edges.contains_key(b)
                && let Some(near) = edges.get_mut(a)
            {
                near.insert(b.clone());
            }
        }
    }
    let mut order = edges.keys().cloned().collect::<Vec<_>>();
    order.sort_by_key(|table| (std::cmp::Reverse(edges[table].len()), table.clone()));
    let mut free = edges.keys().cloned().collect::<BTreeSet<_>>();
    let mut groups = Vec::new();
    for center in order {
        if !free.remove(&center) {
            continue;
        }
        let mut members = vec![center.clone()];
        let mut at = 0;
        while at < members.len() && members.len() < max_tables.max(1) {
            for near in &edges[&members[at]] {
                if members.len() < max_tables.max(1) && free.remove(near) {
                    members.push(near.clone());
                }
            }
            at += 1;
        }
        members.sort();
        groups.push(Neighborhood {
            center,
            tables: members,
        });
    }
    groups
}

/// Bytes per token, on the safe side for identifiers.
const BYTES_PER_TOKEN: usize = 3;

fn type_text(logical_type: &LogicalType) -> &str {
    match logical_type {
        LogicalType::Bool => "bool",
        LogicalType::Int => "int",
        LogicalType::Float => "float",
        LogicalType::Decimal { .. } => "decimal",
        LogicalType::Text => "text",
        LogicalType::Bytes => "bytes",
        LogicalType::Uuid => "uuid",
        LogicalType::Date => "date",
        LogicalType::Timestamp { .. } => "timestamp",
        LogicalType::Json => "json",
        LogicalType::Other { name } => name,
    }
}

fn describe(table: &VisibleTable, graph: &OntologyGraph, full: bool) -> String {
    // Writing to a `String` cannot fail.
    let mut text = format!("{} ({} rows)", table.table, table.discovery_rows);
    if full {
        for column in &table.columns {
            let _ = write!(
                text,
                "\n  {} {}",
                column.name,
                type_text(&column.logical_type)
            );
            if table.primary_key == [column.name.clone()] {
                text.push_str(" key");
            }
            if let Some(share) = column.null_fraction.filter(|share| share.get() >= 0.01) {
                let _ = write!(text, " {:.0}%null", share.get() * 100.0);
            }
            if let Some(distinct) = column.distinct_estimate {
                let _ = write!(text, " {distinct}distinct");
            }
        }
        for relation in graph.relations.iter().filter(|r| r.from == table.table) {
            let _ = write!(
                text,
                "\n  ({}) -> {}({})",
                relation.from_columns.join(", "),
                relation.to,
                relation.to_columns.join(", ")
            );
        }
    }
    text.push('\n');
    text
}

/// Schema text for a prompt, at most `max_tokens` (FR-014).
///
/// Tables of `focus` come first and in full, then their direct neighbors, then the names of the
/// others while there is room. `None` if the tables of `focus` alone do not fit: a prompt that
/// lacks a table of its own island would be wrong, not short.
#[must_use]
pub fn pack_schema(
    visible: &VisibleSchema,
    graph: &OntologyGraph,
    focus: &[TableRef],
    max_tokens: usize,
) -> Option<Redacted<String>> {
    let budget = max_tokens.saturating_mul(BYTES_PER_TOKEN);
    let mut text = String::new();
    let mut done = BTreeSet::new();
    let (mut inside, rest) = visible
        .tables
        .iter()
        .partition::<Vec<_>, _>(|table| focus.contains(&table.table));
    inside.sort_by(|a, b| a.table.cmp(&b.table));
    for table in inside {
        text.push_str(&describe(table, graph, true));
        done.insert(&table.table);
    }
    if text.len() > budget {
        return None;
    }
    let near = |table: &TableRef| {
        graph.relations.iter().any(|relation| {
            (relation.from == *table && focus.contains(&relation.to))
                || (relation.to == *table && focus.contains(&relation.from))
        })
    };
    for (full, wanted) in [(true, true), (false, false)] {
        for table in &rest {
            if (wanted && !near(&table.table)) || done.contains(&table.table) {
                continue;
            }
            let entry = describe(table, graph, full);
            if text.len() + entry.len() <= budget {
                text.push_str(&entry);
                done.insert(&table.table);
            }
        }
    }
    // Names come from files and databases.
    Some(Redacted::text(&ByteRedactor, &text))
}

#[cfg(test)]
mod tests {
    use localrsi_types::data::{ColumnSchema, SqlDialect, VisibleColumn};

    use super::*;

    fn table_ref(name: &str) -> TableRef {
        TableRef {
            schema: None,
            name: name.to_owned(),
        }
    }

    fn tables() -> Vec<TableSchema> {
        let column = |name: &str, logical_type| ColumnSchema {
            name: name.to_owned(),
            logical_type,
            nullable: true,
            access: ColumnAccess::Clear,
            null_fraction: None,
            distinct_estimate: None,
        };
        let table = |name: &str, columns| TableSchema {
            table: table_ref(name),
            columns,
            primary_key: Vec::new(),
            row_estimate: 0,
        };
        vec![
            table("customers", vec![column("id", LogicalType::Int)]),
            table(
                "orders",
                vec![
                    column("id", LogicalType::Int),
                    column("customer_id", LogicalType::Int),
                    column("ts", LogicalType::Timestamp { utc: true }),
                    column("amount", LogicalType::Float),
                ],
            ),
        ]
    }

    #[test]
    fn a_reviewed_file_is_read() {
        let text = "\
version: 1
anchor: orders
embargo_days: 30
tables:
  - name: orders
    class: temporal
    column: ts
    primary_key: [id]
    withheld: [amount]
  - name: public.customers
    class: static
relations:
  - {from: orders, columns: [customer_id], to: customers, to_columns: [id]}
";
        let overrides = Overrides::parse(text, &tables()).unwrap();
        assert_eq!(overrides.embargo_ms, 30 * DAY_MS);
        assert_eq!(overrides.anchor, Some(table_ref("orders")));
        assert_eq!(overrides.placements.len(), 2);
        assert!(
            overrides
                .withheld
                .contains(&(table_ref("orders"), "amount".to_owned()))
        );
        assert_eq!(overrides.relations[0].to_columns, ["id"]);
    }

    #[test]
    fn mistakes_name_their_line() {
        for (text, line, word) in [
            ("version: 1\nanchor: order\n", 2, "order"),
            (
                "version: 1\ntables:\n  - name: orders\n    withheld:\n      - amout\n",
                5,
                "amout",
            ),
            (
                "version: 1\ntables:\n  - name: orders\n    clas: static\n",
                4,
                "field",
            ),
            (
                "version: 1\ntables:\n  - name: orders\n    class: entity\n",
                3,
                "column",
            ),
            ("version: 1\ntables: [\n", 0, "YAML"),
        ] {
            let error = Overrides::parse(text, &tables()).unwrap_err().to_string();
            assert!(error.contains(word), "{error}");
            assert!(
                line == 0 || error.contains(&format!("line {line}")),
                "{error}"
            );
        }
        assert!(Overrides::parse("version: 2", &tables()).is_err());
    }

    fn star(tables: usize) -> (VisibleSchema, OntologyGraph) {
        let name = |at: usize| table_ref(&format!("t{at:03}"));
        let visible = VisibleSchema {
            dialect: SqlDialect::DataFusion,
            tables: (0..tables)
                .map(|at| VisibleTable {
                    table: name(at),
                    columns: vec![VisibleColumn {
                        name: "id".to_owned(),
                        logical_type: LogicalType::Int,
                        nullable: false,
                        null_fraction: None,
                        distinct_estimate: Some(9),
                    }],
                    primary_key: vec!["id".to_owned()],
                    discovery_rows: 9,
                })
                .collect(),
        };
        // `t000 <- t001..t009`, `t010 <- t011..t019` and so on.
        let relations = (0..tables)
            .filter(|at| at % 10 != 0)
            .map(|at| OntologyRelation {
                from: name(at),
                from_columns: vec!["id".to_owned()],
                to: name(at - at % 10),
                to_columns: vec!["id".to_owned()],
                cardinality: Cardinality::OneToOne,
                inference: Inference {
                    confidence: UnitF64::ONE,
                    declared: true,
                    evidence: Vec::new(),
                },
            });
        let graph = OntologyGraph {
            schema_version: 1,
            catalog_fingerprint: localrsi_types::id::ContentHash([0; 32]),
            entities: Vec::new(),
            relations: relations.collect(),
            measures: Vec::new(),
        };
        (visible, graph)
    }

    #[test]
    fn every_table_is_in_one_neighborhood() {
        let (visible, graph) = star(40);
        let groups = neighborhoods(&visible, &graph, 10);
        assert_eq!(groups.len(), 4);
        assert_eq!(groups[1].center, table_ref("t010"));
        assert_eq!(groups[1].tables[9], table_ref("t019"));
        for size in [1, 3, 7] {
            let groups = neighborhoods(&visible, &graph, size);
            let mut all = groups
                .iter()
                .flat_map(|group| &group.tables)
                .collect::<Vec<_>>();
            assert!(groups.iter().all(|group| group.tables.len() <= size));
            all.sort();
            all.dedup();
            assert_eq!(all.len(), 40);
        }
    }

    #[test]
    fn fr_014_a_packed_schema_fits_and_has_every_focus_table() {
        let (visible, graph) = star(300);
        let focus = &neighborhoods(&visible, &graph, 10)[3].tables;
        let text = pack_schema(&visible, &graph, focus, 6_000).unwrap();
        assert!(text.get().len() <= 6_000 * BYTES_PER_TOKEN);
        assert!(focus.iter().all(|table| text.get().contains(&table.name)));
        assert_eq!(pack_schema(&visible, &graph, focus, 6_000), Some(text));
        assert!(pack_schema(&visible, &graph, focus, 20).is_none());
    }
}
