//! Partitioning the ontology into islands (spec `08`, section 4.1).

use std::collections::BTreeSet;

use localrsi_types::data::{OntologyGraph, TableRef, VisibleSchema};
use serde::{Deserialize, Serialize};

use crate::core::{
    event::{FAMILIES, millionths},
    rng::Stream,
};

pub(crate) const MAX_ISLANDS: usize = 16;
/// Neighborhoods of the archive's first axis.
pub(crate) const MAX_CLUSTERS: u16 = 64;
/// A name that did not fit into the name table.
pub(crate) const UNNAMED: u16 = u16::MAX;
/// Stands for "number of rows" where a table has no measure.
pub(crate) const ROW_COUNT: &str = "*";
const NAME_BYTES: usize = 512 * 1024;

/// Where a Scout starts: a table, a measure and an analysis family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub(crate) struct Focus {
    pub(crate) entity: u16,
    pub(crate) measure: u16,
    pub(crate) family: u8,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct TableNode {
    pub(crate) name: u16,
    pub(crate) cluster: u8,
    pub(crate) hub: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub(crate) struct IslandSpace {
    /// Indexes into [`SearchSpace::tables`], sorted. A home table is explored here.
    pub(crate) home: Vec<u16>,
    /// Shown for joins only, without measures.
    pub(crate) nearby: Vec<u16>,
    /// Every combination of the home tables in one seeded order (CP-40).
    pub(crate) foci: Vec<Focus>,
}

/// A pure function of the schema, the ontology, the island count and the seed. It is part of the
/// run header, so a replay needs no database.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub(crate) struct SearchSpace {
    /// Sorted, so an index compares like the name it stands for.
    pub(crate) names: Vec<String>,
    /// Sorted by `TableRef`.
    pub(crate) tables: Vec<TableNode>,
    pub(crate) islands: Vec<IslandSpace>,
}

impl SearchSpace {
    pub(crate) fn name(&self, index: u16) -> &str {
        self.names
            .get(usize::from(index))
            .map_or("?", String::as_str)
    }

    pub(crate) fn intern(&self, name: &str) -> u16 {
        let found = self
            .names
            .binary_search_by(|known| known.as_str().cmp(name));
        found
            .ok()
            .and_then(|index| u16::try_from(index).ok())
            .unwrap_or(UNNAMED)
    }

    /// The archive's neighborhood of a table name.
    pub(crate) fn cluster(&self, entity: u16) -> u8 {
        let table = self.tables.iter().find(|table| table.name == entity);
        table.map_or(0, |table| table.cluster)
    }

    /// Coarse areas that exist at all: neighborhoods times families (CP-57).
    pub(crate) fn areas(&self) -> u32 {
        let clusters: BTreeSet<u8> = self.tables.iter().map(|table| table.cluster).collect();
        clusters.len() as u32 * u32::from(FAMILIES)
    }
}

/// Default 8, at most 16, and at most one island per 8 trajectories.
#[must_use]
pub(crate) fn island_count(wanted: u32, trajectories: u32) -> u8 {
    let limit = (trajectories / 8).clamp(1, MAX_ISLANDS as u32);
    wanted.clamp(1, limit) as u8
}

pub(crate) fn partition(
    schema: &VisibleSchema,
    ontology: &OntologyGraph,
    islands: u8,
    seed: u64,
) -> SearchSpace {
    let mut refs: Vec<&TableRef> = schema.tables.iter().map(|table| &table.table).collect();
    refs.sort();
    refs.dedup();
    refs.truncate(usize::from(u16::MAX));
    let names = name_table(schema, &refs);
    let index = |table: &TableRef| refs.binary_search(&table).ok();
    let mut measures: Vec<BTreeSet<&str>> = vec![BTreeSet::new(); refs.len()];
    for measure in &ontology.measures {
        if let Some(table) = index(&measure.table) {
            measures[table].insert(&measure.column);
        }
    }
    let mut edges: Vec<Edge> = Vec::new();
    for relation in &ontology.relations {
        if let (Some(from), Some(to)) = (index(&relation.from), index(&relation.to))
            && from != to
        {
            edges.push((
                millionths(relation.inference.confidence),
                from.min(to),
                from.max(to),
            ));
        }
    }
    edges.sort_by(|a, b| b.0.cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
    edges.dedup_by_key(|edge| (edge.1, edge.2));

    let mut degree = vec![0usize; refs.len()];
    for (_, from, to) in &edges {
        degree[*from] += 1;
        degree[*to] += 1;
    }
    let hub_degree = 8.max(2 * refs.len().isqrt());
    let hubs: Vec<bool> = degree.iter().map(|degree| *degree > hub_degree).collect();
    let weight: Vec<usize> = measures.iter().map(|measures| 1 + measures.len()).collect();

    let clusters = cluster(&edges, &hubs, &weight, usize::from(islands));
    let mut space = SearchSpace {
        tables: refs
            .iter()
            .enumerate()
            .map(|(table, name)| TableNode {
                name: names
                    .binary_search(&name.to_string())
                    .map_or(UNNAMED, |index| index as u16),
                cluster: (clusters.of[table] as u16 % MAX_CLUSTERS) as u8,
                hub: hubs[table],
            })
            .collect(),
        names,
        islands: Vec::new(),
    };
    let mut plans = assign(&clusters, &hubs, &weight, &edges, usize::from(islands));
    for plan in &mut plans {
        plan.units = plan
            .home
            .iter()
            .flat_map(|table| units(*table, &measures))
            .collect();
    }
    fill_empty(&mut plans);
    for (island, plan) in plans.into_iter().enumerate() {
        space
            .islands
            .push(finish(&space, plan, &edges, seed, island));
    }
    space
}

/// `(confidence in millionths, table, table)`.
type Edge = (u32, usize, usize);

fn name_table(schema: &VisibleSchema, refs: &[&TableRef]) -> Vec<String> {
    let mut names: BTreeSet<String> = BTreeSet::from([ROW_COUNT.to_owned()]);
    let mut bytes = 0;
    let tables = refs.iter().map(ToString::to_string);
    let columns = schema.tables.iter().flat_map(|table| &table.columns);
    for name in tables.chain(columns.map(|column| column.name.clone())) {
        bytes += name.len() + size_of::<String>();
        if bytes > NAME_BYTES || names.len() >= usize::from(UNNAMED) {
            break;
        }
        names.insert(name);
    }
    names.into_iter().collect()
}

struct Clusters {
    /// Cluster of each table. Hubs come last, each on its own.
    of: Vec<usize>,
    members: Vec<Vec<usize>>,
}

/// Steps 1 to 3: union-find over the edges without a hub, up to a weight cap.
fn cluster(edges: &[Edge], hubs: &[bool], weight: &[usize], islands: usize) -> Clusters {
    fn root(parent: &mut [usize], mut node: usize) -> usize {
        while parent[node] != node {
            parent[node] = parent[parent[node]];
            node = parent[node];
        }
        node
    }
    let total: usize = weight
        .iter()
        .zip(hubs)
        .filter(|(_, hub)| !**hub)
        .map(|(w, _)| w)
        .sum();
    let cap = (5 * total).div_ceil(4 * islands);
    let mut parent: Vec<usize> = (0..weight.len()).collect();
    let mut sum = weight.to_vec();
    for (_, from, to) in edges {
        if hubs[*from] || hubs[*to] {
            continue;
        }
        let (a, b) = (root(&mut parent, *from), root(&mut parent, *to));
        if a != b && sum[a] + sum[b] <= cap {
            // The smaller index stays the root, so the result does not depend on edge direction.
            let (keep, drop) = (a.min(b), a.max(b));
            parent[drop] = keep;
            sum[keep] += sum[drop];
        }
    }
    let mut members: Vec<Vec<usize>> = Vec::new();
    let mut slot = vec![usize::MAX; weight.len()];
    for table in (0..weight.len()).filter(|table| !hubs[*table]) {
        let root = root(&mut parent, table);
        if slot[root] == usize::MAX {
            slot[root] = members.len();
            members.push(Vec::new());
        }
        members[slot[root]].push(table);
    }
    let load = |members: &[usize]| members.iter().map(|table| weight[*table]).sum::<usize>();
    members.sort_by(|a, b| load(b).cmp(&load(a)).then(a[0].cmp(&b[0])));
    members.extend(
        (0..weight.len())
            .filter(|table| hubs[*table])
            .map(|hub| vec![hub]),
    );
    let mut of = vec![0; weight.len()];
    for (index, tables) in members.iter().enumerate() {
        for table in tables {
            of[*table] = index;
        }
    }
    Clusters { of, members }
}

#[derive(Default)]
struct Plan {
    home: Vec<usize>,
    /// `(table, measure)`, sorted.
    units: Vec<(usize, String)>,
    /// First and last family, half open.
    families: (u8, u8),
    load: usize,
}

/// Steps 4 and 6.
fn assign(
    clusters: &Clusters,
    hubs: &[bool],
    weight: &[usize],
    edges: &[Edge],
    islands: usize,
) -> Vec<Plan> {
    let mut plans: Vec<Plan> = (0..islands)
        .map(|_| Plan {
            families: (0, FAMILIES),
            ..Plan::default()
        })
        .collect();
    let lightest = |plans: &[Plan], among: &dyn Fn(usize) -> bool| {
        let candidates = (0..plans.len()).filter(|island| among(*island));
        candidates
            .min_by_key(|island| (plans[*island].load, *island))
            .unwrap_or(0)
    };
    for tables in clusters.members.iter().filter(|tables| !hubs[tables[0]]) {
        let island = lightest(&plans, &|_| true);
        plans[island].load += tables.iter().map(|table| weight[*table]).sum::<usize>();
        plans[island].home.extend(tables);
    }
    for hub in (0..hubs.len()).filter(|table| hubs[*table]) {
        let related = |island: usize| {
            edges.iter().any(|(_, from, to)| {
                (*from == hub && plans[island].home.contains(to))
                    || (*to == hub && plans[island].home.contains(from))
            })
        };
        let any = (0..islands).any(related);
        let island = lightest(&plans, &|island| !any || related(island));
        plans[island].load += weight[hub];
        plans[island].home.push(hub);
    }
    plans
}

fn units(table: usize, measures: &[BTreeSet<&str>]) -> Vec<(usize, String)> {
    if measures[table].is_empty() {
        return vec![(table, ROW_COUNT.to_owned())];
    }
    measures[table]
        .iter()
        .map(|measure| (table, (*measure).to_owned()))
        .collect()
}

/// Step 5: an empty island takes half of the heaviest one: half its measures, else half its
/// analysis families, else a copy.
fn fill_empty(plans: &mut [Plan]) {
    for plan in plans.iter_mut() {
        plan.home.sort_unstable();
        plan.units.sort();
    }
    while let Some(empty) = plans.iter().position(|plan| plan.units.is_empty()) {
        let size = |plan: &Plan| plan.units.len() * usize::from(plan.families.1 - plan.families.0);
        let heaviest =
            (0..plans.len()).max_by_key(|island| (size(&plans[*island]), usize::MAX - island));
        let Some(source) = heaviest.filter(|island| size(&plans[*island]) > 0) else {
            // No table at all. The run ends without a hypothesis.
            return;
        };
        let (units, families) = (plans[source].units.clone(), plans[source].families);
        let (mut kept, mut given) = (units.clone(), units.clone());
        let (mut own, mut other) = (families, families);
        if units.len() > 1 {
            given = kept.split_off(units.len() / 2);
        } else if families.1 - families.0 > 1 {
            let middle = families.0 + (families.1 - families.0) / 2;
            (own, other) = ((families.0, middle), (middle, families.1));
        } else {
            // One combination is left. Both islands explore it.
            plans[empty] = Plan {
                home: plans[source].home.clone(),
                units,
                families,
                load: 0,
            };
            continue;
        }
        for (island, units, families) in [(source, kept, own), (empty, given, other)] {
            let home: BTreeSet<usize> = units.iter().map(|(table, _)| *table).collect();
            plans[island] = Plan {
                home: home.into_iter().collect(),
                units,
                families,
                load: 0,
            };
        }
    }
}

fn finish(
    space: &SearchSpace,
    plan: Plan,
    edges: &[Edge],
    seed: u64,
    island: usize,
) -> IslandSpace {
    let nearby: BTreeSet<usize> = edges
        .iter()
        .flat_map(|(_, from, to)| [(*from, *to), (*to, *from)])
        .filter(|(home, other)| plan.home.contains(home) && !plan.home.contains(other))
        .map(|(_, other)| other)
        .collect();
    let mut foci: Vec<Focus> = plan
        .units
        .iter()
        .flat_map(|(table, measure)| {
            let entity = space.tables[*table].name;
            let measure = space.intern(measure);
            (plan.families.0..plan.families.1).map(move |family| Focus {
                entity,
                measure,
                family,
            })
        })
        .collect();
    foci.sort_unstable();
    foci.dedup();
    Stream::new(seed, "foci", 0, island as u64).shuffle(&mut foci);
    let small = |tables: Vec<usize>| tables.into_iter().map(|table| table as u16).collect();
    IslandSpace {
        home: small(plan.home),
        nearby: small(nearby.into_iter().collect()),
        foci,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use localrsi_types::{data::*, id::ContentHash, num::UnitF64, schema};
    use proptest::prelude::*;

    use super::*;

    fn inference(confidence: f64) -> Inference {
        Inference {
            confidence: UnitF64::new(confidence).unwrap(),
            declared: false,
            evidence: vec![],
        }
    }

    fn table(name: &str) -> TableRef {
        TableRef {
            schema: None,
            name: name.to_owned(),
        }
    }

    /// `tables` tables with `measures` measures each and the given relations.
    pub(crate) fn source(
        tables: usize,
        measures: usize,
        relations: &[(usize, usize, f64)],
    ) -> (VisibleSchema, OntologyGraph) {
        let name = |index: usize| format!("t{index:03}");
        let schema = VisibleSchema {
            dialect: SqlDialect::DataFusion,
            tables: (0..tables)
                .map(|index| VisibleTable {
                    table: table(&name(index)),
                    columns: (0..measures)
                        .map(|column| VisibleColumn {
                            name: format!("m{index:03}_{column}"),
                            logical_type: LogicalType::Float,
                            nullable: false,
                            null_fraction: None,
                            distinct_estimate: None,
                        })
                        .collect(),
                    primary_key: vec![],
                    discovery_rows: 1_000,
                })
                .collect(),
        };
        let graph = OntologyGraph {
            schema_version: schema::ONTOLOGY,
            catalog_fingerprint: ContentHash([0; 32]),
            entities: vec![],
            relations: relations
                .iter()
                .map(|(from, to, confidence)| OntologyRelation {
                    from: table(&name(*from)),
                    from_columns: vec!["id".to_owned()],
                    to: table(&name(*to)),
                    to_columns: vec!["id".to_owned()],
                    cardinality: Cardinality::ManyToOne,
                    inference: inference(*confidence),
                })
                .collect(),
            measures: (0..tables)
                .flat_map(|index| (0..measures).map(move |column| (index, column)))
                .map(|(index, column)| OntologyMeasure {
                    table: table(&name(index)),
                    column: format!("m{index:03}_{column}"),
                    kind: MeasureKind::Additive,
                    inference: inference(1.0),
                })
                .collect(),
        };
        (schema, graph)
    }

    #[test]
    fn fr_042_300_tables_all_assigned() {
        let chain: Vec<_> = (1..300).map(|index| (index, index / 3, 0.9)).collect();
        let (schema, graph) = source(300, 3, &chain);
        let started = std::time::Instant::now();
        let space = partition(&schema, &graph, 8, 7);
        assert!(started.elapsed().as_millis() < 500);
        let mut homes = [0; 300];
        for island in &space.islands {
            assert!(!island.foci.is_empty());
            for table in &island.home {
                homes[usize::from(*table)] += 1;
            }
        }
        assert!(homes.iter().all(|count| *count >= 1));
        let sizes: Vec<usize> = space
            .islands
            .iter()
            .map(|island| island.foci.len())
            .collect();
        let (low, high) = (sizes.iter().min().unwrap(), sizes.iter().max().unwrap());
        assert!(high <= &(low * 2), "balanced islands: {sizes:?}");
        assert_eq!(
            space,
            partition(&schema, &graph, 8, 7),
            "same input, same partition"
        );
        assert_ne!(
            space,
            partition(&schema, &graph, 8, 8),
            "the seed orders the foci"
        );
    }

    #[test]
    fn a_hub_does_not_glue_the_schema_together() {
        // A calendar that every other table refers to.
        let star: Vec<_> = (1..40).map(|index| (index, 0, 1.0)).collect();
        let (schema, graph) = source(40, 2, &star);
        let space = partition(&schema, &graph, 8, 1);
        assert!(space.tables[0].hub);
        assert_eq!(space.tables.iter().filter(|table| table.hub).count(), 1);
        assert_eq!(
            space
                .islands
                .iter()
                .filter(|island| island.home.contains(&0))
                .count(),
            1
        );
        for island in space
            .islands
            .iter()
            .filter(|island| !island.home.contains(&0))
        {
            assert_eq!(island.nearby, [0], "the hub can be joined everywhere");
        }
    }

    #[test]
    fn small_schemas_are_split_by_measure_then_family_then_shared() {
        let (schema, graph) = source(1, 1, &[]);
        let space = partition(&schema, &graph, 8, 3);
        assert_eq!(space.islands.len(), 8);
        let mut covered = BTreeSet::new();
        for island in &space.islands {
            assert_eq!(
                (island.home.as_slice(), island.foci.len()),
                (&[0u16][..], 1)
            );
            covered.extend(island.foci.iter().map(|focus| focus.family));
        }
        assert_eq!(covered.len(), 5, "every family is explored somewhere");
        let (schema, graph) = source(1, 0, &[]);
        let space = partition(&schema, &graph, 2, 3);
        assert_eq!(space.name(space.islands[0].foci[0].measure), ROW_COUNT);
        let (schema, graph) = source(0, 0, &[]);
        assert!(partition(&schema, &graph, 2, 3).islands[0].foci.is_empty());
    }

    #[test]
    fn island_count_has_a_floor_and_a_ceiling() {
        assert_eq!(island_count(8, 1_000), 8);
        assert_eq!(island_count(99, 1_000), 16);
        assert_eq!(island_count(8, 24), 3);
        assert_eq!(island_count(0, 1), 1);
    }

    proptest! {
        #[test]
        fn cp_40_foci_distinct(
            tables in 1usize..60,
            measures in 0usize..4,
            islands in 1u8..=16,
            edges in proptest::collection::vec((0usize..60, 0usize..60, 0.0f64..1.0), 0..120),
        ) {
            let edges: Vec<_> = edges.into_iter().filter(|(a, b, _)| *a < tables && *b < tables).collect();
            let (schema, graph) = source(tables, measures, &edges);
            let space = partition(&schema, &graph, islands, 5);
            prop_assert_eq!(space.islands.len(), usize::from(islands));
            let mut homes = BTreeSet::new();
            for island in &space.islands {
                let distinct: BTreeSet<Focus> = island.foci.iter().copied().collect();
                prop_assert_eq!(distinct.len(), island.foci.len());
                prop_assert!(!island.foci.is_empty());
                homes.extend(island.home.iter().copied());
                prop_assert!(island.nearby.iter().all(|table| !island.home.contains(table)));
            }
            prop_assert_eq!(homes.len(), tables);
        }
    }
}
