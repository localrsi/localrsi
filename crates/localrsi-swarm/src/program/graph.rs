//! What a program is allowed to look like, checked before anything of it runs.

use std::collections::{BTreeMap, BTreeSet};

use localrsi_types::{
    error::{ProgramError, SwarmError},
    id::{ContentHash, HypothesisId, ProgramId},
    program::{CompiledProgram, NodeOp, ProgramBody, ProgramNode},
    schema,
};

use crate::store::sqlite::backend;

const MAX_NODES: usize = 256;
/// Record of a `stat` node.
pub(super) const STAT_FIELDS: [&str; 6] =
    ["statistic", "p_value", "effect", "ci_low", "ci_high", "n"];
/// Record of a `linear` node.
pub(super) const LINEAR_FIELD: &str = "value";

pub(super) fn invalid(reason: impl Into<String>) -> SwarmError {
    SwarmError::Config {
        reason: reason.into(),
    }
}

pub(super) fn program_id(
    hypothesis: HypothesisId,
    body: &ProgramBody,
) -> Result<ProgramId, SwarmError> {
    let body = ContentHash::of_json("localrsi.program_body.v1", body).map_err(backend)?;
    Ok(ProgramId::derive(&[&hypothesis.0, &body.0]))
}

fn input(node: &ProgramNode) -> Option<&str> {
    match &node.op {
        NodeOp::Sql { .. } => None,
        NodeOp::Transform { input, .. }
        | NodeOp::Stat { input, .. }
        | NodeOp::Linear { input, .. }
        | NodeOp::Rule { input, .. } => Some(input),
    }
}

const fn is_table(node: &ProgramNode) -> bool {
    matches!(node.op, NodeOp::Sql { .. } | NodeOp::Transform { .. })
}

/// `None` for nodes without a record.
fn has_field(node: &ProgramNode, field: &str) -> Option<bool> {
    match node.op {
        NodeOp::Stat { .. } => Some(STAT_FIELDS.contains(&field)),
        NodeOp::Linear { .. } => Some(field == LINEAR_FIELD),
        _ => None,
    }
}

/// Version, identity and shape. Returns the order of execution: topological, ties by ID.
pub(super) fn check(program: &CompiledProgram) -> Result<Vec<usize>, SwarmError> {
    schema::check(
        "compiled_program",
        program.schema_version,
        schema::COMPILED_PROGRAM,
    )
    .map_err(ProgramError::from)?;
    if program_id(program.hypothesis_id, &program.body)? != program.program_id {
        return Err(ProgramError::HashMismatch.into());
    }
    check_body(&program.body)
}

pub(super) fn check_body(body: &ProgramBody) -> Result<Vec<usize>, SwarmError> {
    let nodes = &body.nodes;
    if nodes.is_empty() || nodes.len() > MAX_NODES {
        return Err(invalid(format!("a program has 1 to {MAX_NODES} nodes")));
    }
    let mut places = BTreeMap::new();
    for (place, node) in nodes.iter().enumerate() {
        if places.insert(node.id.as_str(), place).is_some() {
            return Err(invalid(format!("two nodes are called `{}`", node.id)));
        }
    }
    let order = sorted(nodes, &places)?;
    for node in nodes {
        // Every input is known by now.
        let Some(from) = input(node)
            .and_then(|name| places.get(name))
            .map(|place| &nodes[*place])
        else {
            continue;
        };
        let fits = match &node.op {
            NodeOp::Rule { all, .. } => {
                if let Some(odd) = all
                    .iter()
                    .find(|one| has_field(from, &one.field) == Some(false))
                {
                    return Err(invalid(format!(
                        "node `{}` compares the unknown field `{}`",
                        node.id, odd.field
                    )));
                }
                has_field(from, "").is_some()
            }
            _ => is_table(from),
        };
        if !fits {
            return Err(invalid(format!(
                "node `{}` cannot read the output of `{}`",
                node.id, from.id
            )));
        }
    }
    check_drift(body, &places)?;
    check_prediction(body, &places)?;
    Ok(order)
}

/// Kahn's algorithm. A node has at most one input, which keeps it short.
fn sorted(nodes: &[ProgramNode], places: &BTreeMap<&str, usize>) -> Result<Vec<usize>, SwarmError> {
    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
    let mut ready = BTreeSet::new();
    for (place, node) in nodes.iter().enumerate() {
        match input(node) {
            None => {
                ready.insert((node.id.as_str(), place));
            }
            Some(name) => match places.get(name) {
                Some(from) => readers[*from].push(place),
                None => {
                    return Err(ProgramError::UnknownInput {
                        node: node.id.clone(),
                        input: name.to_owned(),
                    }
                    .into());
                }
            },
        }
    }
    let mut order = Vec::with_capacity(nodes.len());
    while let Some((_, place)) = ready.pop_first() {
        order.push(place);
        ready.extend(
            readers[place]
                .iter()
                .map(|reader| (nodes[*reader].id.as_str(), *reader)),
        );
    }
    if order.len() == nodes.len() {
        return Ok(order);
    }
    // Every node left over reads, sooner or later, from the cycle.
    let done: BTreeSet<usize> = order.into_iter().collect();
    let before = |place: usize| {
        input(&nodes[place])
            .and_then(|name| places.get(name))
            .copied()
            .unwrap_or(place)
    };
    let mut place = (0..nodes.len())
        .find(|place| !done.contains(place))
        .unwrap_or(0);
    for _ in 0..nodes.len() {
        place = before(place);
    }
    let (start, mut least) = (place, nodes[place].id.as_str());
    while before(place) != start {
        place = before(place);
        least = least.min(nodes[place].id.as_str());
    }
    Err(ProgramError::Cycle {
        node: least.to_owned(),
    }
    .into())
}

fn check_drift(body: &ProgramBody, places: &BTreeMap<&str, usize>) -> Result<(), SwarmError> {
    for guard in &body.drift {
        let named = |problem: &str| {
            invalid(format!(
                "the drift guard on `{}.{}` {problem}",
                guard.node, guard.column
            ))
        };
        if !places
            .get(guard.node.as_str())
            .is_some_and(|place| is_table(&body.nodes[*place]))
        {
            return Err(named("names no table"));
        }
        if guard.reference.len() != guard.edges.len() + 1 {
            return Err(named("needs one share more than edges"));
        }
        if guard
            .edges
            .windows(2)
            .any(|pair| pair[0].get() >= pair[1].get())
        {
            return Err(named("needs ascending edges"));
        }
        if guard.max_psi.get() < 0.0 {
            return Err(named("has a negative threshold"));
        }
    }
    Ok(())
}

fn check_prediction(body: &ProgramBody, places: &BTreeMap<&str, usize>) -> Result<(), SwarmError> {
    let Some(spec) = &body.prediction else {
        return Ok(());
    };
    let source = places
        .get(spec.node.as_str())
        .map(|place| &body.nodes[*place]);
    let problem = if source.and_then(|node| has_field(node, &spec.field)) != Some(true) {
        "reads a field that no node has"
    } else if !(1..=i64::MAX as u64 / 4).contains(&spec.horizon_ms) {
        "needs a horizon after its start"
    } else if spec.half_width.get() < 0.0 {
        "has a negative width"
    } else if spec.window == 0 {
        "needs a window of at least 1"
    } else {
        return Ok(());
    };
    Err(invalid(format!(
        "the prediction `{}` {problem}",
        spec.target
    )))
}
