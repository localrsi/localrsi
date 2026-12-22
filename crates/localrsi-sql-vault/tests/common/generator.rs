//! Random queries over the allowed grammar (spec `04`, section 4.5). They read the tables of the
//! fixture in section 4.2. Shared by the unit tests and the latency test.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Type {
    Int,
    Number,
    Text,
    Time,
}

impl Type {
    const ALL: [Type; 4] = [Type::Int, Type::Number, Type::Text, Type::Time];

    fn sql(self) -> &'static str {
        match self {
            Type::Int => "bigint",
            Type::Number => "numeric",
            Type::Text => "text",
            Type::Time => "timestamptz",
        }
    }
}

type Columns = Vec<(String, Type)>;

const TABLES: [(&str, &[(&str, Type)]); 4] = [
    (
        "orders",
        &[
            ("id", Type::Int),
            ("customer_id", Type::Int),
            ("event_ts", Type::Time),
            ("amount", Type::Number),
            ("status", Type::Text),
        ],
    ),
    (
        "customers",
        &[
            ("customer_id", Type::Int),
            ("region", Type::Text),
            ("score", Type::Number),
        ],
    ),
    (
        "order_items",
        &[
            ("item_id", Type::Int),
            ("order_id", Type::Int),
            ("qty", Type::Int),
        ],
    ),
    ("regions", &[("region", Type::Text), ("label", Type::Text)]),
];

/// Starts a place where an expression of the type up to `>>` may stand. Replaced before use.
pub const HOLE: &str = "<<hole:";

/// SplitMix64. Queries depend only on the seed.
pub struct Generator {
    state: u64,
    names: u32,
}

impl Generator {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed,
            names: 0,
        }
    }

    pub fn below(&mut self, n: usize) -> usize {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % n as u64) as usize
    }

    fn chance(&mut self, percent: usize) -> bool {
        self.below(100) < percent
    }

    fn pick<'t>(&mut self, options: &[&'t str]) -> &'t str {
        options[self.below(options.len())]
    }

    fn name(&mut self, prefix: &str) -> String {
        self.names += 1;
        // Aliases sometimes collide with real tables in other letter case or in quotes.
        match self.below(6) {
            0 => format!("\"Orders {}\"", self.names),
            1 => format!("\"q\"\"{}\"", self.names),
            _ => format!("{prefix}{}", self.names),
        }
    }

    /// A query whose rows have one total order, so output can be compared.
    pub fn query(&mut self) -> String {
        let mut ctes: Vec<(String, Columns)> = Vec::new();
        let mut with = Vec::new();
        for _ in 0..self.below(3) {
            let (body, columns) = self.select(2, &ctes, &[]);
            // Shadowing a base table is the interesting case (VLT-10).
            let name = match self.below(3) {
                0 if ctes.iter().all(|(name, _)| name != "orders") => "orders".to_owned(),
                1 if ctes.iter().all(|(name, _)| name != "customers") => "customers".to_owned(),
                _ => self.name("w"),
            };
            with.push(format!("{name} AS ({body})"));
            ctes.push((name, columns));
        }
        let (mut body, columns) = self.select(3, &ctes, &[]);
        if self.chance(25) {
            let operator = self.pick(&["UNION", "UNION ALL", "EXCEPT", "INTERSECT"]);
            let other = self.projection_like(&columns, &ctes);
            body = format!("{body} {operator} {other}");
        }
        let order = (1..=columns.len()).map(|n| format!("{n} NULLS LAST"));
        let order = order.collect::<Vec<_>>().join(", ");
        let with = if with.is_empty() {
            String::new()
        } else {
            format!("WITH {} ", with.join(", "))
        };
        let limit = if self.chance(30) {
            format!(" LIMIT {}", 1 + self.below(20))
        } else {
            String::new()
        };
        format!("{with}{body} ORDER BY {order}{limit}")
    }

    fn projection_like(&mut self, columns: &Columns, ctes: &[(String, Columns)]) -> String {
        let (from, scope) = self.from(1, ctes);
        let items = columns
            .iter()
            .map(|(_, data_type)| self.expr(*data_type, 1, &scope, ctes))
            .collect::<Vec<_>>();
        format!("SELECT {} FROM {from}", items.join(", "))
    }

    fn relation(
        &mut self,
        depth: usize,
        ctes: &[(String, Columns)],
        outer: &[(String, Type)],
    ) -> (String, Columns) {
        if depth > 0 && self.chance(25) {
            let (body, columns) = self.select(depth - 1, ctes, outer);
            let alias = self.name("d");
            return (format!("({body}) AS {alias}"), qualify(&alias, &columns));
        }
        let from_cte = !ctes.is_empty() && self.chance(40);
        let (name, columns) = if from_cte {
            let at = self.below(ctes.len());
            ctes[at].clone()
        } else {
            let (table, columns) = TABLES[self.below(TABLES.len())];
            let hidden = ctes.iter().any(|(name, _)| name == table);
            let spelled = match self.below(4) {
                _ if hidden => format!("public.{table}"),
                0 => format!("PUBLIC.{table}"),
                1 => table.to_uppercase(),
                2 => format!("\"{table}\""),
                _ => table.to_owned(),
            };
            let columns = columns.iter().map(|(name, t)| ((*name).to_owned(), *t));
            (spelled, columns.collect())
        };
        let alias = self.name("a");
        (format!("{name} AS {alias}"), qualify(&alias, &columns))
    }

    fn from(&mut self, depth: usize, ctes: &[(String, Columns)]) -> (String, Columns) {
        let (mut from, mut scope) = self.relation(depth, ctes, &[]);
        for _ in 0..self.below(3).min(depth) {
            if self.chance(15) {
                let (body, columns) = self.select(0, ctes, &scope);
                let alias = self.name("l");
                let order = (1..=columns.len()).map(|n| n.to_string());
                let order = order.collect::<Vec<_>>().join(", ");
                from = format!(
                    "{from} CROSS JOIN LATERAL ({body} ORDER BY {order} LIMIT 2) AS {alias}"
                );
                scope.extend(qualify(&alias, &columns));
                continue;
            }
            let (right, columns) = self.relation(depth - 1, ctes, &[]);
            let keys = |columns: &Columns| {
                let ints = columns.iter().filter(|(_, t)| *t == Type::Int);
                ints.map(|(name, _)| name.clone()).collect::<Vec<_>>()
            };
            let (left_keys, right_keys) = (keys(&scope), keys(&columns));
            scope.extend(columns);
            let join = self.pick(&["JOIN", "LEFT JOIN", "RIGHT JOIN", "FULL JOIN"]);
            if left_keys.is_empty() || right_keys.is_empty() {
                from = format!("{from} CROSS JOIN {right}");
            } else {
                let left = &left_keys[self.below(left_keys.len())];
                let right_key = &right_keys[self.below(right_keys.len())];
                from = format!("{from} {join} {right} ON {left} = {right_key}");
            }
        }
        (from, scope)
    }

    fn select(
        &mut self,
        depth: usize,
        ctes: &[(String, Columns)],
        outer: &[(String, Type)],
    ) -> (String, Columns) {
        let (from, own) = self.from(depth, ctes);
        let scope = [own.as_slice(), outer].concat();
        let filter = if self.chance(70) {
            format!(" WHERE {}", self.condition(depth, &scope, ctes))
        } else {
            String::new()
        };
        let width = 1 + self.below(3);
        let mut columns = Vec::new();
        let mut items = Vec::new();
        let grouped = self.chance(35);
        for position in 0..width {
            let data_type = Type::ALL[self.below(4)];
            let (item, data_type) = if grouped && position > 0 {
                // An aggregate over outer columns only would belong to the outer query.
                self.aggregate(&own, ctes)
            } else {
                (self.expr(data_type, depth, &scope, ctes), data_type)
            };
            let name = self.name("c");
            items.push(format!("{item} AS {name}"));
            columns.push((name, data_type));
        }
        let tail = if grouped && width > 1 {
            let having = if self.chance(30) {
                " HAVING count(*) > 0"
            } else {
                ""
            };
            format!(" GROUP BY 1{having}")
        } else {
            String::new()
        };
        let distinct = if self.chance(10) { "DISTINCT " } else { "" };
        let sql = format!(
            "SELECT {distinct}{} FROM {from}{filter}{tail}",
            items.join(", ")
        );
        (sql, columns)
    }

    fn aggregate(
        &mut self,
        scope: &[(String, Type)],
        ctes: &[(String, Columns)],
    ) -> (String, Type) {
        let filter = if self.chance(20) {
            format!(" FILTER (WHERE {})", self.condition(0, scope, ctes))
        } else {
            String::new()
        };
        match self.below(4) {
            0 => (format!("count(*){filter}"), Type::Int),
            1 => {
                let arg = self.expr(Type::Number, 0, scope, ctes);
                (format!("sum({arg}){filter}"), Type::Number)
            }
            2 => {
                let arg = self.expr(Type::Text, 0, scope, ctes);
                (format!("count(DISTINCT {arg}){filter}"), Type::Int)
            }
            _ => {
                let arg = self.expr(Type::Time, 0, scope, ctes);
                (format!("max({arg}){filter}"), Type::Time)
            }
        }
    }

    fn condition(
        &mut self,
        depth: usize,
        scope: &[(String, Type)],
        ctes: &[(String, Columns)],
    ) -> String {
        let next = depth.saturating_sub(1);
        match self.below(if depth > 0 { 12 } else { 6 }) {
            0 => format!(
                "{} >= '2026-0{}-15'",
                self.expr(Type::Time, 0, scope, ctes),
                1 + self.below(9)
            ),
            1 => format!(
                "{} > {}",
                self.expr(Type::Number, next, scope, ctes),
                [0, 100, 700_000][self.below(3)]
            ),
            2 => format!("{} IS NOT NULL", self.expr(Type::Text, next, scope, ctes)),
            3 => format!("{} LIKE 'p%'", self.expr(Type::Text, next, scope, ctes)),
            // Fails on one sealed row if the fence is missing (E-1).
            4 => format!(
                "1 / ({} - {}) < 100",
                self.expr(Type::Int, 0, scope, ctes),
                [5003, 9001, 9101][self.below(3)]
            ),
            5 => format!(
                "{} IN (1, 2, 5003, 9001)",
                self.expr(Type::Int, 0, scope, ctes)
            ),
            6 => format!(
                "({} OR {})",
                self.condition(next, scope, ctes),
                self.condition(next, scope, ctes)
            ),
            7 => format!(
                "({} AND NOT {})",
                self.condition(next, scope, ctes),
                self.condition(next, scope, ctes)
            ),
            8 => {
                let not = self.pick(&["", "NOT "]);
                let (body, _) = self.select(next.min(1), ctes, scope);
                format!("{not}EXISTS ({body})")
            }
            kind => {
                let (from, own) = self.from(0, ctes);
                let inner = [own.as_slice(), scope].concat();
                let wanted = self.expr(Type::Int, 0, scope, ctes);
                let item = self.expr(Type::Int, 0, &inner, ctes);
                let quantifier = ["IN", "= ANY", "<> ALL"][kind - 9];
                format!("{wanted} {quantifier} (SELECT {item} FROM {from})")
            }
        }
    }

    fn expr(
        &mut self,
        data_type: Type,
        depth: usize,
        scope: &[(String, Type)],
        ctes: &[(String, Columns)],
    ) -> String {
        if self.chance(8) {
            return format!("{HOLE}{}>>", data_type.sql());
        }
        let next = depth.saturating_sub(1);
        if depth > 0 && self.chance(12) {
            let (from, own) = self.from(0, ctes);
            let arg = self.expr(data_type, 0, &own, ctes);
            let filter = self.condition(0, &[own.as_slice(), scope].concat(), ctes);
            return format!("(SELECT max({arg}) FROM {from} WHERE {filter})");
        }
        if depth > 0 && self.chance(12) {
            return format!(
                "CASE WHEN {} THEN {} ELSE {} END",
                self.condition(next, scope, ctes),
                self.expr(data_type, next, scope, ctes),
                self.expr(data_type, next, scope, ctes)
            );
        }
        let columns = scope.iter().filter(|(_, t)| *t == data_type);
        let columns = columns.map(|(name, _)| name.as_str()).collect::<Vec<_>>();
        if !columns.is_empty() && self.chance(75) {
            return self.pick(&columns).to_owned();
        }
        match (data_type, self.below(3)) {
            (Type::Int, 0) if depth > 0 => {
                format!("length({})", self.expr(Type::Text, next, scope, ctes))
            }
            (Type::Int, 1) if depth > 0 => {
                format!("({} + 1)", self.expr(Type::Int, next, scope, ctes))
            }
            (Type::Int, _) => "7".to_owned(),
            (Type::Number, 0) if depth > 0 => format!(
                "round(({})::numeric * 1.5, 2)",
                self.expr(Type::Number, next, scope, ctes)
            ),
            (Type::Number, 1) if depth > 0 => {
                format!("({})::numeric", self.expr(Type::Int, next, scope, ctes))
            }
            (Type::Number, _) => "12.5::numeric".to_owned(),
            (Type::Text, 0) if depth > 0 => format!(
                "coalesce(upper({}), 'none')",
                self.expr(Type::Text, next, scope, ctes)
            ),
            (Type::Text, 1) if depth > 0 => {
                format!("CAST({} AS text)", self.expr(Type::Int, next, scope, ctes))
            }
            (Type::Text, _) => "'it''s \\'::text".to_owned(),
            (Type::Time, 0) if depth > 0 => format!(
                "date_trunc('month', {})",
                self.expr(Type::Time, next, scope, ctes)
            ),
            (Type::Time, _) => "timestamptz '2026-03-01 00:00:00+00'".to_owned(),
        }
    }
}

fn qualify(alias: &str, columns: &Columns) -> Columns {
    columns
        .iter()
        .map(|(name, data_type)| (format!("{alias}.{name}"), *data_type))
        .collect()
}

/// Fills the holes with NULLs of the right type, except for one that gets `poison`.
pub fn fill(query: &str, poison: Option<(usize, &str)>) -> String {
    let mut parts = query.split(HOLE);
    let mut out = parts.next().unwrap().to_owned();
    for (position, part) in parts.enumerate() {
        let (data_type, rest) = part.split_once(">>").unwrap();
        match poison {
            Some((victim, poison)) if victim == position => out.push_str(poison),
            _ => out.push_str(&format!("NULL::{data_type}")),
        }
        out.push_str(rest);
    }
    out
}

/// A query that the guard must accept.
pub fn valid(seed: u64) -> String {
    fill(&Generator::new(seed).query(), None)
}
