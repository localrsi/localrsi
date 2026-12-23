//! Published tables and their canonical CSV (`06`, section 2.2): UTF-8, LF line ends, RFC 4180
//! quoting, schema column order, primary-key row order, NULL as an empty field.

use std::fmt::Write as _;

use super::skin::{AUDIT_COLS, CALENDAR_COLS, DOW};
use super::world::{DAYS, NULL_TS, World, push_date, push_ts};

/// One published column.
#[derive(Debug, Clone)]
pub(super) enum Col {
    Int(Vec<i64>),
    OptInt(Vec<Option<i64>>),
    /// Reals in millionths, written with 6 decimals.
    Fixed6(Vec<i64>),
    Cat {
        levels: Vec<String>,
        codes: Vec<u16>,
    },
    /// Seconds after day 0 starts, written as `YYYY-MM-DD HH:MM:SS`.
    Ts(Vec<Option<i64>>),
    /// Event day index, written as `YYYY-MM-DD`.
    Date(Vec<i64>),
}

impl Col {
    fn len(&self) -> usize {
        match self {
            Self::Int(values) | Self::Fixed6(values) | Self::Date(values) => values.len(),
            Self::OptInt(values) | Self::Ts(values) => values.len(),
            Self::Cat { codes, .. } => codes.len(),
        }
    }

    /// Appends the CSV text of `row`; returns false for NULL or a missing row.
    fn write(&self, row: usize, out: &mut String) -> bool {
        match self {
            Self::Int(values) => values.get(row).is_some_and(|value| {
                let _ = write!(out, "{value}");
                true
            }),
            Self::OptInt(values) => match values.get(row) {
                Some(Some(value)) => {
                    let _ = write!(out, "{value}");
                    true
                }
                _ => false,
            },
            Self::Fixed6(values) => values.get(row).is_some_and(|value| {
                let sign = if *value < 0 { "-" } else { "" };
                let magnitude = value.unsigned_abs();
                let _ = write!(
                    out,
                    "{sign}{}.{:06}",
                    magnitude / 1_000_000,
                    magnitude % 1_000_000
                );
                true
            }),
            Self::Cat { levels, codes } => {
                match codes
                    .get(row)
                    .and_then(|code| levels.get(usize::from(*code)))
                {
                    Some(level) => {
                        push_field(out, level);
                        true
                    }
                    None => false,
                }
            }
            Self::Ts(values) => match values.get(row) {
                Some(Some(secs)) => {
                    push_ts(out, *secs);
                    true
                }
                _ => false,
            },
            Self::Date(values) => values.get(row).is_some_and(|day| {
                push_date(out, *day);
                true
            }),
        }
    }
}

/// One published table.
#[derive(Debug, Clone)]
pub struct Table {
    pub name: String,
    pub columns: Vec<String>,
    cols: Vec<Col>,
}

impl Table {
    pub(super) fn new(name: &str, columns: &[&str], cols: Vec<Col>) -> Self {
        Self {
            name: name.to_owned(),
            columns: columns.iter().map(|column| (*column).to_owned()).collect(),
            cols,
        }
    }

    /// Number of data rows.
    pub fn rows(&self) -> usize {
        self.cols.first().map_or(0, Col::len)
    }

    /// CSV text of one cell; `None` for NULL or out of range.
    pub fn cell(&self, row: usize, column: usize) -> Option<String> {
        let mut out = String::new();
        self.cols
            .get(column)
            .is_some_and(|col| col.write(row, &mut out))
            .then_some(out)
    }

    /// SQL type of every column (`bigint`, `double precision`, `text`, `timestamp`, `date`), for
    /// loading the CSV with an explicit schema instead of type inference.
    pub fn sql_types(&self) -> Vec<&'static str> {
        self.cols
            .iter()
            .map(|col| match col {
                Col::Int(_) | Col::OptInt(_) => "bigint",
                Col::Fixed6(_) => "double precision",
                Col::Cat { .. } => "text",
                Col::Ts(_) => "timestamp",
                Col::Date(_) => "date",
            })
            .collect()
    }

    /// File name of the table's CSV.
    pub fn file_name(&self) -> String {
        format!("{}.csv", self.name)
    }

    /// Canonical CSV: header, then one LF-terminated line per row.
    pub fn to_csv(&self) -> String {
        let rows = self.rows();
        let mut out = String::with_capacity(64 + rows * self.cols.len() * 10);
        for (index, column) in self.columns.iter().enumerate() {
            if index > 0 {
                out.push(',');
            }
            push_field(&mut out, column);
        }
        out.push('\n');
        for row in 0..rows {
            for (index, col) in self.cols.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                col.write(row, &mut out);
            }
            out.push('\n');
        }
        out
    }
}

fn levels(names: &[&str]) -> Vec<String> {
    names.iter().map(|name| (*name).to_owned()).collect()
}

fn ids(count: usize) -> Col {
    Col::Int((1..=count as i64).collect())
}

fn codes(values: &[u8]) -> Vec<u16> {
    values.iter().map(|value| u16::from(*value)).collect()
}

fn plus_one(values: &[u32]) -> Col {
    Col::Int(values.iter().map(|value| i64::from(*value) + 1).collect())
}

/// Renders the seven published tables of `world`, skinned, in logical schema order.
pub(super) fn render(world: &World) -> Vec<Table> {
    let skin = world.skin;
    let tables = &skin.tables;
    let ents = &world.ents;
    let mut entity_names: Vec<&str> = skin.entity_cols[..6].to_vec();
    let mut entity_cols = vec![
        ids(ents.len()),
        Col::Ts(ents.signup.iter().map(|secs| Some(*secs)).collect()),
        Col::Cat {
            levels: levels(&skin.tiers),
            codes: codes(&ents.tier),
        },
        Col::Fixed6(ents.attr.clone()),
        plus_one(&ents.home),
        Col::Cat {
            levels: levels(&skin.statuses),
            codes: codes(&ents.status),
        },
    ];
    if let Some(lifetime) = &world.lifetime {
        entity_names.push(skin.entity_cols[6]);
        let mut counts = lifetime.clone();
        counts.resize(ents.len(), 0);
        entity_cols.push(Col::Int(counts));
    }
    let entity = Table::new(tables.entity, &entity_names, entity_cols);

    let sites = &world.sites;
    let site = Table::new(
        tables.site,
        &skin.site_cols,
        vec![
            ids(sites.len()),
            Col::Cat {
                levels: levels(&skin.regions),
                codes: codes(&sites.region),
            },
            Col::Cat {
                levels: levels(&skin.formats),
                codes: codes(&sites.format),
            },
            Col::Fixed6(sites.rating.clone()),
        ],
    );

    let items = &world.items;
    let item = Table::new(
        tables.item,
        &skin.item_cols,
        vec![
            ids(items.len()),
            Col::Cat {
                levels: levels(&skin.families),
                codes: codes(&items.family),
            },
            Col::Int(items.price.clone()),
        ],
    );

    let facts = &world.published;
    let fact = Table::new(
        tables.fact,
        &skin.fact_cols,
        vec![
            Col::Int(facts.fact_id.iter().map(|id| i64::from(*id)).collect()),
            plus_one(&facts.entity),
            plus_one(&facts.site),
            plus_one(&facts.item),
            Col::Ts(facts.ts.iter().map(|secs| Some(*secs)).collect()),
            Col::Cat {
                levels: levels(&skin.channels),
                codes: codes(&facts.channel),
            },
            Col::Cat {
                levels: world.campaigns.clone(),
                codes: codes(&facts.campaign),
            },
            Col::Int(facts.amount.clone()),
            Col::OptInt(
                facts
                    .outcome
                    .iter()
                    .map(|outcome| (*outcome >= 0).then_some(i64::from(*outcome)))
                    .collect(),
            ),
            Col::Ts(
                facts
                    .outcome_ts
                    .iter()
                    .map(|secs| (*secs != NULL_TS).then_some(*secs))
                    .collect(),
            ),
        ],
    );

    let rows = &world.touches.rows;
    let touch = Table::new(
        tables.touch,
        &skin.touch_cols,
        vec![
            ids(rows.len()),
            Col::Int(rows.iter().map(|t| i64::from(t.entity) + 1).collect()),
            Col::OptInt(
                rows.iter()
                    .map(|t| (t.fact != 0).then_some(i64::from(t.fact)))
                    .collect(),
            ),
            Col::Ts(rows.iter().map(|t| Some(t.ts)).collect()),
            Col::Cat {
                levels: levels(&skin.kinds),
                codes: rows.iter().map(|t| u16::from(t.kind)).collect(),
            },
            Col::Int(rows.iter().map(|t| t.cost).collect()),
        ],
    );

    let calendar = Table::new(
        tables.calendar,
        &CALENDAR_COLS,
        vec![
            Col::Date((0..DAYS).collect()),
            Col::Cat {
                levels: levels(&DOW),
                codes: (0..DAYS).map(|day| (day % 7) as u16).collect(),
            },
            Col::Int(world.promo.iter().map(|promo| i64::from(*promo)).collect()),
        ],
    );

    let audit = &world.audit;
    let load_audit = Table::new(
        tables.audit,
        &AUDIT_COLS,
        vec![
            Col::Cat {
                levels: vec![tables.fact.to_owned(), tables.touch.to_owned()],
                codes: audit.iter().map(|row| u16::from(row.table)).collect(),
            },
            Col::Date(audit.iter().map(|row| row.day).collect()),
            Col::Int(audit.iter().map(|row| row.expected).collect()),
            Col::Int(audit.iter().map(|row| row.loaded).collect()),
            Col::OptInt(audit.iter().map(|row| row.nulls).collect()),
            Col::Ts(audit.iter().map(|row| Some(row.loaded_at)).collect()),
        ],
    );

    vec![entity, site, item, fact, touch, calendar, load_audit]
}

/// RFC 4180: quote a field holding a comma, quote, CR or LF, doubling inner quotes.
fn push_field(out: &mut String, field: &str) {
    if field.contains([',', '"', '\n', '\r']) {
        out.push('"');
        out.push_str(&field.replace('"', "\"\""));
        out.push('"');
    } else {
        out.push_str(field);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_is_canonical() {
        let table = Table::new(
            "t",
            &["id", "label", "x", "ts", "day", "maybe"],
            vec![
                Col::Int(vec![1, 2]),
                Col::Cat {
                    levels: vec!["a,b".to_owned(), "say \"hi\"".to_owned()],
                    codes: vec![0, 1],
                },
                Col::Fixed6(vec![1_500_000, -250]),
                Col::Ts(vec![Some(61), None]),
                Col::Date(vec![0, 1]),
                Col::OptInt(vec![None, Some(7)]),
            ],
        );
        assert_eq!(
            table.to_csv(),
            "id,label,x,ts,day,maybe\n\
             1,\"a,b\",1.500000,2025-01-06 00:01:01,2025-01-06,\n\
             2,\"say \"\"hi\"\"\",-0.000250,,2025-01-07,7\n"
        );
        assert_eq!(table.rows(), 2);
        assert_eq!(table.cell(1, 5).as_deref(), Some("7"));
        assert_eq!(table.cell(0, 5), None);
        assert_eq!(table.file_name(), "t.csv");
    }
}
