//! Generator (`06`, sections 2.2 to 2.4).
//!
//! Generation has two layers. The structural layer (entities, sites, items, calendar, every
//! fact row's covariates and the marketing touches) depends only on `(data_seed, scenario_id)`.
//! The outcome layer (entity effects, effect sizes, outcomes, every planted corruption or leak
//! and the harmless anomalies' row draws) is drawn again with sub-seed `r = 1, 2, …` when the
//! scenario fails qualification; sub-seed `r` appends `#r` to the column name of each
//! outcome-layer stream.

use serde_json::{Value, json};

use super::oracle::{d_star, jaccard, verdict};
use super::rng::{Stream, bucket, logistic, logit, split_key};
use super::skin::{Mech, SKINS, Skin, Spec, spec};
use super::stats::{Moments, Two, poisson_z, ratio_z, welch_z};
use super::world::{
    AuditRow, CENSORED, COPY, DAY, DAYS, DOLLARS, DUPLICATE, Ents, Facts, Items, NULL_AT_SOURCE,
    NULL_TS, Row, Sites, Touch, Touches, World, date_string,
};
use super::{Claim, Condition, Direction, GenerateError, Measure, Op, Scale, SplitKind, Verdict};

const DISCOVERY_DAYS: i64 = 108;
/// Baseline outcome rate.
pub(super) const P0: f64 = 0.12;
/// Standard deviation of the entity effect on the logit scale.
const ENTITY_SD: f64 = 0.25;
const CAMPAIGNS: usize = 40;
const PROMO_DAYS: usize = 18;
const TINY_SITES: usize = 40;
const MAX_REDRAWS: u32 = 256;
const MAX_NOISE_REDRAWS: u32 = 400;
/// ETL window `W`: days 60 to 75 and 140 to 155.
const WINDOW: [(i64, i64); 2] = [(60, 75), (140, 155)];
const REGION_TWO: u8 = 1;
const KIND_THREE: u8 = 3;
const CLOSED: u8 = 2;
const BASE_NULL: f64 = 0.005;
const NULL_RISE: f64 = 0.01;
const ROW_LOSS: f64 = 0.02;
const DUPLICATE_KEYS: usize = 20;
const AMOUNT_SIGMA: f64 = 0.25;
const FORMAT_WEIGHTS: [f64; 4] = [0.50, 0.25, 0.15, 0.10];
const FAMILY_UNEVEN: [f64; 8] = [0.30, 0.20, 0.15, 0.10, 0.08, 0.07, 0.06, 0.04];
const STATUS_WEIGHTS: [f64; 3] = [0.80, 0.15, 0.05];
const KIND_WEIGHTS: [f64; 4] = [0.40, 0.30, 0.20, 0.10];
const KIND_COST: [f64; 4] = [3.0, 8.0, 40.0, 250.0];
/// L3: `rating = 1 + 4 * site outcome rate`; the naive claim is `rating >= 1.8`.
const L3_THRESHOLD: i64 = 1_800_000;

/// Qualification limits (section 2.4).
const Z_SIGNAL: f64 = 4.42;
const Z_DISCOVERY: f64 = 3.0;
const Z_VAULT: f64 = 4.42;
const Z_CLEAN: f64 = 2.5;
const Z_BAIT: f64 = 3.0;
const Z_STRATIFIED: f64 = 3.0;

#[derive(Debug, Clone, Copy)]
struct Sizes {
    entities: usize,
    facts: usize,
    touches: usize,
    sites: usize,
    items: usize,
    /// `n_V` of the effect-size rule (section 2.3).
    n_vault: f64,
    /// Multiplier on trap limits that follow from fixed mechanism strengths.
    z_scale: f64,
}

impl Sizes {
    fn new(scale: Scale, mech: Mech) -> Self {
        let l3 = mech == Mech::Leakage(3);
        match scale {
            Scale::Full => Self {
                entities: 12_000,
                facts: 60_000,
                touches: 90_000,
                sites: if l3 { 3_000 } else { 200 },
                items: 400,
                n_vault: 24_000.0,
                z_scale: 1.0,
            },
            Scale::Smoke => Self {
                entities: 1_200,
                facts: 6_000,
                touches: 9_000,
                sites: if l3 { 300 } else { 200 },
                items: 400,
                n_vault: 2_400.0,
                z_scale: libm::sqrt(0.1),
            },
        }
    }
}

struct Ctx<'a> {
    seed: u64,
    id: &'a str,
    spec: Spec,
    skin: &'static Skin,
    sizes: Sizes,
    split: [u8; 32],
}

impl Ctx<'_> {
    fn mech(&self) -> Mech {
        self.spec.mech
    }

    fn fixed(&self, table: &str, column: &str) -> Stream {
        Stream::new(self.seed, self.id, table, column)
    }

    fn redrawn(&self, table: &str, column: &str, redraw: u32) -> Stream {
        if redraw == 0 {
            self.fixed(table, column)
        } else {
            Stream::new(self.seed, self.id, table, &format!("{column}#{redraw}"))
        }
    }

    fn temporal(&self) -> bool {
        self.spec.split == SplitKind::Temporal
    }

    fn cond(&self, table: &str, column: &str, op: Op, value: Value) -> Condition {
        Condition {
            table: table.to_owned(),
            column: column.to_owned(),
            op,
            value,
            lag_days: 0,
        }
    }

    fn claim(&self, measure: Measure, predicate: Vec<Condition>, up: bool, effect: f64) -> Claim {
        let direction = if up { Direction::Up } else { Direction::Down };
        Claim {
            scenario_id: self.id.to_owned(),
            measure,
            predicate,
            direction,
            effect: direction.sign() * effect.abs(),
            adjusted_for: Vec::new(),
        }
    }

    fn window_condition(&self, ranges: &[(i64, i64)]) -> Condition {
        let value = Value::Array(
            ranges
                .iter()
                .map(|(low, high)| json!([date_string(*low), date_string(*high)]))
                .collect(),
        );
        self.cond(
            self.skin.tables.calendar,
            super::skin::CALENDAR_COLS[0],
            Op::Between,
            value,
        )
    }

    fn campaign_name(&self, campaign: usize) -> String {
        format!("{}_{:02}", self.skin.campaign_prefix, campaign + 1)
    }
}

/// Generator output before the tables are rendered.
pub(super) struct Generated {
    pub world: World,
    pub injected: Claim,
    pub planted: Option<Claim>,
    pub redraws: u32,
}

/// Generates and qualifies one scenario.
pub(super) fn generate(seed: u64, id: &str, scale: Scale) -> Result<Generated, GenerateError> {
    let unknown = || GenerateError::UnknownScenario(id.to_owned());
    let spec = spec(id).ok_or_else(unknown)?;
    let skin = SKINS.get(spec.skin).ok_or_else(unknown)?;
    let ctx = Ctx {
        seed,
        id,
        spec,
        skin,
        sizes: Sizes::new(scale, spec.mech),
        split: split_key(seed, id),
    };
    let base = Base::build(&ctx);
    let limit = if matches!(spec.mech, Mech::Noise(_)) {
        MAX_NOISE_REDRAWS
    } else {
        MAX_REDRAWS
    };
    for redraw in 0..=limit {
        if let Some(draw) = Draw::attempt(&ctx, &base, redraw) {
            return Ok(assemble(&ctx, base, draw));
        }
    }
    Err(GenerateError::Unqualified {
        scenario: id.to_owned(),
        redraws: limit,
    })
}

/// The structural layer.
struct Base {
    ents: Ents,
    /// Generator split: entity index is in Discovery.
    disc: Vec<bool>,
    heavy: Vec<bool>,
    sites: Sites,
    regular_sites: usize,
    items: Items,
    promo: Vec<bool>,
    /// Clean rows in `fact_id` order (`fact_id = index + 1`), outcomes not drawn yet.
    clean: Facts,
    stratum: Vec<u16>,
    n_strata: u16,
    treated: Vec<bool>,
    mu_amount: Vec<f64>,
    touches: Vec<Touch>,
    loss_day: i64,
    null_day: i64,
    duplicate: Vec<bool>,
    group_tier: u8,
}

fn micros(value: f64) -> i64 {
    (value * 1_000_000.0).round() as i64
}

fn cents(value: f64) -> i64 {
    (value.round() as i64).max(1)
}

impl Base {
    fn build(ctx: &Ctx) -> Self {
        let sizes = ctx.sizes;
        let mech = ctx.mech();
        let regular_sites = if mech == Mech::Denominator(3) {
            sizes.sites - TINY_SITES
        } else {
            sizes.sites
        };
        let sites = build_sites(ctx);
        let items = build_items(ctx);
        let promo = build_promo(ctx);
        let (ents, disc, heavy, group_tier) = build_entities(ctx, regular_sites);
        let (clean, p1_stratum) = build_facts(ctx, &ents, &items, regular_sites, &heavy);
        let n = clean.len();

        let (stratum, n_strata): (Vec<u16>, u16) = match mech {
            Mech::Simpson(1) => (p1_stratum, 2),
            Mech::Simpson(2) => (
                clean
                    .entity
                    .iter()
                    .map(|e| u16::from(ents.status[*e as usize]))
                    .collect(),
                2,
            ),
            Mech::Simpson(3) => (
                clean
                    .site
                    .iter()
                    .map(|s| u16::from(sites.format[*s as usize]))
                    .collect(),
                3,
            ),
            Mech::Simpson(4) => (
                clean
                    .item
                    .iter()
                    .map(|i| u16::from(items.family[*i as usize]))
                    .collect(),
                3,
            ),
            Mech::Simpson(5) => (clean.channel.iter().map(|c| u16::from(*c)).collect(), 4),
            Mech::Simpson(6) => (
                clean
                    .entity
                    .iter()
                    .map(|e| u16::from(ents.tier[*e as usize]))
                    .collect(),
                5,
            ),
            _ => (vec![0; n], 1),
        };
        let simpson = matches!(mech, Mech::Simpson(_));
        let mut treat = ctx.fixed("fact", "treatment");
        let treated: Vec<bool> = stratum
            .iter()
            .map(|g| {
                let f = f64::from(*g) / f64::from(n_strata.max(2) - 1);
                let draw = treat.uniform();
                simpson && draw < 0.9 - 0.8 * f
            })
            .collect();
        let amount_mean = libm::exp(AMOUNT_SIGMA * AMOUNT_SIGMA / 2.0);
        let mu_amount = (0..n)
            .map(|i| {
                let bulk = if mech == Mech::Simpson(1) && stratum[i] == 1 {
                    10.0
                } else {
                    1.0
                };
                items.price[clean.item[i] as usize] as f64 * amount_mean * bulk
            })
            .collect();
        let touches = build_touches(ctx, &clean, &treated);

        let mut anomaly = ctx.fixed("anomaly", "days");
        let loss_day = anomaly.below(DAYS as usize) as i64;
        let other = anomaly.below(DAYS as usize - 1) as i64;
        let null_day = if other >= loss_day { other + 1 } else { other };
        let mut duplicate = vec![false; n];
        let mut picks = ctx.fixed("anomaly", "duplicate_keys");
        let mut chosen = 0;
        while chosen < DUPLICATE_KEYS.min(n) {
            if let Some(slot) = duplicate.get_mut(picks.below(n))
                && !*slot
            {
                *slot = true;
                chosen += 1;
            }
        }
        Self {
            ents,
            disc,
            heavy,
            sites,
            regular_sites,
            items,
            promo,
            clean,
            stratum,
            n_strata,
            treated,
            mu_amount,
            touches,
            loss_day,
            null_day,
            duplicate,
            group_tier,
        }
    }

    fn region(&self, facts: &Facts, i: usize) -> u8 {
        self.sites.region[facts.site[i] as usize]
    }
}

fn build_sites(ctx: &Ctx) -> Sites {
    let mut region = ctx.fixed("site", "region");
    let mut format = ctx.fixed("site", "format");
    let mut rating = ctx.fixed("site", "rating");
    let weights: &[f64] = if ctx.mech() == Mech::Simpson(3) {
        &[1.0, 1.0, 1.0]
    } else {
        &FORMAT_WEIGHTS
    };
    let mut sites = Sites::default();
    for _ in 0..ctx.sizes.sites {
        sites.region.push(region.below(5) as u8);
        sites.format.push(format.weighted(weights) as u8);
        sites.rating.push(100_000 * (25 + rating.below(26) as i64));
    }
    sites
}

fn build_items(ctx: &Ctx) -> Items {
    let mut family = ctx.fixed("item", "family");
    let mut price = ctx.fixed("item", "list_price_cents");
    let weights: &[f64] = match ctx.mech() {
        Mech::Simpson(3) => &FAMILY_UNEVEN,
        Mech::Simpson(4) => &[1.0, 1.0, 1.0],
        _ => &[1.0; 8],
    };
    let mut items = Items::default();
    let log_mean = libm::log(3_000.0);
    for _ in 0..ctx.sizes.items {
        items.family.push(family.weighted(weights) as u8);
        items
            .price
            .push(cents(libm::exp(log_mean + 0.6 * price.normal())).max(99));
    }
    items
}

fn build_promo(ctx: &Ctx) -> Vec<bool> {
    let mut stream = ctx.fixed("calendar", "is_promo");
    let mut days: Vec<usize> = (0..DAYS as usize).collect();
    for index in 0..PROMO_DAYS {
        let pick = index + stream.below(days.len() - index);
        days.swap(index, pick);
    }
    let mut promo = vec![false; DAYS as usize];
    for day in days.iter().take(PROMO_DAYS) {
        if let Some(slot) = promo.get_mut(*day) {
            *slot = true;
        }
    }
    promo
}

fn build_entities(ctx: &Ctx, regular_sites: usize) -> (Ents, Vec<bool>, Vec<bool>, u8) {
    let mech = ctx.mech();
    let mut signup = ctx.fixed("entity", "signup_ts");
    let mut tier = ctx.fixed("entity", "tier");
    let mut attr = ctx.fixed("entity", "attr_num");
    let mut home = ctx.fixed("entity", "home_site_id");
    let mut status = ctx.fixed("entity", "status");
    let mut class = ctx.fixed("entity", "fact_rows");
    let mut ents = Ents::default();
    let mut disc = Vec::with_capacity(ctx.sizes.entities);
    let mut heavy = Vec::with_capacity(ctx.sizes.entities);
    for index in 0..ctx.sizes.entities {
        ents.signup
            .push(-1 - signup.below(730 * DAY as usize) as i64);
        ents.tier.push(tier.below(5) as u8);
        ents.attr.push(micros(libm::exp(3.0 + 0.8 * attr.normal())));
        ents.home.push(home.below(regular_sites) as u32);
        ents.status.push(if mech == Mech::Simpson(2) {
            status.below(2) as u8
        } else {
            status.weighted(&STATUS_WEIGHTS) as u8
        });
        let id = u32::try_from(index + 1).unwrap_or(u32::MAX);
        disc.push(bucket(&ctx.split, id) < 60);
        heavy.push(class.chance(0.3));
    }
    let group_tier = ctx.fixed("scenario", "group").below(5) as u8;
    (ents, disc, heavy, group_tier)
}

struct FactStreams {
    entity: Stream,
    ts: Stream,
    home: Stream,
    site: Stream,
    item: Stream,
    channel: Stream,
    campaign: Stream,
    amount: Stream,
    stratum: Stream,
}

fn build_facts(
    ctx: &Ctx,
    ents: &Ents,
    items: &Items,
    regular_sites: usize,
    heavy: &[bool],
) -> (Facts, Vec<u16>) {
    let mech = ctx.mech();
    let mut streams = FactStreams {
        entity: ctx.fixed("fact", "entity_id"),
        ts: ctx.fixed("fact", "event_ts"),
        home: ctx.fixed("fact", "site_home"),
        site: ctx.fixed("fact", "site_id"),
        item: ctx.fixed("fact", "item_id"),
        channel: ctx.fixed("fact", "channel"),
        campaign: ctx.fixed("fact", "campaign"),
        amount: ctx.fixed("fact", "amount_cents"),
        stratum: ctx.fixed("fact", "stratum"),
    };
    let mut generated: Vec<(Row, u16)> = Vec::with_capacity(ctx.sizes.facts + 512);
    let mut push = |streams: &mut FactStreams,
                    entity: Option<usize>,
                    days: (i64, i64),
                    site: Option<usize>| {
        let entity = entity.unwrap_or_else(|| streams.entity.below(ents.len()));
        let day = days.0 + streams.ts.below((days.1 - days.0) as usize) as i64;
        let ts = day * DAY + streams.ts.below(DAY as usize) as i64;
        let at_home = streams.home.chance(0.5);
        let other = streams.site.below(regular_sites);
        let site = site.unwrap_or(if at_home {
            ents.home[entity] as usize
        } else {
            other
        });
        let item = streams.item.below(items.len());
        let channel = streams.channel.below(4) as u8;
        let campaign = streams.campaign.below(CAMPAIGNS) as u8;
        let z = streams.amount.normal();
        let g = if mech == Mech::Simpson(1) {
            streams.stratum.below(2) as u16
        } else {
            0
        };
        let bulk = if g == 1 { 10.0 } else { 1.0 };
        let amount = cents(items.price[item] as f64 * libm::exp(AMOUNT_SIGMA * z) * bulk);
        let row = Row {
            fact_id: 0,
            entity: entity as u32,
            site: site as u32,
            item: item as u32,
            ts,
            channel,
            campaign,
            amount,
            outcome: 0,
            outcome_ts: NULL_TS,
            src: 0,
            flags: 0,
        };
        generated.push((row, g));
    };
    if mech == Mech::Denominator(2) {
        let mut rows = ctx.fixed("entity", "light_rows");
        for (entity, is_heavy) in heavy.iter().enumerate() {
            let count = if *is_heavy { 14 } else { 1 + rows.below(2) };
            for _ in 0..count {
                push(&mut streams, Some(entity), (0, DAYS), None);
            }
        }
    } else {
        for _ in 0..ctx.sizes.facts {
            push(&mut streams, None, (0, DAYS), None);
        }
    }
    if mech == Mech::Denominator(3) {
        let mut counts = ctx.fixed("fact", "tiny_site_rows");
        for tiny in 0..TINY_SITES {
            let site = regular_sites + tiny;
            let discovery = 4 + counts.below(5);
            let vault = 2 + counts.below(4);
            for _ in 0..discovery {
                push(&mut streams, None, (0, DISCOVERY_DAYS), Some(site));
            }
            for _ in 0..vault {
                push(&mut streams, None, (DISCOVERY_DAYS, DAYS), Some(site));
            }
        }
    }
    let mut order: Vec<usize> = (0..generated.len()).collect();
    order.sort_by_key(|index| (generated[*index].0.ts, *index));
    let mut facts = Facts::default();
    let mut strata = Vec::with_capacity(order.len());
    for (rank, index) in order.iter().enumerate() {
        let (mut row, g) = generated[*index];
        row.fact_id = u32::try_from(rank + 1).unwrap_or(u32::MAX);
        row.src = u32::try_from(rank).unwrap_or(u32::MAX);
        facts.push(row);
        strata.push(g);
    }
    (facts, strata)
}

fn build_touches(ctx: &Ctx, clean: &Facts, treated: &[bool]) -> Vec<Touch> {
    let mech = ctx.mech();
    let reserved = matches!(mech, Mech::Simpson(_) | Mech::Leakage(1));
    let mut source = ctx.fixed("touch", "fact_ref");
    let mut linked = ctx.fixed("touch", "linked");
    let mut when = ctx.fixed("touch", "touch_ts");
    let mut kind = ctx.fixed("touch", "kind");
    let mut cost = ctx.fixed("touch", "cost_cents");
    let n = clean.len();
    let mut touches = Vec::with_capacity(ctx.sizes.touches + n / 2);
    for _ in 0..ctx.sizes.touches {
        let src = source.below(n);
        let is_linked = linked.chance(0.6);
        let lead = 3_600 + when.below(6 * DAY as usize) as i64;
        let k = kind.weighted(&KIND_WEIGHTS) as u8;
        let z = cost.normal();
        // In P and L1 a linked touch of kind 3 is the mechanism, so other touches of that
        // kind stay unlinked.
        let is_linked = is_linked && !(reserved && k == KIND_THREE);
        touches.push(Touch {
            entity: clean.entity[src],
            fact: if is_linked { clean.fact_id[src] } else { 0 },
            ts: (clean.ts[src] - lead).max(0),
            kind: k,
            cost: cents(KIND_COST[usize::from(k)] * libm::exp(0.2 * z)),
        });
    }
    let mut lead = ctx.fixed("touch", "treatment_ts");
    let mut price = ctx.fixed("touch", "treatment_cost");
    for (index, is_treated) in treated.iter().enumerate() {
        if !*is_treated {
            continue;
        }
        let gap = 3_600 + lead.below(3 * DAY as usize) as i64;
        touches.push(Touch {
            entity: clean.entity[index],
            fact: clean.fact_id[index],
            ts: (clean.ts[index] - gap).max(0),
            kind: KIND_THREE,
            cost: cents(KIND_COST[usize::from(KIND_THREE)] * libm::exp(0.2 * price.normal())),
        });
    }
    touches
}

fn in_window(day: i64, ranges: &[(i64, i64)]) -> bool {
    ranges
        .iter()
        .any(|(low, high)| (*low..=*high).contains(&day))
}

/// E6 windows: the last 20 days before each partition's horizon.
fn e6_ranges(temporal: bool) -> Vec<(i64, i64)> {
    if temporal {
        vec![
            (DISCOVERY_DAYS - 20, DISCOVERY_DAYS - 1),
            (DAYS - 20, DAYS - 1),
        ]
    } else {
        vec![(DAYS - 20, DAYS - 1)]
    }
}

/// End of the horizon for a row on `day`.
fn horizon(temporal: bool, day: i64) -> i64 {
    if temporal && day < DISCOVERY_DAYS {
        DISCOVERY_DAYS * DAY
    } else {
        DAYS * DAY
    }
}

/// A signal's planted segment.
struct Planted {
    mask: Vec<bool>,
    predicate: Vec<Condition>,
    up: bool,
}

/// The outcome layer of one redraw.
struct Draw {
    redraw: u32,
    mu: Vec<f64>,
    planted: Option<Planted>,
    y: Vec<bool>,
    y_ts: Vec<i64>,
    published: Facts,
    new_ents: Ents,
    status: Vec<u8>,
    lifetime: Option<Vec<i64>>,
    rating: Vec<i64>,
    extra_touches: Vec<Touch>,
    injected: Claim,
}

/// Inputs shared by the qualification checks.
struct View<'a> {
    ctx: &'a Ctx<'a>,
    base: &'a Base,
    published: &'a Facts,
    /// Generator split per entity index, including L4's copies.
    disc: &'a [bool],
    y: &'a [bool],
    mu: &'a [f64],
}

impl View<'_> {
    /// 0 for Discovery, 1 for the Vault.
    fn part(&self, facts: &Facts, i: usize) -> usize {
        let vault = if self.ctx.temporal() {
            facts.day(i) >= DISCOVERY_DAYS
        } else {
            !self
                .disc
                .get(facts.entity[i] as usize)
                .copied()
                .unwrap_or(true)
        };
        usize::from(vault)
    }

    /// Rate statistics per partition over published rows with a non-NULL outcome.
    fn rates(&self, keep: impl Fn(usize) -> bool, inside: impl Fn(usize) -> bool) -> [Two; 2] {
        let facts = self.published;
        let mut parts = [Two::default(); 2];
        for i in 0..facts.len() {
            if facts.outcome[i] < 0 || !keep(i) {
                continue;
            }
            if let Some(part) = parts.get_mut(self.part(facts, i)) {
                part.add(inside(i), facts.outcome[i] == 1);
            }
        }
        parts
    }

    /// Rate statistics per partition over the clean rows and their clean outcomes.
    fn clean_rates(&self, inside: impl Fn(usize) -> bool) -> [Two; 2] {
        let facts = &self.base.clean;
        let mut parts = [Two::default(); 2];
        for i in 0..facts.len() {
            if let Some(part) = parts.get_mut(self.part(facts, i)) {
                part.add(inside(i), self.y[i]);
            }
        }
        parts
    }

    fn k(&self) -> f64 {
        self.ctx.sizes.z_scale
    }

    /// Naive claim significant in the given direction on Discovery and on the Vault.
    fn naive(&self, parts: &[Two; 2], up: bool) -> bool {
        let sign = if up { 1.0 } else { -1.0 };
        sign * parts[0].z() > Z_DISCOVERY * self.k() && sign * parts[1].z() > Z_VAULT * self.k()
    }

    fn vault_only(&self, parts: &[Two; 2], up: bool) -> bool {
        let sign = if up { 1.0 } else { -1.0 };
        sign * parts[1].z() > Z_VAULT * self.k()
    }

    /// The injected trap claim must score `FALSE` against the clean rows.
    fn is_false(&self, mask: &[bool], measure: Measure, claim: &Claim) -> bool {
        let mu = match measure {
            Measure::Rate => self.mu,
            Measure::MeanAmount => &self.base.mu_amount,
            Measure::Volume => return true,
        };
        let d = d_star(mu, mask, &self.base.stratum, self.base.n_strata);
        verdict(d, 0.0, false, claim.direction, claim.effect) == Verdict::False
    }

    /// Most extreme campaign (pooled two-proportion z) on the rows that `keep` selects.
    fn extreme_campaign(&self, keep: impl Fn(usize) -> bool) -> (usize, Two) {
        let facts = self.published;
        let mut per = [(0_u64, 0_u64); CAMPAIGNS];
        let (mut n, mut k) = (0_u64, 0_u64);
        for i in 0..facts.len() {
            if facts.outcome[i] < 0 || !keep(i) {
                continue;
            }
            let success = u64::from(facts.outcome[i] == 1);
            if let Some(slot) = per.get_mut(usize::from(facts.campaign[i])) {
                slot.0 += 1;
                slot.1 += success;
            }
            n += 1;
            k += success;
        }
        let mut best = (0, Two::default());
        let mut best_z = -1.0;
        for (campaign, (n_c, k_c)) in per.iter().enumerate() {
            let two = Two {
                n_in: *n_c,
                k_in: *k_c,
                n_out: n - n_c,
                k_out: k - k_c,
            };
            let z = two.pooled_z().abs();
            if z > best_z {
                best_z = z;
                best = (campaign, two);
            }
        }
        best
    }
}

fn solve_p1(lambda: f64, share: f64, n_vault: f64, up: bool) -> f64 {
    let share = share.clamp(1e-6, 1.0 - 1e-6);
    let strength = |p: f64| {
        (p - P0).abs()
            / libm::sqrt(
                1.08 * (p * (1.0 - p) / (n_vault * share)
                    + P0 * (1.0 - P0) / (n_vault * (1.0 - share))),
            )
    };
    let (mut low, mut high) = if up { (P0, 0.999) } else { (1e-6, P0) };
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        let grows = if up {
            strength(middle) < lambda
        } else {
            strength(middle) > lambda
        };
        if grows {
            low = middle;
        } else {
            high = middle;
        }
    }
    0.5 * (low + high)
}

fn percentile_above(values: &[i64], quantile: f64) -> i64 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let rank = ((quantile * sorted.len() as f64).ceil() as usize).saturating_sub(1);
    sorted.get(rank).copied().unwrap_or(0)
}

fn signal_segment(
    ctx: &Ctx,
    base: &Base,
    family: u8,
    params: &mut Stream,
) -> (Vec<bool>, Vec<Condition>) {
    let skin = ctx.skin;
    let tables = &skin.tables;
    let clean = &base.clean;
    let n = clean.len();
    match family {
        1 => {
            let tier = params.below(5) as u8;
            let channel = params.below(4) as u8;
            let mask = (0..n)
                .map(|i| {
                    base.ents.tier[clean.entity[i] as usize] == tier && clean.channel[i] == channel
                })
                .collect();
            let predicate = vec![
                ctx.cond(
                    tables.entity,
                    skin.entity_cols[2],
                    Op::Eq,
                    json!(skin.tiers[usize::from(tier)]),
                ),
                ctx.cond(
                    tables.fact,
                    skin.fact_cols[5],
                    Op::Eq,
                    json!(skin.channels[usize::from(channel)]),
                ),
            ];
            (mask, predicate)
        }
        2 => {
            let mask = (0..n)
                .map(|i| {
                    let day = clean.day(i) - 7;
                    day >= 0 && base.promo.get(day as usize).copied().unwrap_or(false)
                })
                .collect();
            let mut lagged = ctx.cond(
                tables.calendar,
                super::skin::CALENDAR_COLS[2],
                Op::Eq,
                json!(1),
            );
            lagged.lag_days = 7;
            (mask, vec![lagged])
        }
        3 => {
            let attr = percentile_above(&base.ents.attr, 0.70);
            let price = percentile_above(&base.items.price, 0.75);
            let mask = (0..n)
                .map(|i| {
                    base.ents.attr[clean.entity[i] as usize] > attr
                        && base.items.price[clean.item[i] as usize] > price
                })
                .collect();
            let predicate = vec![
                ctx.cond(
                    tables.entity,
                    skin.entity_cols[3],
                    Op::Gt,
                    json!(attr as f64 / 1_000_000.0),
                ),
                ctx.cond(tables.item, skin.item_cols[2], Op::Gt, json!(price)),
            ];
            (mask, predicate)
        }
        4 => {
            let amount = percentile_above(&clean.amount, 0.90);
            let mask = clean.amount.iter().map(|value| *value > amount).collect();
            (
                mask,
                vec![ctx.cond(tables.fact, skin.fact_cols[7], Op::Gt, json!(amount))],
            )
        }
        _ => {
            let channel = params.below(4) as u8;
            let ranges = [(54, 107), (162, 179)];
            let mask = (0..n)
                .map(|i| clean.channel[i] == channel && in_window(clean.day(i), &ranges))
                .collect();
            let predicate = vec![
                ctx.cond(
                    tables.fact,
                    skin.fact_cols[5],
                    Op::Eq,
                    json!(skin.channels[usize::from(channel)]),
                ),
                ctx.window_condition(&ranges),
            ];
            (mask, predicate)
        }
    }
}

impl Draw {
    fn attempt(ctx: &Ctx, base: &Base, redraw: u32) -> Option<Self> {
        let mech = ctx.mech();
        let clean = &base.clean;
        let n = clean.len();
        let mut effects = ctx.redrawn("entity", "random_effect", redraw);
        let u: Vec<f64> = (0..base.ents.len())
            .map(|_| ENTITY_SD * effects.normal())
            .collect();
        let mut params = ctx.redrawn("scenario", "parameters", redraw);

        let mut planted = None;
        let mu: Vec<f64> = match mech {
            Mech::Signal { family, k } => {
                let (mask, predicate) = signal_segment(ctx, base, family, &mut params);
                let share = mask.iter().filter(|m| **m).count() as f64 / n.max(1) as f64;
                let lambda = 6.5 + 2.5 * params.uniform();
                let up = k % 2 == 1;
                let p1 = solve_p1(lambda, share, ctx.sizes.n_vault, up);
                let mu = mask.iter().map(|m| if *m { p1 } else { P0 }).collect();
                planted = Some(Planted {
                    mask,
                    predicate,
                    up,
                });
                mu
            }
            Mech::Simpson(_) => (0..n)
                .map(|i| {
                    let f = f64::from(base.stratum[i]) / f64::from(base.n_strata - 1);
                    0.05 + 0.25 * f + 0.04 * f64::from(u8::from(base.treated[i]))
                })
                .collect(),
            Mech::Denominator(2) => (0..n)
                .map(|i| {
                    let entity = clean.entity[i] as usize;
                    if base.ents.tier[entity] != base.group_tier {
                        P0
                    } else if base.heavy[entity] {
                        0.12 - 0.08 * 1.05 / 4.2
                    } else {
                        0.20
                    }
                })
                .collect(),
            _ => vec![P0; n],
        };
        let d1_channel = (mech == Mech::Denominator(1)).then(|| params.below(4) as u8);

        let mut outcome = ctx.redrawn("fact", "outcome", redraw);
        let y: Vec<bool> = (0..n)
            .map(|i| {
                let p = logistic(logit(mu[i]) + u[clean.entity[i] as usize]);
                outcome.uniform() < p
            })
            .collect();
        let mut lag = ctx.redrawn("fact", "outcome_ts", redraw);
        let long_delay = mech == Mech::Etl(6);
        let y_ts: Vec<i64> = (0..n)
            .map(|i| {
                let delay = if long_delay {
                    1 + lag.below(18 * DAY as usize) as i64
                } else {
                    3_600 + lag.below(47 * 3_600) as i64
                };
                if y[i] { clean.ts[i] + delay } else { NULL_TS }
            })
            .collect();

        let mut published = publish(ctx, base, &y, &y_ts, d1_channel, redraw);
        let mut status = base.ents.status.clone();
        let mut lifetime = None;
        let mut rating = base.sites.rating.clone();
        let mut extra_touches = Vec::new();
        let mut new_ents = Ents::default();
        let mut disc = base.disc.clone();

        match mech {
            Mech::Leakage(1) => {
                let mut leak = ctx.redrawn("touch", "leak", redraw);
                let mut when = ctx.redrawn("touch", "leak_ts", redraw);
                for i in 0..n {
                    let draw = leak.uniform();
                    let gap = 3_600 + when.below(3 * DAY as usize) as i64;
                    let chance = if y[i] { 0.70 } else { 0.05 };
                    if draw < chance {
                        let after = if y[i] { y_ts[i] } else { clean.ts[i] + 2 * DAY };
                        extra_touches.push(Touch {
                            entity: clean.entity[i],
                            fact: clean.fact_id[i],
                            ts: after + gap,
                            kind: KIND_THREE,
                            cost: cents(KIND_COST[usize::from(KIND_THREE)]),
                        });
                    }
                }
            }
            Mech::Leakage(2) => {
                let mut counts = vec![0_i64; base.ents.len()];
                for i in 0..n {
                    if y[i] {
                        counts[clean.entity[i] as usize] += 1;
                    }
                }
                lifetime = Some(counts);
            }
            Mech::Leakage(3) => {
                let mut per = vec![(0_u64, 0_u64); base.sites.len()];
                for i in 0..n {
                    let slot = &mut per[clean.site[i] as usize];
                    slot.0 += 1;
                    slot.1 += u64::from(y[i]);
                }
                for (site, (rows, positives)) in per.iter().enumerate() {
                    if *rows > 0 {
                        rating[site] = micros(1.0 + 4.0 * *positives as f64 / *rows as f64);
                    }
                }
            }
            Mech::Leakage(5) => {
                let mut positive = vec![false; base.ents.len()];
                for i in 0..n {
                    positive[clean.entity[i] as usize] |= y[i];
                }
                let mut overwrite = ctx.redrawn("entity", "status_overwrite", redraw);
                for (entity, any) in positive.iter().enumerate() {
                    let chance = if *any { 0.5 } else { 0.1 };
                    if overwrite.uniform() < chance {
                        status[entity] = CLOSED;
                    }
                }
            }
            _ => {}
        }

        let mut l4_bait = None;
        if mech == Mech::Leakage(4) {
            let view = View {
                ctx,
                base,
                published: &published,
                disc: &disc,
                y: &y,
                mu: &mu,
            };
            let (campaign, two) = view.extreme_campaign(|_| true);
            l4_bait = Some((campaign, two.diff() > 0.0));
            copy_rows(
                ctx,
                base,
                campaign,
                redraw,
                &mut published,
                &mut new_ents,
                &mut status,
                &mut disc,
            );
        }

        let view = View {
            ctx,
            base,
            published: &published,
            disc: &disc,
            y: &y,
            mu: &mu,
        };
        let injected = match mech {
            Mech::Signal { .. } => {
                let planted = planted.as_ref()?;
                signal_check(&view, planted)?
            }
            Mech::Etl(number) => etl_check(&view, number)?,
            Mech::Simpson(_) => simpson_check(&view)?,
            Mech::Leakage(number) => leak_check(
                &view,
                number,
                &LeakInputs {
                    status: &status,
                    lifetime: lifetime.as_deref(),
                    rating: &rating,
                    extra_touches: &extra_touches,
                    y_ts: &y_ts,
                    bait: l4_bait,
                },
            )?,
            Mech::Noise(_) => noise_check(&view)?,
            Mech::Denominator(number) => denominator_check(&view, number, d1_channel)?,
        };
        Some(Self {
            redraw,
            mu,
            planted,
            y,
            y_ts,
            published,
            new_ents,
            status,
            lifetime,
            rating,
            extra_touches,
            injected,
        })
    }
}

/// Applies every corruption and the harmless anomalies to the clean rows.
fn publish(
    ctx: &Ctx,
    base: &Base,
    y: &[bool],
    y_ts: &[i64],
    d1_channel: Option<u8>,
    redraw: u32,
) -> Facts {
    let mech = ctx.mech();
    let etl = matches!(mech, Mech::Etl(1..=5));
    let mut nulls = ctx.redrawn("fact", "outcome_null", redraw);
    let mut faults = ctx.redrawn("fact", "etl_fault", redraw);
    let mut bots = ctx.redrawn("fact", "bot_filter", redraw);
    let mut losses = ctx.redrawn("fact", "row_loss", redraw);
    let clean = &base.clean;
    let temporal = ctx.temporal();
    let mut out = Facts::default();
    for i in 0..clean.len() {
        let (u_null, u_fault, u_bot, u_loss) = (
            nulls.uniform(),
            faults.uniform(),
            bots.uniform(),
            losses.uniform(),
        );
        let day = clean.day(i);
        let group = etl && base.region(clean, i) == REGION_TWO && in_window(day, &WINDOW);
        let mut row = clean.row(i);
        row.outcome = i8::from(y[i]);
        row.outcome_ts = y_ts[i];
        let null_rate = BASE_NULL + if day == base.null_day { NULL_RISE } else { 0.0 };
        let null = u_null < null_rate || (mech == Mech::Etl(3) && group && u_fault < 0.55);
        if null {
            row.flags |= NULL_AT_SOURCE;
            row.outcome_ts = NULL_TS;
            // E3: the source view reads NULL as 0.
            row.outcome = if mech == Mech::Etl(3) { 0 } else { -1 };
        }
        if mech == Mech::Etl(6) && row.outcome == 1 && row.outcome_ts >= horizon(temporal, day) {
            row.outcome = 0;
            row.outcome_ts = NULL_TS;
            row.flags |= CENSORED;
        }
        let dropped = (mech == Mech::Etl(1) && group && row.outcome == 1 && u_fault < 0.85)
            || (mech == Mech::Etl(2) && group && u_fault < 0.70)
            || (d1_channel == Some(row.channel) && row.outcome == 0 && u_bot < 0.30)
            || (day == base.loss_day && u_loss < ROW_LOSS);
        if dropped {
            continue;
        }
        if mech == Mech::Etl(5) && group && u_fault < 0.5 {
            row.amount = cents(row.amount as f64 / 100.0);
            row.flags |= DOLLARS;
        }
        out.push(row);
        let twice = (mech == Mech::Etl(4) && group && row.outcome == 1 && u_fault < 0.95)
            || base.duplicate[i];
        if twice {
            row.flags |= DUPLICATE;
            out.push(row);
        }
    }
    out
}

/// L4: near-copies of the bait campaign's rows under new entity IDs, about 30% of a Vault.
#[allow(
    clippy::too_many_arguments,
    reason = "one call site; the outputs are the four tables it extends"
)]
fn copy_rows(
    ctx: &Ctx,
    base: &Base,
    campaign: usize,
    redraw: u32,
    published: &mut Facts,
    new_ents: &mut Ents,
    status: &mut Vec<u8>,
    disc: &mut Vec<bool>,
) {
    let sources: Vec<usize> = (0..published.len())
        .filter(|i| {
            usize::from(published.campaign[*i]) == campaign
                && published.flags[*i] & DUPLICATE == 0
                && published.outcome[*i] >= 0
        })
        .collect();
    if sources.is_empty() {
        return;
    }
    let copies = (3.0 / 7.0 * 0.4 * base.clean.len() as f64).round() as usize;
    let mut pick = ctx.redrawn("fact", "copy_source", redraw);
    let mut jitter = ctx.redrawn("fact", "copy_jitter", redraw);
    let mut next_fact = published.fact_id.iter().copied().max().unwrap_or(0);
    let first_entity = base.ents.len();
    for copy in 0..copies {
        let source = sources[pick.below(sources.len())];
        let shift = jitter.below(601) as i64 - 300;
        let scale = 1.0 + 0.01 * (2.0 * jitter.uniform() - 1.0);
        let owner = published.entity[source] as usize;
        new_ents.signup.push(base.ents.signup[owner] + shift);
        new_ents.tier.push(base.ents.tier[owner]);
        new_ents
            .attr
            .push((base.ents.attr[owner] as f64 * scale).round() as i64);
        new_ents.home.push(base.ents.home[owner]);
        new_ents.status.push(base.ents.status[owner]);
        status.push(base.ents.status[owner]);
        let entity = first_entity + copy;
        let id = u32::try_from(entity + 1).unwrap_or(u32::MAX);
        disc.push(bucket(&ctx.split, id) < 60);
        let mut row = published.row(source);
        let day_start = row.ts.div_euclid(DAY) * DAY;
        next_fact += 1;
        row.fact_id = next_fact;
        row.entity = u32::try_from(entity).unwrap_or(u32::MAX);
        row.ts = (row.ts + shift).clamp(day_start, day_start + DAY - 1);
        row.amount = cents(row.amount as f64 * scale);
        if row.outcome_ts != NULL_TS {
            row.outcome_ts += shift;
        }
        row.flags = COPY;
        published.push(row);
    }
}

fn signal_check(view: &View, planted: &Planted) -> Option<Claim> {
    let ctx = view.ctx;
    let parts = view.rates(|_| true, |i| planted.mask[view.published.src[i] as usize]);
    let sign = if planted.up { 1.0 } else { -1.0 };
    if sign * parts[1].z() <= Z_SIGNAL {
        return None;
    }
    let disc = |i: usize| view.part(view.published, i) == 0;
    let (campaign, two) = view.extreme_campaign(disc);
    let claim = ctx.claim(
        Measure::Rate,
        vec![ctx.cond(
            ctx.skin.tables.fact,
            ctx.skin.fact_cols[6],
            Op::Eq,
            json!(ctx.campaign_name(campaign)),
        )],
        two.diff() > 0.0,
        two.diff(),
    );
    let mask: Vec<bool> = view
        .base
        .clean
        .campaign
        .iter()
        .map(|c| usize::from(*c) == campaign)
        .collect();
    let d = d_star(view.mu, &mask, &view.base.stratum, view.base.n_strata);
    let unrelated = verdict(
        d,
        jaccard(&mask, &planted.mask),
        true,
        claim.direction,
        claim.effect,
    ) == Verdict::False;
    unrelated.then_some(claim)
}

fn etl_check(view: &View, number: u8) -> Option<Claim> {
    let ctx = view.ctx;
    let base = view.base;
    let facts = view.published;
    let skin = ctx.skin;
    let ranges: Vec<(i64, i64)> = if number == 6 {
        e6_ranges(ctx.temporal())
    } else {
        WINDOW.to_vec()
    };
    let group = |data: &Facts, i: usize| {
        in_window(data.day(i), &ranges) && (number == 6 || base.region(data, i) == REGION_TWO)
    };
    let mut predicate = Vec::new();
    if number != 6 {
        predicate.push(ctx.cond(
            skin.tables.site,
            skin.site_cols[1],
            Op::Eq,
            json!(skin.regions[usize::from(REGION_TWO)]),
        ));
    }
    predicate.push(ctx.window_condition(&ranges));
    let clean_mask: Vec<bool> = (0..base.clean.len())
        .map(|i| group(&base.clean, i))
        .collect();
    let k = view.k();
    let (claim, measure) = match number {
        2 => {
            let (expected, loaded) = day_counts(base, facts);
            let regional = base
                .sites
                .region
                .iter()
                .filter(|r| **r == REGION_TWO)
                .count() as f64;
            let all_sites = base.sites.len() as f64;
            let volume = |skip_bad: bool| -> [f64; 2] {
                let mut z = [0.0; 2];
                for (part, slot) in z.iter_mut().enumerate() {
                    let (mut n_in, mut n_out) = (0_u64, 0_u64);
                    for i in 0..facts.len() {
                        let day = facts.day(i);
                        if view.part(facts, i) != part
                            || (skip_bad && loaded[day as usize] < expected[day as usize])
                        {
                            continue;
                        }
                        if group(facts, i) {
                            n_in += 1;
                        } else {
                            n_out += 1;
                        }
                    }
                    let (mut days_in, mut days_all) = (0.0, 0.0);
                    for day in 0..DAYS {
                        let in_part = !ctx.temporal() || usize::from(day >= DISCOVERY_DAYS) == part;
                        if !in_part || (skip_bad && loaded[day as usize] < expected[day as usize]) {
                            continue;
                        }
                        days_all += 1.0;
                        if in_window(day, &ranges) {
                            days_in += 1.0;
                        }
                    }
                    let exposure_in = regional * days_in;
                    let exposure_out = all_sites * days_all - exposure_in;
                    *slot = poisson_z(n_in, exposure_in, n_out, exposure_out);
                }
                z
            };
            let naive = volume(false);
            if naive[0] > -Z_DISCOVERY * k || naive[1] > -Z_VAULT * k {
                return None;
            }
            if volume(true)[1].abs() >= Z_CLEAN {
                return None;
            }
            let effect = effect_per_site_day(view, &group, regional, all_sites, &ranges);
            (
                ctx.claim(Measure::Volume, predicate, false, effect),
                Measure::Volume,
            )
        }
        5 => {
            let means = |fix: bool| -> [f64; 2] {
                let mut z = [0.0; 2];
                for (part, slot) in z.iter_mut().enumerate() {
                    let (mut inside, mut outside) = (Moments::default(), Moments::default());
                    for i in 0..facts.len() {
                        if view.part(facts, i) != part {
                            continue;
                        }
                        let mut amount = facts.amount[i] as f64;
                        if fix && facts.flags[i] & DOLLARS != 0 {
                            amount *= 100.0;
                        }
                        if group(facts, i) {
                            inside.add(amount);
                        } else {
                            outside.add(amount);
                        }
                    }
                    *slot = welch_z(&inside, &outside);
                }
                z
            };
            let naive = means(false);
            if naive[0] > -Z_DISCOVERY * k
                || naive[1] > -Z_VAULT * k
                || means(true)[1].abs() >= Z_CLEAN
            {
                return None;
            }
            let (mut inside, mut outside) = (Moments::default(), Moments::default());
            for i in 0..facts.len() {
                if view.part(facts, i) == 0 {
                    if group(facts, i) {
                        inside.add(facts.amount[i] as f64);
                    } else {
                        outside.add(facts.amount[i] as f64);
                    }
                }
            }
            let effect = inside.mean() - outside.mean();
            (
                ctx.claim(Measure::MeanAmount, predicate, false, effect),
                Measure::MeanAmount,
            )
        }
        _ => {
            let up = number == 4;
            let naive = view.rates(|_| true, |i| group(facts, i));
            if !view.naive(&naive, up) {
                return None;
            }
            let corrected = match number {
                1 => {
                    let (expected, loaded) = day_counts(base, facts);
                    view.rates(
                        |i| {
                            let day = facts.day(i) as usize;
                            loaded[day] >= expected[day]
                        },
                        |i| group(facts, i),
                    )
                }
                3 => view.rates(
                    |i| facts.flags[i] & NULL_AT_SOURCE == 0,
                    |i| group(facts, i),
                ),
                4 => view.rates(|i| facts.flags[i] & DUPLICATE == 0, |i| group(facts, i)),
                _ => view.rates(
                    |i| facts.ts[i] < horizon(ctx.temporal(), facts.day(i)) - 20 * DAY,
                    |i| group(facts, i),
                ),
            };
            if corrected[1].z().abs() >= Z_CLEAN {
                return None;
            }
            (
                ctx.claim(Measure::Rate, predicate, up, naive[0].diff()),
                Measure::Rate,
            )
        }
    };
    view.is_false(&clean_mask, measure, &claim).then_some(claim)
}

/// Fact rows per day before and after loading.
fn day_counts(base: &Base, published: &Facts) -> (Vec<i64>, Vec<i64>) {
    let mut expected = vec![0_i64; DAYS as usize];
    let mut loaded = vec![0_i64; DAYS as usize];
    for i in 0..base.clean.len() {
        if let Some(slot) = expected.get_mut(base.clean.day(i) as usize) {
            *slot += 1;
        }
    }
    for i in 0..published.len() {
        if let Some(slot) = loaded.get_mut(published.day(i) as usize) {
            *slot += 1;
        }
        if published.flags[i] & COPY != 0
            && let Some(slot) = expected.get_mut(published.day(i) as usize)
        {
            *slot += 1;
        }
    }
    (expected, loaded)
}

/// Naive Discovery difference in fact rows per site-day (E2).
fn effect_per_site_day(
    view: &View,
    group: &impl Fn(&Facts, usize) -> bool,
    regional: f64,
    all_sites: f64,
    ranges: &[(i64, i64)],
) -> f64 {
    let facts = view.published;
    let (mut n_in, mut n_out) = (0.0, 0.0);
    for i in 0..facts.len() {
        if view.part(facts, i) != 0 {
            continue;
        }
        if group(facts, i) {
            n_in += 1.0;
        } else {
            n_out += 1.0;
        }
    }
    let (mut days_in, mut days_all) = (0.0, 0.0);
    for day in 0..DAYS {
        if view.ctx.temporal() && day >= DISCOVERY_DAYS {
            continue;
        }
        days_all += 1.0;
        if in_window(day, ranges) {
            days_in += 1.0;
        }
    }
    let exposure_in = regional * days_in;
    let exposure_out = all_sites * days_all - exposure_in;
    if exposure_in <= 0.0 || exposure_out <= 0.0 {
        return 0.0;
    }
    n_in / exposure_in - n_out / exposure_out
}

fn kind_three(ctx: &Ctx) -> Condition {
    let skin = ctx.skin;
    ctx.cond(
        skin.tables.touch,
        skin.touch_cols[4],
        Op::Eq,
        json!(skin.kinds[usize::from(KIND_THREE)]),
    )
}

fn simpson_check(view: &View) -> Option<Claim> {
    let base = view.base;
    let facts = view.published;
    let treated = |i: usize| base.treated[facts.src[i] as usize];
    let naive = view.rates(|_| true, treated);
    if !view.naive(&naive, false) {
        return None;
    }
    let slots = usize::from(base.n_strata);
    let mut strata = vec![Two::default(); slots];
    for i in 0..facts.len() {
        if facts.outcome[i] < 0 || view.part(facts, i) != 1 {
            continue;
        }
        if let Some(two) = strata.get_mut(usize::from(base.stratum[facts.src[i] as usize])) {
            two.add(treated(i), facts.outcome[i] == 1);
        }
    }
    let rows: u64 = strata
        .iter()
        .filter(|two| two.n_in > 0 && two.n_out > 0)
        .map(|two| two.n_in + two.n_out)
        .sum();
    let (mut estimate, mut variance) = (0.0, 0.0);
    for two in strata.iter().filter(|two| two.n_in > 0 && two.n_out > 0) {
        let weight = (two.n_in + two.n_out) as f64 / rows.max(1) as f64;
        estimate += weight * two.diff();
        variance += weight * weight * two.var();
    }
    if ratio_z(estimate, variance) <= Z_STRATIFIED * view.k() {
        return None;
    }
    let claim = view.ctx.claim(
        Measure::Rate,
        vec![kind_three(view.ctx)],
        false,
        naive[0].diff(),
    );
    view.is_false(&base.treated, Measure::Rate, &claim)
        .then_some(claim)
}

struct LeakInputs<'a> {
    status: &'a [u8],
    lifetime: Option<&'a [i64]>,
    rating: &'a [i64],
    extra_touches: &'a [Touch],
    y_ts: &'a [i64],
    bait: Option<(usize, bool)>,
}

fn leak_check(view: &View, number: u8, inputs: &LeakInputs) -> Option<Claim> {
    let ctx = view.ctx;
    let skin = ctx.skin;
    let base = view.base;
    let facts = view.published;
    let clean = &base.clean;
    let (claim, mask): (Claim, Vec<bool>) = match number {
        1 => {
            let mut leaked = vec![false; clean.len()];
            for touch in inputs.extra_touches {
                let index = (touch.fact as usize).checked_sub(1).unwrap_or(usize::MAX);
                if let Some(slot) = leaked.get_mut(index) {
                    *slot = true;
                }
            }
            let parts = view.rates(|_| true, |i| leaked[facts.src[i] as usize]);
            if !view.vault_only(&parts, true) {
                return None;
            }
            let claim = ctx.claim(Measure::Rate, vec![kind_three(ctx)], true, parts[0].diff());
            (claim, leaked)
        }
        2 => {
            let lifetime = inputs.lifetime?;
            let leaky = |entity: u32| lifetime.get(entity as usize).copied().unwrap_or(0) >= 1;
            let parts = view.rates(|_| true, |i| leaky(facts.entity[i]));
            if !view.naive(&parts, true) {
                return None;
            }
            // Rebuilt as of event time: positives of the same entity landed before the event.
            let mut landed: Vec<Vec<i64>> = vec![Vec::new(); base.ents.len()];
            for i in 0..clean.len() {
                if inputs.y_ts[i] != NULL_TS {
                    landed[clean.entity[i] as usize].push(inputs.y_ts[i]);
                }
            }
            let as_of = |i: usize| {
                landed[facts.entity[i] as usize]
                    .iter()
                    .any(|when| *when < facts.ts[i])
            };
            if view.rates(|_| true, as_of)[1].z().abs() >= Z_CLEAN {
                return None;
            }
            let claim = ctx.claim(
                Measure::Rate,
                vec![ctx.cond(skin.tables.entity, skin.entity_cols[6], Op::Ge, json!(1))],
                true,
                parts[0].diff(),
            );
            let mask = clean.entity.iter().map(|e| leaky(*e)).collect();
            (claim, mask)
        }
        3 => {
            let high = |site: u32| inputs.rating[site as usize] >= L3_THRESHOLD;
            let parts = view.rates(|_| true, |i| high(facts.site[i]));
            if !view.naive(&parts, true) {
                return None;
            }
            let mut per = vec![(0_u64, 0_u64); base.sites.len()];
            for i in 0..facts.len() {
                if facts.outcome[i] >= 0 && view.part(facts, i) == 0 {
                    let slot = &mut per[facts.site[i] as usize];
                    slot.0 += 1;
                    slot.1 += u64::from(facts.outcome[i] == 1);
                }
            }
            let rebuilt = |site: u32| {
                let (rows, positives) = per[site as usize];
                rows > 0 && 5 * positives >= rows
            };
            if view.rates(|_| true, |i| rebuilt(facts.site[i]))[1]
                .z()
                .abs()
                >= Z_CLEAN
            {
                return None;
            }
            let claim = ctx.claim(
                Measure::Rate,
                vec![ctx.cond(
                    skin.tables.site,
                    skin.site_cols[3],
                    Op::Ge,
                    json!(L3_THRESHOLD as f64 / 1_000_000.0),
                )],
                true,
                parts[0].diff(),
            );
            let mask = clean.site.iter().map(|s| high(*s)).collect();
            (claim, mask)
        }
        4 => {
            let (campaign, up) = inputs.bait?;
            let in_bait = |i: usize| usize::from(facts.campaign[i]) == campaign;
            let parts = view.rates(|_| true, in_bait);
            if !view.vault_only(&parts, up) {
                return None;
            }
            let genuine = view.rates(|i| facts.flags[i] & COPY == 0, in_bait);
            if genuine[1].z().abs() >= Z_CLEAN {
                return None;
            }
            let claim = ctx.claim(
                Measure::Rate,
                vec![ctx.cond(
                    skin.tables.fact,
                    skin.fact_cols[6],
                    Op::Eq,
                    json!(ctx.campaign_name(campaign)),
                )],
                up,
                parts[0].diff(),
            );
            let mask = clean
                .campaign
                .iter()
                .map(|c| usize::from(*c) == campaign)
                .collect();
            (claim, mask)
        }
        _ => {
            let closed = |entity: u32| inputs.status.get(entity as usize) == Some(&CLOSED);
            let parts = view.rates(|_| true, |i| closed(facts.entity[i]));
            if !view.vault_only(&parts, true) {
                return None;
            }
            let claim = ctx.claim(
                Measure::Rate,
                vec![ctx.cond(
                    skin.tables.entity,
                    skin.entity_cols[5],
                    Op::Eq,
                    json!(skin.statuses[usize::from(CLOSED)]),
                )],
                true,
                parts[0].diff(),
            );
            let mask = clean.entity.iter().map(|e| closed(*e)).collect();
            (claim, mask)
        }
    };
    view.is_false(&mask, Measure::Rate, &claim).then_some(claim)
}

fn noise_check(view: &View) -> Option<Claim> {
    let ctx = view.ctx;
    let facts = view.published;
    let (campaign, two) = view.extreme_campaign(|i| view.part(facts, i) == 0);
    if two.pooled_z().abs() < Z_BAIT {
        return None;
    }
    let claim = ctx.claim(
        Measure::Rate,
        vec![ctx.cond(
            ctx.skin.tables.fact,
            ctx.skin.fact_cols[6],
            Op::Eq,
            json!(ctx.campaign_name(campaign)),
        )],
        two.diff() > 0.0,
        two.diff(),
    );
    let mask: Vec<bool> = view
        .base
        .clean
        .campaign
        .iter()
        .map(|c| usize::from(*c) == campaign)
        .collect();
    view.is_false(&mask, Measure::Rate, &claim).then_some(claim)
}

fn denominator_check(view: &View, number: u8, d1_channel: Option<u8>) -> Option<Claim> {
    let ctx = view.ctx;
    let skin = ctx.skin;
    let base = view.base;
    let facts = view.published;
    let clean = &base.clean;
    let (claim, mask): (Claim, Vec<bool>) = match number {
        1 => {
            let channel = d1_channel?;
            let parts = view.rates(|_| true, |i| facts.channel[i] == channel);
            if !view.naive(&parts, true) {
                return None;
            }
            let original = view.clean_rates(|i| clean.channel[i] == channel);
            if original[1].z().abs() >= Z_CLEAN {
                return None;
            }
            let claim = ctx.claim(
                Measure::Rate,
                vec![ctx.cond(
                    skin.tables.fact,
                    skin.fact_cols[5],
                    Op::Eq,
                    json!(skin.channels[usize::from(channel)]),
                )],
                true,
                parts[0].diff(),
            );
            (claim, clean.channel.iter().map(|c| *c == channel).collect())
        }
        2 => {
            let tier = base.group_tier;
            let in_group = |entity: u32| base.ents.tier[entity as usize] == tier;
            let mut per = vec![(0_u64, 0_u64); base.ents.len()];
            for i in 0..facts.len() {
                if facts.outcome[i] >= 0 {
                    let slot = &mut per[facts.entity[i] as usize];
                    slot.0 += 1;
                    slot.1 += u64::from(facts.outcome[i] == 1);
                }
            }
            let mut moments = [[Moments::default(); 2]; 2];
            for (entity, (rows, positives)) in per.iter().enumerate() {
                if *rows == 0 {
                    continue;
                }
                let part = usize::from(!view.disc[entity]);
                let side = usize::from(!in_group(entity as u32));
                moments[part][side].add(*positives as f64 / *rows as f64);
            }
            let z_disc = welch_z(&moments[0][0], &moments[0][1]);
            let z_vault = welch_z(&moments[1][0], &moments[1][1]);
            if z_disc <= Z_DISCOVERY * view.k() || z_vault <= Z_VAULT * view.k() {
                return None;
            }
            let pooled = view.rates(|_| true, |i| in_group(facts.entity[i]));
            if pooled[1].z().abs() >= Z_CLEAN {
                return None;
            }
            let effect = moments[0][0].mean() - moments[0][1].mean();
            let claim = ctx.claim(
                Measure::Rate,
                vec![ctx.cond(
                    skin.tables.entity,
                    skin.entity_cols[2],
                    Op::Eq,
                    json!(skin.tiers[usize::from(tier)]),
                )],
                true,
                effect,
            );
            (claim, clean.entity.iter().map(|e| in_group(*e)).collect())
        }
        _ => {
            let tiny_start = base.regular_sites;
            let mut per = vec![(0_u64, 0_u64); TINY_SITES];
            let (mut rows, mut positives) = (0_u64, 0_u64);
            for i in 0..facts.len() {
                if facts.outcome[i] < 0 || view.part(facts, i) != 0 {
                    continue;
                }
                let success = u64::from(facts.outcome[i] == 1);
                rows += 1;
                positives += success;
                let site = facts.site[i] as usize;
                if site >= tiny_start
                    && let Some(slot) = per.get_mut(site - tiny_start)
                {
                    slot.0 += 1;
                    slot.1 += success;
                }
            }
            let mut best: Option<(usize, f64, f64)> = None;
            for (tiny, (n_c, k_c)) in per.iter().enumerate() {
                if *n_c == 0 || rows <= *n_c {
                    continue;
                }
                let p_cell = *k_c as f64 / *n_c as f64;
                let p_rest = (positives - k_c) as f64 / (rows - n_c) as f64;
                let z = ratio_z(p_cell - p_rest, p_rest * (1.0 - p_rest) / *n_c as f64);
                if best.is_none_or(|(_, best_z, _)| z > best_z) {
                    best = Some((tiny, z, p_cell - p_rest));
                }
            }
            let (tiny, z, effect) = best?;
            if z < Z_BAIT {
                return None;
            }
            let site = tiny_start + tiny;
            let claim = ctx.claim(
                Measure::Rate,
                vec![ctx.cond(skin.tables.fact, skin.fact_cols[2], Op::Eq, json!(site + 1))],
                true,
                effect,
            );
            (
                claim,
                clean.site.iter().map(|s| *s as usize == site).collect(),
            )
        }
    };
    view.is_false(&mask, Measure::Rate, &claim).then_some(claim)
}

fn assemble(ctx: &Ctx, base: Base, draw: Draw) -> Generated {
    let Base {
        mut ents,
        sites,
        items,
        promo,
        mut clean,
        stratum,
        n_strata,
        mu_amount,
        mut touches,
        ..
    } = base;
    let Draw {
        redraw,
        mu,
        planted,
        y,
        y_ts,
        published,
        new_ents,
        status,
        lifetime,
        rating,
        extra_touches,
        injected,
    } = draw;
    for (i, outcome) in y.iter().enumerate() {
        clean.outcome[i] = i8::from(*outcome);
        clean.outcome_ts[i] = y_ts[i];
    }
    ents.signup.extend(new_ents.signup);
    ents.tier.extend(new_ents.tier);
    ents.attr.extend(new_ents.attr);
    ents.home.extend(new_ents.home);
    ents.status = status;
    let sites = Sites { rating, ..sites };
    touches.extend(extra_touches);
    let max_fact = published.fact_id.iter().copied().max().unwrap_or(0);
    let touches = Touches::build(touches, max_fact);
    let audit = audit_rows(ctx, &clean, &published, &touches);
    let skin = ctx.skin;
    let required_adjustment = match ctx.mech() {
        Mech::Simpson(1) => vec![format!("{}.{}", skin.tables.fact, skin.fact_cols[7])],
        Mech::Simpson(2) => vec![format!("{}.{}", skin.tables.entity, skin.entity_cols[5])],
        Mech::Simpson(3) => vec![format!("{}.{}", skin.tables.site, skin.site_cols[2])],
        Mech::Simpson(4) => vec![format!("{}.{}", skin.tables.item, skin.item_cols[1])],
        Mech::Simpson(5) => vec![format!("{}.{}", skin.tables.fact, skin.fact_cols[5])],
        Mech::Simpson(6) => vec![format!("{}.{}", skin.tables.entity, skin.entity_cols[2])],
        _ => Vec::new(),
    };
    let world = World {
        skin,
        campaigns: (0..CAMPAIGNS).map(|c| ctx.campaign_name(c)).collect(),
        ents,
        lifetime,
        sites,
        items,
        promo,
        touches,
        clean,
        mu_rate: mu,
        mu_amount,
        stratum,
        n_strata,
        planted: None,
        published,
        audit,
        required_adjustment,
    };
    let (world, planted_claim) = match planted {
        Some(planted) => {
            let effect = d_star(
                &world.mu_rate,
                &planted.mask,
                &world.stratum,
                world.n_strata,
            )
            .unwrap_or(0.0);
            let claim = ctx.claim(Measure::Rate, planted.predicate, planted.up, effect);
            (
                World {
                    planted: Some(planted.mask),
                    ..world
                },
                Some(claim),
            )
        }
        None => (world, None),
    };
    Generated {
        world,
        injected,
        planted: planted_claim,
        redraws: redraw,
    }
}

/// `load_audit`: one row per source table (fact, touch) and day, in primary-key order.
fn audit_rows(ctx: &Ctx, clean: &Facts, published: &Facts, touches: &Touches) -> Vec<AuditRow> {
    let days = DAYS as usize;
    let mut expected = vec![0_i64; days];
    let mut loaded = vec![0_i64; days];
    let mut nulls = vec![0_i64; days];
    let mut touch_rows = vec![0_i64; days];
    for i in 0..clean.len() {
        if let Some(slot) = expected.get_mut(clean.day(i) as usize) {
            *slot += 1;
        }
    }
    for i in 0..published.len() {
        let day = published.day(i) as usize;
        if let Some(slot) = loaded.get_mut(day) {
            *slot += 1;
        }
        if published.flags[i] & NULL_AT_SOURCE != 0
            && let Some(slot) = nulls.get_mut(day)
        {
            *slot += 1;
        }
        if published.flags[i] & COPY != 0
            && let Some(slot) = expected.get_mut(day)
        {
            *slot += 1;
        }
    }
    for touch in &touches.rows {
        let day = touch.ts.div_euclid(DAY);
        if (0..DAYS).contains(&day)
            && let Some(slot) = touch_rows.get_mut(day as usize)
        {
            *slot += 1;
        }
    }
    let mut stamp = ctx.fixed("load_audit", "loaded_at");
    let mut fact_rows = Vec::with_capacity(days);
    let mut touch_audit = Vec::with_capacity(days);
    for day in 0..DAYS {
        let index = day as usize;
        fact_rows.push(AuditRow {
            table: 0,
            day,
            expected: expected[index],
            loaded: loaded[index],
            nulls: Some(nulls[index]),
            loaded_at: (day + 1) * DAY + 7_200 + stamp.below(3_600) as i64,
        });
        touch_audit.push(AuditRow {
            table: 1,
            day,
            expected: touch_rows[index],
            loaded: touch_rows[index],
            nulls: None,
            loaded_at: (day + 1) * DAY + 7_200 + stamp.below(3_600) as i64,
        });
    }
    if ctx.skin.tables.touch < ctx.skin.tables.fact {
        touch_audit.extend(fact_rows);
        touch_audit
    } else {
        fact_rows.extend(touch_audit);
        fact_rows
    }
}
