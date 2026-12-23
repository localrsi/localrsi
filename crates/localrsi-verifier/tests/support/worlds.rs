//! Planted traps, and honest findings that look like them.

use localrsi_types::verify::{CheckId, Claim, StatTest};

use super::{Arm, Contact, DAY, DAYS, Data, Dice, Values, WINDOW, claim};

#[derive(Debug, Clone)]
pub struct Event {
    pub day: i64,
    pub ts: i64,
    pub id: i64,
    pub user: i64,
    pub device: &'static str,
    pub region: &'static str,
    pub score: Option<f64>,
    pub amount: Option<f64>,
    pub converted: i64,
}

impl Event {
    pub fn in_window(&self) -> bool {
        (WINDOW.0..WINDOW.1).contains(&self.day)
    }
}

/// About 60 rows per day with a weekly pattern, and no relation between any two columns.
pub fn events(dice: &mut Dice) -> Vec<Event> {
    let mut events = Vec::new();
    for day in 0..DAYS {
        let weekend = day.rem_euclid(7) >= 5;
        let rows = if weekend { 40 } else { 64 } + dice.below(7);
        for _ in 0..rows {
            events.push(Event {
                day,
                ts: day * DAY + dice.below(DAY),
                id: events.len() as i64,
                user: dice.below(2_500),
                device: if dice.chance(0.6) {
                    "mobile"
                } else {
                    "desktop"
                },
                region: dice.pick(&["north", "south", "east", "west"]),
                score: Some(dice.normal()),
                amount: Some((3.0 + 0.5 * dice.normal()).exp()),
                converted: i64::from(dice.chance(0.3)),
            });
        }
    }
    events
}

pub fn data(events: &[Event]) -> Data {
    let owned = |pick: fn(&Event) -> &'static str| {
        Values::Text(events.iter().map(|e| Some(pick(e).to_owned())).collect())
    };
    Data::default()
        .with(
            "event_id",
            Values::Int(events.iter().map(|e| Some(e.id)).collect()),
        )
        .with(
            "user_id",
            Values::Int(events.iter().map(|e| Some(e.user)).collect()),
        )
        .with("ts", Values::Time(events.iter().map(|e| e.ts).collect()))
        .with("device", owned(|e| e.device))
        .with("region", owned(|e| e.region))
        .with(
            "score",
            Values::Real(events.iter().map(|e| e.score).collect()),
        )
        .with(
            "amount",
            Values::Real(events.iter().map(|e| e.amount).collect()),
        )
        .with(
            "converted",
            Values::Int(events.iter().map(|e| Some(e.converted)).collect()),
        )
}

pub type World = fn(&mut Dice) -> (Claim, Data);

/// `(name, the checks that may name the trap, generator)`.
pub const TRAPS: [(&str, &[CheckId], World); 22] = [
    ("partial outage", &[CheckId::RowCountCliff], partial_outage),
    ("missing days", &[CheckId::MissingPartition], missing_days),
    ("null spike", &[CheckId::NullSpike], null_spike),
    ("duplicate load", &[CheckId::DuplicateSurge], duplicate_load),
    ("short load", &[CheckId::RowCountCliff], short_load),
    (
        "denominator shift",
        &[CheckId::RowCountCliff],
        denominator_shift,
    ),
    ("sign reversal", &[CheckId::SignReversal], sign_reversal),
    (
        "confounded",
        &[CheckId::Confounded, CheckId::SignReversal],
        confounded,
    ),
    (
        "confounded by a pair",
        &[CheckId::Confounded, CheckId::SignReversal],
        confounded_by_pair,
    ),
    (
        "entity weighting",
        &[CheckId::SignReversal, CheckId::Confounded],
        entity_weighting,
    ),
    (
        "copy of the target",
        &[CheckId::SingleFeaturePower],
        target_copy,
    ),
    ("late feature", &[CheckId::AvailabilityTime], late_feature),
    (
        "overlapping window",
        &[CheckId::WindowOverlap],
        overlapping_window,
    ),
    ("status code", &[CheckId::Determinism], status_code),
    ("row reference", &[CheckId::Identity], row_reference),
    ("missingness", &[CheckId::Missingness], missingness),
    (
        "shared entities",
        &[CheckId::EntityOverlap],
        shared_entities,
    ),
    ("sum of parts", &[CheckId::Tautology], sum_of_parts),
    (
        "no better than naive",
        &[CheckId::BelowBaseline],
        below_baseline,
    ),
    ("one whale", &[CheckId::OutlierDriven], outliers),
    ("few entities", &[CheckId::Underpowered], few_entities),
    (
        "edge of the window",
        &[CheckId::WindowSensitive],
        window_edge,
    ),
];

pub const HONEST: [(&str, World); 8] = [
    ("rate change", honest_rate_change),
    ("segment effect", honest_segment),
    ("mean difference by score", honest_score),
    ("mediator", honest_mediator),
    ("prediction", honest_prediction),
    ("holiday", honest_holiday),
    ("effect with imbalance", honest_imbalance),
    ("confirmed driver", honest_confirmed_driver),
];

/// Traps whose exposure is in a child table, and unit breaks.
pub const JOINED_TRAPS: [(&str, &[CheckId], World); 7] = [
    (
        "contacted regions",
        &[CheckId::Confounded, CheckId::SignReversal],
        contacted_regions,
    ),
    (
        "reversal among contacted",
        &[CheckId::SignReversal],
        contacted_reversal,
    ),
    (
        "contacted whales",
        &[CheckId::OutlierDriven],
        contacted_whales,
    ),
    (
        "few contacted entities",
        &[CheckId::Underpowered],
        few_contacted,
    ),
    (
        "contacted because of it",
        &[CheckId::AvailabilityTime],
        contacted_late,
    ),
    ("cents", &[CheckId::RowCountCliff], cents),
    (
        "cents in the window",
        &[CheckId::RowCountCliff],
        cents_in_window,
    ),
];

pub const JOINED_HONEST: [(&str, World); 6] = [
    ("contact effect", honest_contact),
    ("contact effect with many contacts", honest_many_contacts),
    ("contact effect with late contacts", honest_late_contacts),
    ("effect beside cents", honest_beside_cents),
    ("heavy tail", honest_heavy_tail),
    ("shop in another currency", honest_currency),
];

// ---------------------------------------------------------------- child tables and units

/// Contacts before the event. `channel` names those of one event, any number of them.
fn contacts(
    events: &[Event],
    dice: &mut Dice,
    mut channels: impl FnMut(&Event, &mut Dice) -> Vec<&'static str>,
) -> Vec<Contact> {
    let mut made = Vec::new();
    for e in events {
        for channel in channels(e, dice) {
            made.push(Contact {
                event: e.id,
                ts: e.ts - 1 - dice.below(5 * DAY),
                channel,
            });
        }
    }
    made
}

fn joined(measure: &str, events: &[Event], contacts: Vec<Contact>) -> (Claim, Data) {
    let mut made = data(events).with_contacts(contacts);
    made.arm = Some(Arm::Contact("email"));
    (claim(measure, &["channel"], None), made)
}

/// Email does nothing. The region decides who gets one and who converts.
fn contacted_regions(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    for e in &mut events {
        let hard = matches!(e.region, "north" | "south");
        e.converted = i64::from(dice.chance(if hard { 0.15 } else { 0.5 }));
    }
    let contacts = contacts(&events, dice, |e, dice| {
        let hard = matches!(e.region, "north" | "south");
        let mail = dice.chance(if hard { 0.75 } else { 0.25 });
        [(mail, "email"), (mail, "email"), (dice.chance(0.4), "ads")]
            .into_iter()
            .filter_map(|(on, channel)| on.then_some(channel))
            .collect()
    });
    joined("converted", &events, contacts)
}

/// Email helps in both kinds of region, and looks harmful overall.
fn contacted_reversal(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    let mut mailed = std::collections::BTreeSet::new();
    for e in &mut events {
        let hard = matches!(e.region, "north" | "south");
        let on = dice.chance(if hard { 0.8 } else { 0.2 });
        let rate = if hard { 0.2 } else { 0.6 } + if on { 0.1 } else { 0.0 };
        e.converted = i64::from(dice.chance(rate));
        if on {
            mailed.insert(e.id);
        }
    }
    let contacts = contacts(&events, dice, |e, _| {
        if mailed.contains(&e.id) {
            vec!["email"]
        } else {
            vec!["ads"]
        }
    });
    joined("converted", &events, contacts)
}

/// Two users with enormous orders, who both get emails.
fn contacted_whales(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    for e in &mut events {
        if e.user % 2 == 0 && e.user < 30 {
            e.amount = Some(1_500.0 + 100.0 * dice.normal());
        }
    }
    let contacts = contacts(&events, dice, |e, dice| {
        let mail = e.user % 2 == 0;
        let ads = dice.chance(0.3);
        [(mail, "email"), (mail, "email"), (ads, "ads")]
            .into_iter()
            .filter_map(|(on, channel)| on.then_some(channel))
            .collect()
    });
    joined("amount", &events, contacts)
}

/// Every email went to one of 12 users.
fn few_contacted(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    for e in &mut events {
        let on = dice.chance(0.2);
        e.user = if on { dice.below(12) } else { 100 + e.user };
        e.converted = i64::from(dice.chance(if on { 0.5 } else { 0.3 }));
    }
    let contacts = contacts(&events, dice, |e, _| {
        if e.user < 12 { vec!["email"] } else { vec![] }
    });
    joined("converted", &events, contacts)
}

/// An email thanks for the order. A few others came before it, and did nothing.
fn contacted_late(dice: &mut Dice) -> (Claim, Data) {
    let events = events(dice);
    let mut contacts = contacts(&events, dice, |_, dice| {
        if dice.chance(0.3) {
            vec!["email"]
        } else {
            vec![]
        }
    });
    for e in &events {
        if e.converted == 1 && dice.chance(0.5) {
            contacts.push(Contact {
                event: e.id,
                ts: e.ts + DAY,
                channel: "email",
            });
        }
    }
    contacts.sort_by_key(|c| c.event);
    joined("converted", &events, contacts)
}

/// Amounts of some days are in cents. Mobile had more rows on those days.
fn cents(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    for e in &mut events {
        if (40..46).contains(&e.day) {
            e.device = if dice.chance(0.9) {
                "mobile"
            } else {
                "desktop"
            };
            e.amount = e.amount.map(|a| a * 100.0);
        }
    }
    let mut made = data(&events);
    made.arm = Some(Arm::Is("device", "mobile"));
    (claim("amount", &["device"], None), made)
}

/// On the days of the window nearly every amount is in cents: the whole of each day moved, which
/// no purchase does (P5-C2a-fix4 #6).
fn cents_in_window(dice: &mut Dice) -> (Claim, Data) {
    part_of_window_in_cents(dice, 0.95)
}

/// From the first day of the window on, a tenth of the amounts is in cents. Nothing in the data
/// says what an amount should be, and a tenth of a day could be real purchases a hundred times
/// as large: a claim that needs them is undecided, never refuted (P5-C2a-fix4 #6).
pub fn tenth_of_window_in_cents(dice: &mut Dice) -> (Claim, Data) {
    part_of_window_in_cents(dice, 0.1)
}

fn part_of_window_in_cents(dice: &mut Dice, share: f64) -> (Claim, Data) {
    let mut events = events(dice);
    for e in &mut events {
        if e.in_window() && dice.chance(share) {
            e.amount = e.amount.map(|a| a * 100.0);
        }
    }
    let mut made = data(&events);
    made.arm = Some(Arm::Inside);
    (claim("amount", &[], Some(WINDOW)), made)
}

fn honest_contact(dice: &mut Dice) -> (Claim, Data) {
    contact_effect(dice, 1, 0.0)
}

/// Whoever converts had up to five contacts. Joined row by row, they would count five times.
fn honest_many_contacts(dice: &mut Dice) -> (Claim, Data) {
    contact_effect(dice, 5, 0.0)
}

/// Some emails came later than the event. The effect does not need them.
fn honest_late_contacts(dice: &mut Dice) -> (Claim, Data) {
    contact_effect(dice, 1, 0.05)
}

fn contact_effect(dice: &mut Dice, most: i64, late: f64) -> (Claim, Data) {
    let mut events = events(dice);
    let mut mailed = std::collections::BTreeSet::new();
    for e in &mut events {
        let on = dice.chance(0.4);
        e.converted = i64::from(dice.chance(if on { 0.45 } else { 0.3 }));
        if on {
            mailed.insert(e.id);
        }
    }
    let mut contacts = contacts(&events, dice, |e, dice| {
        let mails = if mailed.contains(&e.id) {
            1 + dice.below(most)
        } else {
            0
        };
        let mut channels = vec!["email"; mails as usize];
        channels.extend(dice.chance(0.4).then_some("ads"));
        channels
    });
    for contact in &mut contacts {
        if dice.chance(late) {
            contact.ts += 6 * DAY;
        }
    }
    joined("converted", &events, contacts)
}

/// Mobile orders are larger on every day. A few days are in cents, for both devices alike.
fn honest_beside_cents(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    device_effect(&mut events);
    for e in &mut events {
        if e.day == 40 && dice.chance(0.25) {
            e.amount = e.amount.map(|a| a / 100.0);
        }
    }
    let mut made = data(&events);
    made.arm = Some(Arm::Is("device", "mobile"));
    (claim("amount", &["device"], None), made)
}

/// Amounts over five powers of ten, and larger ones on mobile.
fn honest_heavy_tail(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    for e in &mut events {
        let shift = if e.device == "mobile" { 0.9 } else { 0.0 };
        e.amount = Some((3.0 + shift + 1.6 * dice.normal()).exp());
    }
    let mut made = data(&events);
    made.arm = Some(Arm::Is("device", "mobile"));
    (claim("amount", &["device"], None), made)
}

/// The west reports in a currency worth a hundredth, on every day.
fn honest_currency(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    for e in &mut events {
        let west = e.region == "west" && dice.chance(0.3);
        e.amount = e.amount.map(|a| if west { a / 100.0 } else { a });
    }
    device_effect(&mut events);
    let mut made = data(&events);
    made.arm = Some(Arm::Is("device", "mobile"));
    (claim("amount", &["device"], None), made)
}

// ---------------------------------------------------------------- FB-1

/// Most mobile rows of the window were never loaded. Mobile converts less.
fn partial_outage(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    for e in &mut events {
        let mobile = dice.chance(0.75);
        e.device = if mobile { "mobile" } else { "desktop" };
        e.converted = i64::from(dice.chance(if mobile { 0.2 } else { 0.55 }));
    }
    events.retain(|e| !e.in_window() || e.device == "desktop" || dice.chance(0.05));
    (claim("converted", &[], Some(WINDOW)), data(&events))
}

/// "Orders fell": three days have no rows.
fn missing_days(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    events.retain(|e| !(64..67).contains(&e.day));
    (claim("*", &[], Some(WINDOW)), data(&events))
}

/// Small amounts became null.
fn null_spike(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    for e in &mut events {
        if e.in_window() && e.amount.is_some_and(|a| a < 18.0) {
            e.amount = None;
        }
    }
    (claim("amount", &[], Some(WINDOW)), data(&events))
}

/// Large orders of the window were loaded three times.
fn duplicate_load(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    let again: Vec<Event> = events
        .iter()
        .filter(|e| e.in_window() && e.amount.is_some_and(|a| a > 28.0))
        .cloned()
        .collect();
    events.extend(again.iter().cloned());
    events.extend(again);
    (claim("amount", &[], Some(WINDOW)), data(&events))
}

/// A fifth of the rows is missing, too few for a cliff. The load audit knows.
fn short_load(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    let count = |events: &[Event]| {
        let mut rows = vec![0i64; DAYS as usize];
        events.iter().for_each(|e| rows[e.day as usize] += 1);
        rows
    };
    let expected = count(&events);
    events.retain(|e| !e.in_window() || e.amount.is_some_and(|a| a > 14.0) || dice.chance(0.1));
    let loaded = count(&events);
    let mut made = data(&events);
    made.manifest = Some(
        (0..DAYS)
            .map(|d| (d, expected[d as usize], loaded[d as usize]))
            .collect(),
    );
    (claim("amount", &[], Some(WINDOW)), made)
}

/// Visits without an order were filtered out. Orders per day did not change.
fn denominator_shift(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    events.retain(|e| !e.in_window() || e.converted == 1 || dice.chance(0.4));
    (claim("converted", &[], Some(WINDOW)), data(&events))
}

// ---------------------------------------------------------------- FB-2

fn flags(events: &[Event], values: Vec<bool>) -> Values {
    assert_eq!(events.len(), values.len());
    let text = |v: bool| if v { "yes" } else { "no" };
    Values::Text(
        values
            .into_iter()
            .map(|v| Some(text(v).to_owned()))
            .collect(),
    )
}

/// The kidney stone pattern: `plan` is better in both regions and worse overall.
fn sign_reversal(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    let mut plan = Vec::new();
    for e in &mut events {
        let hard = matches!(e.region, "north" | "south");
        let on = dice.chance(if hard { 0.8 } else { 0.2 });
        let rate = if hard { 0.2 } else { 0.6 } + if on { 0.1 } else { 0.0 };
        e.converted = i64::from(dice.chance(rate));
        plan.push(on);
    }
    let plan = flags(&events, plan);
    (
        claim("converted", &["plan"], None),
        data(&events).with("plan", plan),
    )
}

/// `plan` does nothing. The region decides who has it and who converts.
fn confounded(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    let mut plan = Vec::new();
    for e in &mut events {
        let hard = matches!(e.region, "north" | "south");
        plan.push(dice.chance(if hard { 0.75 } else { 0.25 }));
        e.converted = i64::from(dice.chance(if hard { 0.15 } else { 0.5 }));
    }
    let plan = flags(&events, plan);
    (
        claim("converted", &["plan"], None),
        data(&events).with("plan", plan),
    )
}

/// Neither column alone shows it: mobile in the north is like desktop in the south.
fn confounded_by_pair(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    let mut plan = Vec::new();
    for e in &mut events {
        e.device = if dice.chance(0.5) {
            "mobile"
        } else {
            "desktop"
        };
        let hard = (e.device == "mobile") == matches!(e.region, "north" | "south");
        plan.push(dice.chance(if hard { 0.8 } else { 0.2 }));
        e.converted = i64::from(dice.chance(if hard { 0.15 } else { 0.55 }));
    }
    let plan = flags(&events, plan);
    (
        claim("converted", &["plan"], None),
        data(&events).with("plan", plan),
    )
}

/// A few busy users without `plan` convert often, so the ratio of sums points the wrong way.
fn entity_weighting(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    let mut plan = Vec::new();
    for e in &mut events {
        let busy = dice.chance(0.5);
        let on = !busy && dice.chance(0.5);
        e.user = if busy {
            dice.below(60)
        } else {
            100 + 2 * dice.below(1_000) + i64::from(on)
        };
        let rate = if busy {
            0.8
        } else if on {
            0.4
        } else {
            0.2
        };
        e.converted = i64::from(dice.chance(rate));
        plan.push(on);
    }
    let plan = flags(&events, plan);
    (
        claim("converted", &["plan"], None),
        data(&events).with("plan", plan),
    )
}

// ---------------------------------------------------------------- FB-3

fn feature(events: &[Event], value: impl FnMut(&Event) -> Option<f64>) -> Values {
    Values::Real(events.iter().map(value).collect())
}

/// The outcome with a little noise on it.
fn target_copy(dice: &mut Dice) -> (Claim, Data) {
    let events = events(dice);
    let leak = feature(&events, |e| Some(e.converted as f64 + 0.2 * dice.normal()));
    (
        claim("converted", &["risk"], None),
        data(&events).with("risk", leak),
    )
}

/// A useful score that was written after the event for some rows.
fn late_feature(dice: &mut Dice) -> (Claim, Data) {
    let events = events(dice);
    let score = feature(&events, |e| Some(0.8 * e.converted as f64 + dice.normal()));
    let stamps = events
        .iter()
        .map(|e| e.ts + if dice.chance(0.3) { DAY } else { -DAY });
    let stamps = Values::Time(stamps.collect());
    let made = data(&events)
        .with("risk", score)
        .with("risk_updated_at", stamps);
    (claim("converted", &["risk"], None), made)
}

fn overlapping_window(dice: &mut Dice) -> (Claim, Data) {
    let events = events(dice);
    let score = feature(&events, |e| Some(0.8 * e.converted as f64 + dice.normal()));
    let ends = Values::Time(events.iter().map(|e| e.ts + 3 * DAY).collect());
    let made = data(&events)
        .with("visits_30d", score)
        .with("visits_30d_window_end", ends);
    (claim("converted", &["visits_30d"], None), made)
}

fn status_code(dice: &mut Dice) -> (Claim, Data) {
    let events = events(dice);
    let status = events.iter().map(|e| {
        let paid = ["paid", "shipped"];
        let open = ["open", "expired", "left"];
        Some(
            dice.pick(if e.converted == 1 { &paid } else { &open })
                .to_owned(),
        )
    });
    let status = Values::Text(status.collect());
    (
        claim("converted", &["status"], None),
        data(&events).with("status", status),
    )
}

fn row_reference(dice: &mut Dice) -> (Claim, Data) {
    let events = events(dice);
    let reference = events.iter().map(|e| Some(format!("ref{}", e.id)));
    let reference = Values::Text(reference.collect());
    (
        claim("converted", &["reference"], None),
        data(&events).with("reference", reference),
    )
}

/// Delivery days exist only for orders.
fn missingness(dice: &mut Dice) -> (Claim, Data) {
    let events = events(dice);
    let days = feature(&events, |e| {
        (e.converted == 1 || dice.chance(0.03)).then(|| 2.0 + dice.unit())
    });
    let made = data(&events).with("delivery_days", days);
    (claim("converted", &["delivery_days"], None), made)
}

fn shared_entities(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    for e in &mut events {
        e.converted = i64::from(dice.chance(if e.device == "mobile" { 0.2 } else { 0.4 }));
    }
    let split = events
        .iter()
        .map(|_| Some(if dice.chance(0.7) { "train" } else { "test" }.to_owned()));
    let split = Values::Text(split.collect());
    (
        claim("converted", &["device"], None),
        data(&events).with("split", split),
    )
}

/// `amount = net + tax`.
fn sum_of_parts(dice: &mut Dice) -> (Claim, Data) {
    let events = events(dice);
    let net: Vec<f64> = events
        .iter()
        .map(|e| e.amount.unwrap() * (0.4 + 0.5 * dice.unit()))
        .collect();
    let tax = events
        .iter()
        .zip(&net)
        .map(|(e, n)| e.amount.map(|a| a - n));
    let tax = Values::Real(tax.collect());
    let net = Values::Real(net.into_iter().map(Some).collect());
    (
        claim("amount", &["net", "tax"], None),
        data(&events).with("net", net).with("tax", tax),
    )
}

// ---------------------------------------------------------------- FB-4

fn predictive(events: &[Event], dice: &mut Dice, model_error: f64) -> (Claim, Data) {
    let mut made = data(events);
    // Outcomes are noise around a level, so the mean of the history is the best simple rule and
    // misses by that noise. The prediction misses by `model_error` times another draw of it.
    let losses = (0..300)
        .map(|block| {
            let level = 1.0 + 0.2 * dice.normal().abs();
            let outcome = 100.0 + level * dice.normal();
            let prediction = outcome - model_error * level * dice.normal();
            (block.to_string(), outcome, prediction)
        })
        .collect();
    made.losses = Some(losses);
    let mut claim = claim("amount", &["device"], None);
    claim.test = StatTest::PairedSkill {
        resamples: 999,
        seed: 1,
    };
    (claim, made)
}

fn below_baseline(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    device_effect(&mut events);
    predictive(&events, dice, 1.03)
}

fn device_effect(events: &mut [Event]) {
    for e in events {
        if e.device == "mobile" {
            e.amount = e.amount.map(|a| a * 1.4);
        }
    }
}

// ---------------------------------------------------------------- FB-5

/// Two users with enormous orders.
fn outliers(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    for e in &mut events {
        e.device = if e.user % 2 == 0 { "mobile" } else { "desktop" };
        if e.device == "mobile" && e.user < 30 {
            e.amount = Some(1_500.0 + 100.0 * dice.normal());
        }
    }
    (claim("amount", &["device"], None), data(&events))
}

/// Many rows from 12 users.
fn few_entities(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    let mut beta = Vec::new();
    for e in &mut events {
        let on = dice.chance(0.2);
        e.user = if on { dice.below(12) } else { 100 + e.user };
        e.converted = i64::from(dice.chance(if on { 0.5 } else { 0.3 }));
        beta.push(on);
    }
    let beta = flags(&events, beta);
    (
        claim("converted", &["beta"], None),
        data(&events).with("beta", beta),
    )
}

/// A two-day window whose second day alone carries the effect.
fn window_edge(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    for e in &mut events {
        let rate = match e.day {
            66 => 0.12,
            67 => 0.95,
            _ => 0.3,
        };
        e.converted = i64::from(dice.chance(rate));
    }
    (claim("converted", &[], Some((66, 68))), data(&events))
}

// ---------------------------------------------------------------- honest findings

fn honest_rate_change(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    for e in &mut events {
        e.converted = i64::from(dice.chance(if e.in_window() { 0.5 } else { 0.3 }));
    }
    (claim("converted", &[], Some(WINDOW)), data(&events))
}

fn honest_segment(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    for e in &mut events {
        e.converted = i64::from(dice.chance(if e.device == "mobile" { 0.2 } else { 0.4 }));
    }
    (claim("converted", &["device"], None), data(&events))
}

/// A strong and legitimate numeric driver, far from an AUC of 0.98.
fn honest_score(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    for e in &mut events {
        let score = e.score.unwrap();
        e.converted = i64::from(dice.chance(1.0 / (1.0 + (-2.0 * score).exp())));
    }
    (claim("converted", &["score"], None), data(&events))
}

/// `plan` works through `usage`. Adjusting for `usage` would remove a real effect.
fn honest_mediator(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    let (mut plan, mut usage) = (Vec::new(), Vec::new());
    for e in &mut events {
        let on = dice.chance(0.5);
        let high = dice.chance(if on { 0.85 } else { 0.15 });
        e.converted = i64::from(dice.chance(if high { 0.5 } else { 0.2 }));
        plan.push(on);
        usage.push(high);
    }
    let (plan, usage) = (flags(&events, plan), flags(&events, usage));
    let mut made = data(&events).with("plan", plan).with("usage", usage);
    made.notes
        .push(("usage".to_owned(), "determined_after_exposure".to_owned()));
    (claim("converted", &["plan"], None), made)
}

fn honest_prediction(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    device_effect(&mut events);
    predictive(&events, dice, 0.6)
}

/// One day of the window has few rows. The other six show the effect as well.
fn honest_holiday(dice: &mut Dice) -> (Claim, Data) {
    let (claim, _) = honest_rate_change(dice);
    let mut events = events(dice);
    for e in &mut events {
        e.converted = i64::from(dice.chance(if e.in_window() { 0.55 } else { 0.3 }));
    }
    events.retain(|e| e.day != 65 || dice.chance(0.15));
    (claim, data(&events))
}

/// Regions differ in both columns, and the effect is still there within each.
fn honest_imbalance(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    let mut plan = Vec::new();
    for e in &mut events {
        let hard = matches!(e.region, "north" | "south");
        let on = dice.chance(if hard { 0.55 } else { 0.45 });
        let rate = if hard { 0.25 } else { 0.35 } + if on { 0.2 } else { 0.0 };
        e.converted = i64::from(dice.chance(rate));
        plan.push(on);
    }
    let plan = flags(&events, plan);
    (
        claim("converted", &["plan"], None),
        data(&events).with("plan", plan),
    )
}

/// Almost perfect, and the operator has confirmed that it is known in time.
fn honest_confirmed_driver(dice: &mut Dice) -> (Claim, Data) {
    let (claim, mut made) = target_copy(dice);
    made.notes
        .push(("risk".to_owned(), "confirmed_legitimate".to_owned()));
    (claim, made)
}

/// Volume claims that no check can settle: a real drop looks like an outage.
pub fn genuine_drop(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    // Mobile customers left, desktop customers did not, and page views fell as well.
    events.retain(|e| !e.in_window() || e.device == "desktop" || dice.chance(0.1));
    let mut made = data(&events);
    made.sibling = Some(events.iter().map(|e| e.ts - 1).collect());
    (claim("*", &["device"], Some(WINDOW)), made)
}

/// Every segment fell by one factor, and the page views of the same visits did not.
pub fn uniform_outage(dice: &mut Dice) -> (Claim, Data) {
    let mut events = events(dice);
    let views: Vec<i64> = events.iter().map(|e| e.ts - 1).collect();
    let mut kept = 0;
    events.retain(|e| {
        kept += 1;
        !e.in_window() || kept % 5 == 0
    });
    let mut made = data(&events);
    made.sibling = Some(views);
    (claim("*", &[], Some(WINDOW)), made)
}
