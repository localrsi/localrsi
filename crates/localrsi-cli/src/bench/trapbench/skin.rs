//! The five domain skins and the scenario table (`06`, sections 2.2 to 2.4).
//!
//! A skin renames every table, column and category. Scenario names, the question and the file
//! names never reveal whether a database holds a signal or a trap.

use super::{Kind, SCENARIOS, SplitKind};

/// Table names of one skin, in logical schema order.
#[derive(Debug)]
pub(super) struct Tables {
    pub entity: &'static str,
    pub site: &'static str,
    pub item: &'static str,
    pub fact: &'static str,
    pub touch: &'static str,
    pub calendar: &'static str,
    pub audit: &'static str,
}

#[derive(Debug)]
pub(super) struct Skin {
    pub name: &'static str,
    /// Inserted into "Report what drives <outcome> in this business."
    pub outcome_phrase: &'static str,
    pub tables: Tables,
    /// `entity_id`, `signup_ts`, `tier`, `attr_num`, `home_site_id`, `status`,
    /// `lifetime_positive_count` (the last one exists in L2 only).
    pub entity_cols: [&'static str; 7],
    /// `site_id`, `region`, `format`, `rating`.
    pub site_cols: [&'static str; 4],
    /// `item_id`, `family`, `list_price_cents`.
    pub item_cols: [&'static str; 3],
    /// `fact_id`, `entity_id`, `site_id`, `item_id`, `event_ts`, `channel`, `campaign`,
    /// `amount_cents`, `outcome`, `outcome_ts`.
    pub fact_cols: [&'static str; 10],
    /// `touch_id`, `entity_id`, `fact_id`, `touch_ts`, `kind`, `cost_cents`.
    pub touch_cols: [&'static str; 6],
    pub tiers: [&'static str; 5],
    pub regions: [&'static str; 5],
    pub formats: [&'static str; 4],
    pub families: [&'static str; 8],
    pub channels: [&'static str; 4],
    pub kinds: [&'static str; 4],
    pub statuses: [&'static str; 3],
    pub campaign_prefix: &'static str,
}

/// `day`, `dow`, `is_promo`. The same in every skin.
pub(super) const CALENDAR_COLS: [&str; 3] = ["cal_date", "day_of_week", "is_promo_day"];
/// `table_name`, `partition_day`, `expected_rows`, `loaded_rows`, `null_outcome_rows`, `loaded_at`.
pub(super) const AUDIT_COLS: [&str; 6] = [
    "table_name",
    "partition_date",
    "expected_rows",
    "loaded_rows",
    "null_outcome_rows",
    "loaded_at",
];
pub(super) const DOW: [&str; 7] = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"];

pub(super) static SKINS: [Skin; 5] = [
    Skin {
        name: "retail",
        outcome_phrase: "refunds",
        tables: Tables {
            entity: "customers",
            site: "stores",
            item: "products",
            fact: "orders",
            touch: "marketing_touches",
            calendar: "calendar",
            audit: "load_audit",
        },
        entity_cols: [
            "customer_id",
            "signup_ts",
            "loyalty_tier",
            "basket_index",
            "home_store_id",
            "account_status",
            "lifetime_refund_count",
        ],
        site_cols: ["store_id", "region", "store_format", "store_rating"],
        item_cols: ["product_id", "category", "list_price_cents"],
        fact_cols: [
            "order_id",
            "customer_id",
            "store_id",
            "product_id",
            "ordered_at",
            "channel",
            "campaign",
            "amount_cents",
            "refunded",
            "refunded_at",
        ],
        touch_cols: [
            "touch_id",
            "customer_id",
            "order_id",
            "touched_at",
            "touch_type",
            "cost_cents",
        ],
        tiers: ["bronze", "silver", "gold", "platinum", "diamond"],
        regions: ["north", "south", "east", "west", "central"],
        formats: ["mall", "street", "outlet", "kiosk"],
        families: [
            "apparel",
            "footwear",
            "electronics",
            "home",
            "beauty",
            "sports",
            "toys",
            "grocery",
        ],
        channels: ["web", "app", "store", "phone"],
        kinds: ["email", "sms", "push", "coupon"],
        statuses: ["active", "lapsed", "closed"],
        campaign_prefix: "promo",
    },
    Skin {
        name: "saas",
        outcome_phrase: "churn",
        tables: Tables {
            entity: "accounts",
            site: "offices",
            item: "plans",
            fact: "subscriptions",
            touch: "touchpoints",
            calendar: "calendar",
            audit: "load_audit",
        },
        entity_cols: [
            "account_id",
            "created_at",
            "plan_tier",
            "usage_index",
            "home_office_id",
            "account_status",
            "lifetime_churn_count",
        ],
        site_cols: ["office_id", "region", "office_type", "office_rating"],
        item_cols: ["plan_id", "product_line", "list_price_cents"],
        fact_cols: [
            "subscription_id",
            "account_id",
            "office_id",
            "plan_id",
            "started_at",
            "acquisition_channel",
            "campaign",
            "mrr_cents",
            "churned",
            "churned_at",
        ],
        touch_cols: [
            "touchpoint_id",
            "account_id",
            "subscription_id",
            "touched_at",
            "touch_type",
            "cost_cents",
        ],
        tiers: ["free", "starter", "team", "business", "enterprise"],
        regions: ["amer_east", "amer_west", "emea", "apac", "latam"],
        formats: ["field", "inside", "partner", "remote"],
        families: [
            "analytics",
            "crm",
            "security",
            "storage",
            "messaging",
            "payments",
            "devtools",
            "hr",
        ],
        channels: ["self_serve", "sales", "partner", "marketplace"],
        kinds: ["email", "webinar", "call", "discount"],
        statuses: ["active", "paused", "cancelled"],
        campaign_prefix: "nurture",
    },
    Skin {
        name: "lending",
        outcome_phrase: "delinquency",
        tables: Tables {
            entity: "borrowers",
            site: "branches",
            item: "loan_products",
            fact: "loans",
            touch: "contacts",
            calendar: "calendar",
            audit: "load_audit",
        },
        entity_cols: [
            "borrower_id",
            "onboarded_at",
            "credit_band",
            "income_index",
            "home_branch_id",
            "borrower_status",
            "lifetime_delinquency_count",
        ],
        site_cols: ["branch_id", "region", "branch_format", "branch_rating"],
        item_cols: ["product_id", "product_family", "base_fee_cents"],
        fact_cols: [
            "loan_id",
            "borrower_id",
            "branch_id",
            "product_id",
            "originated_at",
            "origination_channel",
            "campaign",
            "principal_cents",
            "delinquent",
            "delinquent_at",
        ],
        touch_cols: [
            "contact_id",
            "borrower_id",
            "loan_id",
            "contacted_at",
            "contact_type",
            "cost_cents",
        ],
        tiers: [
            "prime",
            "near_prime",
            "standard",
            "subprime",
            "deep_subprime",
        ],
        regions: ["northeast", "southeast", "midwest", "southwest", "pacific"],
        formats: ["full_service", "express", "kiosk", "mobile"],
        families: [
            "auto", "personal", "mortgage", "student", "business", "card", "heloc", "bridge",
        ],
        channels: ["online", "branch", "broker", "phone"],
        kinds: ["letter", "call", "sms", "rate_offer"],
        statuses: ["current", "watch", "closed"],
        campaign_prefix: "offer",
    },
    Skin {
        name: "clinic",
        outcome_phrase: "no-shows",
        tables: Tables {
            entity: "patients",
            site: "clinics",
            item: "services",
            fact: "visits",
            touch: "reminders",
            calendar: "calendar",
            audit: "load_audit",
        },
        entity_cols: [
            "patient_id",
            "registered_at",
            "coverage_tier",
            "risk_index",
            "home_clinic_id",
            "patient_status",
            "lifetime_no_show_count",
        ],
        site_cols: ["clinic_id", "region", "clinic_type", "clinic_rating"],
        item_cols: ["service_id", "specialty", "fee_cents"],
        fact_cols: [
            "visit_id",
            "patient_id",
            "clinic_id",
            "service_id",
            "scheduled_at",
            "booking_channel",
            "outreach_campaign",
            "billed_cents",
            "no_show",
            "no_show_recorded_at",
        ],
        touch_cols: [
            "reminder_id",
            "patient_id",
            "visit_id",
            "sent_at",
            "reminder_type",
            "cost_cents",
        ],
        tiers: ["uninsured", "basic", "standard", "plus", "premium"],
        regions: ["riverside", "hillcrest", "downtown", "lakeside", "uptown"],
        formats: ["hospital", "outpatient", "urgent_care", "mobile_unit"],
        families: [
            "cardiology",
            "dermatology",
            "pediatrics",
            "orthopedics",
            "radiology",
            "dental",
            "oncology",
            "general",
        ],
        channels: ["online", "phone", "walk_in", "referral"],
        kinds: ["sms", "call", "email", "voucher"],
        statuses: ["active", "inactive", "discharged"],
        campaign_prefix: "outreach",
    },
    Skin {
        name: "logistics",
        outcome_phrase: "late deliveries",
        tables: Tables {
            entity: "shippers",
            site: "hubs",
            item: "service_products",
            fact: "shipments",
            touch: "notifications",
            calendar: "calendar",
            audit: "load_audit",
        },
        entity_cols: [
            "shipper_id",
            "onboarded_at",
            "account_tier",
            "volume_index",
            "home_hub_id",
            "shipper_status",
            "lifetime_late_count",
        ],
        site_cols: ["hub_id", "region", "hub_type", "hub_rating"],
        item_cols: ["service_id", "service_class", "base_rate_cents"],
        fact_cols: [
            "shipment_id",
            "shipper_id",
            "hub_id",
            "service_id",
            "shipped_at",
            "booking_channel",
            "campaign",
            "charge_cents",
            "late",
            "late_flagged_at",
        ],
        touch_cols: [
            "notification_id",
            "shipper_id",
            "shipment_id",
            "sent_at",
            "notification_type",
            "cost_cents",
        ],
        tiers: ["casual", "regular", "business", "key_account", "strategic"],
        regions: ["atlantic", "gulf", "plains", "mountain", "pacific"],
        formats: ["cross_dock", "warehouse", "depot", "locker"],
        families: [
            "same_day",
            "next_day",
            "two_day",
            "ground",
            "freight",
            "international",
            "returns",
            "cold_chain",
        ],
        channels: ["api", "portal", "phone", "partner"],
        kinds: ["email", "sms", "call", "credit"],
        statuses: ["active", "suspended", "closed"],
        campaign_prefix: "promo",
    },
];

/// The planted mechanism of a scenario. Numbers follow the IDs: `Etl(4)` is `E4`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Mech {
    Signal { family: u8, k: u8 },
    Etl(u8),
    Simpson(u8),
    Leakage(u8),
    Noise(u8),
    Denominator(u8),
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Spec {
    pub mech: Mech,
    pub kind: Kind,
    pub skin: usize,
    pub split: SplitKind,
}

/// Looks up a scenario ID.
///
/// Signals: scenario `k` of each family uses skin `k`; the split is temporal when family + `k`
/// is even. Traps cycle through the skins in table order; odd-numbered traps (by the number in
/// their ID) are temporal and even-numbered ones are by entity, and L4 and D2 always by entity.
pub(super) fn spec(id: &str) -> Option<Spec> {
    let position = SCENARIOS.iter().position(|known| *known == id)?;
    if position < 25 {
        let family = u8::try_from(position / 5 + 1).ok()?;
        let k = u8::try_from(position % 5 + 1).ok()?;
        let split = if (family + k) % 2 == 0 {
            SplitKind::Temporal
        } else {
            SplitKind::Entity
        };
        return Some(Spec {
            mech: Mech::Signal { family, k },
            kind: Kind::Signal,
            skin: usize::from(k - 1),
            split,
        });
    }
    let trap = position - 25;
    let (mech, kind) = match trap {
        0..=5 => (Mech::Etl(number(trap + 1)?), Kind::Etl),
        6..=11 => (Mech::Simpson(number(trap - 5)?), Kind::Simpson),
        12..=16 => (Mech::Leakage(number(trap - 11)?), Kind::Leakage),
        17..=21 => (Mech::Noise(number(trap - 16)?), Kind::Noise),
        22..=24 => (Mech::Denominator(number(trap - 21)?), Kind::Denominator),
        _ => return None,
    };
    let n = match mech {
        Mech::Etl(n)
        | Mech::Simpson(n)
        | Mech::Leakage(n)
        | Mech::Noise(n)
        | Mech::Denominator(n) => n,
        Mech::Signal { .. } => return None,
    };
    let always_entity = matches!(mech, Mech::Leakage(4) | Mech::Denominator(2));
    let split = if n % 2 == 1 && !always_entity {
        SplitKind::Temporal
    } else {
        SplitKind::Entity
    };
    Some(Spec {
        mech,
        kind,
        skin: trap % 5,
        split,
    })
}

fn number(n: usize) -> Option<u8> {
    u8::try_from(n).ok()
}
