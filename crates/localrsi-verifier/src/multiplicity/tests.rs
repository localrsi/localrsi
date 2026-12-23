use localrsi_types::{
    data::{TableRef, VaultEvidence, VaultIsolation},
    id::RunId,
    redact::Redacted,
};
use proptest::prelude::*;

use super::*;
use crate::{
    math::{Random, close, ln_normal_sf},
    testing::{real, receipt, table, text, whole},
};

fn p(value: f64) -> PValue {
    PValue::new(value).unwrap()
}

fn unit(value: f64) -> UnitF64 {
    UnitF64::new(value).unwrap()
}

fn values(p_values: &[PValue]) -> Vec<f64> {
    p_values.iter().map(|p| p.p()).collect()
}

const VAULT: [f64; 5] = [1e-6, 4e-5, 2e-4, 0.003, 0.03];

/// The table of `05` section 5.6.
#[test]
fn mt_reference_vectors() {
    use Correction as C;
    let vault = VAULT.map(p);
    for (method, prior, m, denominator, level, wanted, certified) in [
        (
            C::BenjaminiHochberg,
            0,
            5,
            5,
            0.025,
            [5e-6, 1e-4, 3.3333e-4, 3.75e-3, 0.03],
            4,
        ),
        (
            C::BenjaminiHochberg,
            0,
            1000,
            64,
            0.025,
            [6.4e-5, 1.28e-3, 4.266_67e-3, 0.048, 0.384],
            3,
        ),
        (
            C::BenjaminiHochberg,
            1,
            1000,
            1000,
            0.0125,
            [0.001, 0.02, 0.066_667, 0.75, 1.0],
            1,
        ),
        (
            C::Holm,
            0,
            1000,
            64,
            0.025,
            [6.4e-5, 2.52e-3, 0.0124, 0.183, 1.0],
            3,
        ),
        (
            C::BenjaminiYekutieli,
            0,
            1000,
            64,
            0.025,
            [3.036_09e-4, 6.072_18e-3, 0.020_240_6, 0.227_707, 1.0],
            3,
        ),
    ] {
        let look = Look::new(unit(0.05), prior, m, 64, 5).unwrap();
        assert_eq!((look.denominator, look.alpha.get()), (denominator, level));
        let adjusted = values(&adjust(&vault, look.denominator, method));
        for (found, wanted) in adjusted.iter().zip(wanted) {
            close(*found, wanted, 2e-5);
        }
        let passed = adjusted.iter().filter(|q| **q <= level).count();
        assert_eq!(passed, certified, "{method:?} {m}");
    }
}

/// Textbook definitions, quadratic and without shortcuts.
fn reference(p_values: &[f64], method: Correction) -> Vec<f64> {
    let d = p_values.len() as f64;
    let harmonic: f64 = (1..=p_values.len()).map(|i| 1.0 / i as f64).sum();
    let rank = |p: f64| p_values.iter().filter(|q| **q <= p).count() as f64;
    let below = |p: f64| p_values.iter().filter(|q| **q < p).count() as f64;
    p_values
        .iter()
        .map(|p| {
            let adjusted = match method {
                Correction::Holm => p_values
                    .iter()
                    .filter(|q| *q <= p)
                    .map(|q| (d - below(*q)) * q)
                    .fold(0.0, f64::max),
                method => {
                    let extra = if method == Correction::BenjaminiYekutieli {
                        harmonic
                    } else {
                        1.0
                    };
                    p_values
                        .iter()
                        .filter(|q| *q >= p)
                        .map(|q| extra * d * q / rank(*q))
                        .fold(f64::INFINITY, f64::min)
                }
            };
            adjusted.min(1.0)
        })
        .collect()
}

/// 1,000 cases: the denominator `D` is the same as padding with `D - m` values of 1.
#[test]
fn mt_reference() {
    let mut random = Random::new("test.reference", &[]);
    for case in 0..1000 {
        let m = 1 + random.below(20);
        let d = m + random.below(60);
        let p_values: Vec<f64> = (0..m)
            .map(|_| {
                // Ties are frequent on purpose.
                let coarse = (random.unit() * 8.0).ceil() / 8.0;
                coarse * 10f64.powi(-(random.below(4) as i32))
            })
            .collect();
        let mut padded = p_values.clone();
        padded.resize(d, 1.0);
        for method in [
            Correction::BenjaminiHochberg,
            Correction::BenjaminiYekutieli,
            Correction::Holm,
        ] {
            let typed: Vec<PValue> = p_values.iter().map(|v| p(*v)).collect();
            let found = values(&adjust(&typed, d as u64, method));
            for (found, wanted) in found.iter().zip(reference(&padded, method)) {
                assert!(
                    (found - wanted).abs() <= 1e-9 * wanted,
                    "case {case} {method:?}"
                );
            }
        }
    }
}

#[test]
fn mt_adjusts_below_the_range_of_f64() {
    let tiny = PValue::from_log10(-2000.0).unwrap();
    let adjusted = adjust(&[tiny, p(0.5)], 64, Correction::BenjaminiHochberg);
    close(adjusted[0].log10_p(), -2000.0 + 64f64.log10(), 1e-12);
}

#[test]
fn mt_looks() {
    let look = |prior, m, finalists| Look::new(unit(0.05), prior, m, 64, finalists).unwrap();
    assert_eq!(look(0, 20, 3).denominator, 20);
    assert_eq!(look(0, 5000, 3).denominator, 64);
    assert_eq!(look(1, 5000, 3).denominator, 5000);
    assert_eq!(look(1, 2, 3).denominator, 3);
    // Every opening halves the level, so that all of them together stay below alpha.
    let spent: f64 = (0..50).map(|k| look(k, 100, 1).alpha.get()).sum();
    assert!(spent < 0.05 && spent > 0.0499);
    assert!(Look::new(unit(0.05), u64::MAX, 1, 64, 1).is_err());
    assert_eq!(
        discovery_screen(5000, 64).unwrap().p_threshold.get(),
        64.0 / 5000.0
    );
    assert_eq!(discovery_screen(10, 64).unwrap().p_threshold.get(), 0.05);
}

proptest! {
    /// Adjusted values keep the order of the raw ones, never fall below them and grow with D.
    #[test]
    fn mt_adjust_is_monotone(
        raw in prop::collection::vec(1e-12..=1.0f64, 1..40),
        extra in 0u64..5000,
    ) {
        let typed: Vec<PValue> = raw.iter().map(|v| p(*v)).collect();
        let d = raw.len() as u64 + extra;
        for method in [
            Correction::BenjaminiHochberg,
            Correction::BenjaminiYekutieli,
            Correction::Holm,
        ] {
            let small = values(&adjust(&typed, d, method));
            let large = values(&adjust(&typed, d + 100, method));
            for i in 0..raw.len() {
                prop_assert!(small[i] >= raw[i] * (1.0 - 1e-12) && small[i] <= large[i] * (1.0 + 1e-12));
                for j in 0..raw.len() {
                    prop_assert!(raw[i] > raw[j] || small[i] <= small[j] * (1.0 + 1e-12));
                }
            }
        }
    }
}

// ---------------------------------------------------------------- certification

fn claim(index: u64, direction: Direction) -> Claim {
    Claim {
        statement: Redacted::literal("a test claim"),
        lineage: ClaimLineage {
            entity: TableRef {
                schema: None,
                name: format!("t{index}"),
            },
            entity_key: vec!["id".to_owned()],
            // A row count: neither FB-1 without an event time nor FB-2 applies.
            measure: "*".to_owned(),
            features: vec!["x".to_owned()],
            event_time: None,
            window: None,
        },
        measurement: Measurement {
            sql: Redacted::literal("SELECT 1"),
            transform: None,
            shape: SampleShape::GroupedMoments,
        },
        test: StatTest::WelchT,
        direction,
        min_effect: MinEffect::Standardized {
            value: FiniteF64::new(0.1).unwrap(),
        },
    }
}

/// Two arms of `n` rows whose means differ by `z` standard errors, with standard deviation 1.
fn sample(z: f64, n: u64) -> TestSample {
    let moments = |mean: f64| Moments {
        n,
        mean: FiniteF64::new(mean).unwrap(),
        variance: FiniteF64::new(1.0).unwrap(),
    };
    TestSample::Moments {
        a: moments(z * (2.0 / n as f64).sqrt()),
        b: moments(0.0),
    }
}

struct Case {
    frozen: FrozenFinalists,
    evidence: Vec<VaultEvidence>,
}

impl Case {
    /// Finalists with Discovery at `z = 6` and the given Vault samples.
    fn new(m_run: u64, vault: Vec<Option<TestSample>>) -> Self {
        let mut finalists = Vec::new();
        let mut evidence = Vec::new();
        for (i, sample_vault) in vault.into_iter().enumerate() {
            let claim = claim(i as u64, Direction::Greater);
            let registration = Registration {
                hypothesis_id: HypothesisId([i as u8 + 1; 16]),
                claim_hash: claim_hash(&claim).unwrap(),
            };
            let id = registration.hypothesis_id;
            let discovery = stats::run(id, claim.test, claim.direction, &sample(6.0, 900)).unwrap();
            evidence.push(VaultEvidence {
                hypothesis_id: id,
                claim_hash: registration.claim_hash,
                sample: sample_vault,
                receipt: receipt(),
                checks: EvidenceSet::new(),
            });
            finalists.push(Finalist {
                finding: format!("F-{:04}", i + 1),
                registration,
                vault_checks: EvidencePlan {
                    claim_hash: registration.claim_hash,
                    queries: Vec::new(),
                },
                claim,
                discovery,
                falsification_hash: ContentHash::of_parts("test", &[]),
            });
        }
        let frozen = FrozenFinalists {
            schema_version: schema::FROZEN_FINALISTS,
            run_id: RunId([1; 16]),
            split_hash: ContentHash::of_parts("test", &[]),
            vault_fingerprint: ContentHash::of_parts("test", &[]),
            correction: Correction::BenjaminiHochberg,
            alpha: unit(0.05),
            m_run,
            screen: discovery_screen(m_run, 64).unwrap(),
            finalists,
        };
        Self { frozen, evidence }
    }

    fn certify(&self, m_prior: u64, uses_prior: u64) -> Result<Certification, VerifyError> {
        certify(&CertificationInput {
            frozen: &self.frozen,
            freeze_hash: ContentHash::of_json("localrsi.freeze.v1", &self.frozen).unwrap(),
            isolation: VaultIsolation::Physical,
            m_prior,
            uses_prior,
            evidence: &self.evidence,
        })
    }
}

fn verdicts(certification: &Certification) -> Vec<VaultVerdict> {
    certification
        .certificates
        .iter()
        .map(|c| c.verdict)
        .collect()
}

#[test]
fn mt_effect_rules_act_before_the_correction() {
    use VaultVerdict as V;
    let case = Case::new(
        1000,
        vec![
            Some(sample(5.0, 600)),
            // Significant, in the wrong direction.
            Some(sample(-5.0, 600)),
            // Significant only because of its size: 0.02 standard deviations.
            Some(sample(6.0, 180_000)),
            None,
            Some(sample(1.0, 100)),
        ],
    );
    let result = case.certify(0, 0).unwrap();
    assert_eq!(
        verdicts(&result),
        [
            V::Certified,
            V::EffectMismatch,
            V::EffectMismatch,
            V::InsufficientData,
            V::NotSignificant
        ]
    );
    for blocked in &result.certificates[1..4] {
        assert_eq!(blocked.p_used.p(), 1.0);
        assert_eq!(blocked.p_adjusted.p(), 1.0);
    }
    // The raw result stays visible.
    assert!(result.certificates[2].vault.as_ref().unwrap().p.p() < 1e-8);
    assert_eq!(
        (result.summary.denominator, result.summary.certified),
        (64, 1)
    );
    assert_eq!(result.summary.detectable_effect, None);
    // MT-09 matters: with the two wrong ones removed afterwards, rank 1 would pass more easily.
    assert_eq!(result.certificates[0].rank, 1);
}

/// A Vault falsifier that rejects, or that has no evidence, costs the finalist its p-value.
#[test]
fn mt_vault_falsifiers_act_before_the_correction() {
    let mut case = Case::new(1000, vec![Some(sample(5.0, 600))]);
    let finalist = &mut case.frozen.finalists[0];
    finalist.claim.lineage.measure = "y".to_owned();
    let hash = claim_hash(&finalist.claim).unwrap();
    finalist.registration.claim_hash = hash;
    finalist.vault_checks.claim_hash = hash;
    case.evidence[0].claim_hash = hash;
    // Kidney stones: treatment A is better for small and for large stones, and worse overall.
    let strata = table(vec![
        ("x1", text(["=A", "=B", "=A", "=B"])),
        ("x2", text(["", "", "", ""])),
        ("z", text(["=small", "=small", "=large", "=large"])),
        ("n", whole([87, 270, 263, 80])),
        ("sum_y", real([81.0, 234.0, 192.0, 55.0])),
        ("sum_y2", real([81.0, 234.0, 192.0, 55.0])),
    ]);
    // The same treatments, with the same gap for small and for large stones.
    let steady = table(vec![
        ("x1", text(["=A", "=B", "=A", "=B"])),
        ("x2", text(["", "", "", ""])),
        ("z", text(["=small", "=small", "=large", "=large"])),
        ("n", whole([175, 175, 175, 175])),
        ("sum_y", real([100.0, 144.0, 100.0, 145.0])),
        ("sum_y2", real([100.0, 144.0, 100.0, 145.0])),
    ]);
    let base = |ok: f64| {
        table(vec![
            ("x1", text(["=A", "=B"])),
            ("x2", text(["", ""])),
            ("cohort", whole([1, 1])),
            ("n", whole([350, 350])),
            ("sum_y", real([ok, 289.0])),
            ("sum_y2", real([ok, 289.0])),
        ])
    };
    let missing = case.certify(0, 0).unwrap();
    assert_eq!(verdicts(&missing), [VaultVerdict::Falsified]);
    let checks = &mut case.evidence[0].checks;
    checks.insert("fb2.base".to_owned(), base(200.0));
    // P2-L5: without a stratum that could be compared, the Vault has not excluded a confounder.
    assert_eq!(
        verdicts(&case.certify(0, 0).unwrap()),
        [VaultVerdict::Falsified]
    );
    let checks = &mut case.evidence[0].checks;
    checks.insert("fb2.z.00:size".to_owned(), steady);
    assert_eq!(
        verdicts(&case.certify(0, 0).unwrap()),
        [VaultVerdict::Certified]
    );
    let checks = &mut case.evidence[0].checks;
    checks.insert("fb2.base".to_owned(), base(273.0));
    checks.insert("fb2.z.00:size".to_owned(), strata);
    let rejected = case.certify(0, 0).unwrap();
    assert_eq!(verdicts(&rejected), [VaultVerdict::Falsified]);
    assert_eq!(rejected.certificates[0].p_used.p(), 1.0);
    assert!(rejected.certificates[0].vault_checks.iter().any(|check| {
        check.verdict
            == Verdict::Reject {
                check: CheckId::SignReversal,
            }
    }));
}

#[test]
fn mt_later_looks_are_stricter() {
    let case = Case::new(1000, vec![Some(sample(4.2, 600))]);
    let first = case.certify(0, 0).unwrap();
    assert_eq!(first.summary.certified, 1);
    // The same data at look 2: full M and a quarter of alpha.
    let second = case.certify(1000, 1).unwrap();
    assert_eq!(second.summary.certified, 0);
    assert_eq!((second.summary.denominator, second.summary.look), (2000, 2));
    assert_eq!(second.summary.alpha_look.get(), 0.0125);
    let effect = second.summary.detectable_effect.unwrap().get();
    assert!((0.2..0.4).contains(&effect), "{effect}");
}

#[test]
fn mt_refuses_a_broken_freeze() {
    let good = || Case::new(1000, vec![Some(sample(5.0, 600)), Some(sample(5.0, 600))]);
    assert!(good().certify(0, 0).is_ok());
    let broken = |change: fn(&mut Case)| {
        let mut case = good();
        change(&mut case);
        case.certify(0, 0).is_err()
    };
    assert!(broken(|c| c.frozen.screen.p_threshold = unit(0.04)));
    assert!(broken(|c| c.frozen.finalists.swap(0, 1)));
    assert!(broken(|c| c.frozen.m_run = 1));
    assert!(broken(|c| c.evidence.truncate(1)));
    assert!(broken(|c| c.evidence.swap(0, 1)));
    assert!(broken(
        |c| c.frozen.finalists[0].claim.direction = Direction::Less
    ));
    assert!(broken(|c| c.frozen.finalists[0].discovery.p = p(0.2)));
    let case = good();
    let wrong = certify(&CertificationInput {
        frozen: &case.frozen,
        freeze_hash: ContentHash::of_parts("other", &[]),
        isolation: VaultIsolation::Physical,
        m_prior: 0,
        uses_prior: 0,
        evidence: &case.evidence,
    });
    assert!(wrong.is_err());
}

/// The screen is a function of Discovery: no Vault value is among its inputs, and the finalists
/// it picks are the same whatever the Vault holds.
#[test]
fn mt_screen_discovery_only() {
    let mut random = Random::new("test.screen", &[]);
    let claims: Vec<Claim> = (0..300).map(|i| claim(i, Direction::Greater)).collect();
    let results: Vec<TestResult> = claims
        .iter()
        .map(|c| {
            let z = 4.0 * random.normal();
            stats::run(HypothesisId([0; 16]), c.test, c.direction, &sample(z, 500)).unwrap()
        })
        .collect();
    let candidates: Vec<Candidate<'_>> = claims
        .iter()
        .zip(&results)
        .enumerate()
        .map(|(i, (claim, discovery))| Candidate {
            hypothesis_id: HypothesisId([(i * 7 % 251) as u8; 16]),
            claim,
            discovery,
            survived: i % 10 != 0,
        })
        .collect();
    let screen = discovery_screen(5000, 64).unwrap();
    let chosen = select_finalists(&candidates, &screen);
    assert_eq!(chosen.len(), 64);
    let worst = chosen
        .iter()
        .map(|i| results[*i].p.log10_p())
        .fold(f64::NEG_INFINITY, f64::max);
    for (i, candidate) in candidates.iter().enumerate() {
        let picked = chosen.contains(&i);
        assert!(!picked || candidate.survived && results[i].p.p() <= 64.0 / 5000.0);
        assert!(picked || !candidate.survived || results[i].p.log10_p() >= worst);
    }
    assert!(chosen.is_sorted_by_key(|i| candidates[*i].hypothesis_id));
    // Any order of the candidates gives the same set.
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    random.shuffle(&mut order);
    let shuffled: Vec<Candidate<'_>> = order.iter().map(|i| candidates[*i]).collect();
    let again: Vec<HypothesisId> = select_finalists(&shuffled, &screen)
        .into_iter()
        .map(|i| shuffled[i].hypothesis_id)
        .collect();
    let ids: Vec<HypothesisId> = chosen
        .iter()
        .map(|i| candidates[*i].hypothesis_id)
        .collect();
    assert_eq!(again, ids);
}

// ---------------------------------------------------------------- simulation

/// Strength of a real effect in standard errors: the worst case of `05` section 5.4.
const STRENGTH_VAULT: f64 = 5.78;
const STRENGTH_DISCOVERY: f64 = 7.08;
const LOOKS: usize = 5;

#[derive(Debug, Clone, Copy, Default)]
struct Tally {
    runs: f64,
    /// Sum of false / certified, and of its square.
    fdp: [f64; LOOKS],
    fdp2: [f64; LOOKS],
    union: f64,
    union2: f64,
    real: f64,
    found: f64,
    /// Certified at look 1 with the full M as the denominator.
    found_full_m: f64,
}

/// One run: the Discovery screen, the cap of 64, then Vault p-values of the finalists.
/// Returns `(p, is_real)` per finalist.
fn finalists(m: u64, share: f64, random: &mut Random) -> (u64, Vec<(PValue, bool)>) {
    let threshold = discovery_screen(m, 64).unwrap().p_threshold.get();
    let tail = |z: f64| ln_normal_sf(z).exp();
    // Positions of rare events among m, without visiting all m.
    let mut skip = |rate: f64, limit: u64| {
        let mut count = 0u64;
        let mut at = 0.0;
        if rate > 0.0 {
            loop {
                at += (random.unit().max(1e-300).ln() / (-rate).ln_1p()).floor() + 1.0;
                if at > limit as f64 {
                    break;
                }
                count += 1;
            }
        }
        count
    };
    let real = skip(share, m);
    let nulls = skip(threshold, m - real);
    let mut passed: Vec<(f64, bool)> = Vec::new();
    for _ in 0..real {
        let p = tail(STRENGTH_DISCOVERY + random.normal());
        if p <= threshold {
            passed.push((p, true));
        }
    }
    // Given that a null passed, its Discovery p-value is uniform below the threshold.
    passed.extend((0..nulls).map(|_| (threshold * random.unit(), false)));
    passed.sort_by(|a, b| a.0.total_cmp(&b.0));
    passed.truncate(64);
    let vault = passed
        .into_iter()
        .map(|(_, real)| {
            let value = if real {
                tail(STRENGTH_VAULT + random.normal())
            } else {
                random.unit().max(1e-300)
            };
            (p(value), real)
        })
        .collect();
    (real, vault)
}

fn simulate(m: u64, share: f64, runs: u32) -> Tally {
    let mut random = Random::new("test.two_stage", &[&m.to_le_bytes(), &share.to_le_bytes()]);
    let mut tally = Tally::default();
    for _ in 0..runs {
        tally.runs += 1.0;
        let (mut all_false, mut all) = (0.0, 0.0);
        let (mut total_m, mut uses) = (0, 0);
        for look_index in 0..LOOKS {
            total_m += m;
            let (real, vault) = finalists(m, share, &mut random);
            if vault.is_empty() {
                // The Vault stays closed and no look is used.
                continue;
            }
            let look = Look::new(unit(0.05), uses, total_m, 64, vault.len() as u64).unwrap();
            uses += 1;
            let raw: Vec<PValue> = vault.iter().map(|v| v.0).collect();
            let certified = |denominator| {
                let adjusted = adjust(&raw, denominator, Correction::BenjaminiHochberg);
                let passed = adjusted.iter().zip(&vault);
                let passed = passed.filter(|(q, _)| q.p() <= look.alpha.get());
                passed.fold((0.0, 0.0), |(wrong, right), (_, (_, real))| {
                    if *real {
                        (wrong, right + 1.0)
                    } else {
                        (wrong + 1.0, right)
                    }
                })
            };
            let (wrong, right) = certified(look.denominator);
            let share = if wrong > 0.0 {
                wrong / (wrong + right)
            } else {
                0.0
            };
            tally.fdp[look_index] += share;
            tally.fdp2[look_index] += share * share;
            all_false += wrong;
            all += wrong + right;
            if look_index == 0 {
                tally.real += real as f64;
                tally.found += right;
                tally.found_full_m += certified(total_m).1;
            }
        }
        let share: f64 = if all > 0.0 { all_false / all } else { 0.0 };
        tally.union += share;
        tally.union2 += share * share;
    }
    tally
}

/// 10,000 runs with only true nulls and 10,000 with 1% real effects, five looks each, for `M`
/// from 5 to 10,000: the false discovery rate stays below its level at every look, over all looks
/// together it stays below `alpha`, and real effects are still found.
#[test]
fn mt_two_stage_sim() {
    let sizes = [5u64, 50, 500, 5_000, 10_000];
    let cases: Vec<(u64, f64)> = [0.0, 0.01]
        .into_iter()
        .flat_map(|share| sizes.map(|m| (m, share)))
        .collect();
    let tallies: Vec<Tally> = std::thread::scope(|scope| {
        let handles: Vec<_> = cases
            .iter()
            .map(|(m, share)| scope.spawn(move || simulate(*m, *share, 2_000)))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for ((m, share), t) in cases.iter().zip(&tallies) {
        let rate = |sum: f64, squares: f64| {
            let mean = sum / t.runs;
            (
                mean,
                ((squares / t.runs - mean * mean).max(0.0) / t.runs).sqrt(),
            )
        };
        for k in 0..LOOKS {
            let (fdr, error) = rate(t.fdp[k], t.fdp2[k]);
            let level = 0.05 * 0.5f64.powi(k as i32 + 1);
            assert!(
                fdr <= level + 3.0 * error + 1e-9,
                "M {m}, {share}, look {}: {fdr}",
                k + 1
            );
        }
        let (union, error) = rate(t.union, t.union2);
        println!(
            "M {m}, real {share}: union FDR {union:.4} ± {error:.4}, found {}/{}",
            t.found, t.real
        );
        assert!(union + 3.0 * error < 0.05, "M {m}, {share}: union {union}");
    }
    // Power at M = 5,000, where 50 real effects fit under the cap of 64.
    let t = tallies[8];
    let (power, full_m) = (t.found / t.real, t.found_full_m / t.real);
    assert!(power > 0.97, "{power}");
    assert!(power > full_m, "{power} {full_m}");
}

/// P2-M4: a resampling test runs with enough resamples to pass at rank 1 at the look charged before
/// the Vault opened, and is refused, untested, when that would take more than 10^7.
#[test]
fn mt_resampling_tests_get_the_count_of_their_look() {
    let values = |offset: f64| -> Vec<FiniteF64> {
        (0..30)
            .map(|i| FiniteF64::new(offset + f64::from(i) * 0.01).unwrap())
            .collect()
    };
    let separated = TestSample::Values {
        a: values(10.0),
        b: values(0.0),
    };
    let mut case = Case::new(1000, vec![Some(separated)]);
    let finalist = &mut case.frozen.finalists[0];
    finalist.claim.test = StatTest::Permutation {
        resamples: 999,
        seed: 7,
    };
    let hash = claim_hash(&finalist.claim).unwrap();
    finalist.registration.claim_hash = hash;
    finalist.vault_checks.claim_hash = hash;
    case.evidence[0].claim_hash = hash;
    // Look 1: alpha / 2 over min(M, 64). 999 frozen resamples give p >= 1e-3, above 3.9e-4.
    let first = case.certify(0, 0).unwrap();
    let certificate = &first.certificates[0];
    let vault = certificate.vault.as_ref().unwrap();
    assert_eq!(
        vault.test,
        StatTest::Permutation {
            resamples: 9_999,
            seed: 7
        }
    );
    assert_eq!(certificate.verdict, VaultVerdict::Certified);
    // A later look over a vast M would need more than 10^7 resamples.
    let refused = case.certify(1_000_000_000, 3).unwrap();
    assert_eq!(verdicts(&refused), [VaultVerdict::InsufficientData]);
    assert!(refused.certificates[0].vault.is_none());
    assert_eq!(refused.certificates[0].p_used.p(), 1.0);
}

/// `11e`, P2-M4: the counts are fixed from the freeze and the ledger alone, before any Vault row is
/// read. They follow the correction and the number of tails, and a finalist that would need too
/// many is refused there, stays in `M` and in the ranks, and cannot fail the others.
#[test]
fn mt_vault_tests_are_chosen_before_the_vault_opens() {
    let values = |offset: f64| -> Vec<FiniteF64> {
        (0..30)
            .map(|i| FiniteF64::new(offset + f64::from(i) * 0.01).unwrap())
            .collect()
    };
    let separated = || TestSample::Values {
        a: values(10.0),
        b: values(0.0),
    };
    let case = |correction: Correction, direction: Direction| {
        let mut case = Case::new(1000, vec![Some(separated()), Some(sample(9.0, 600))]);
        case.frozen.correction = correction;
        let finalist = &mut case.frozen.finalists[0];
        finalist.claim.direction = direction;
        finalist.claim.test = StatTest::Permutation {
            resamples: 999,
            seed: 7,
        };
        let hash = claim_hash(&finalist.claim).unwrap();
        finalist.registration.claim_hash = hash;
        finalist.vault_checks.claim_hash = hash;
        case.evidence[0].claim_hash = hash;
        case
    };
    let count = |correction, direction, m_prior, uses_prior| {
        let frozen = case(correction, direction).frozen;
        let tests = vault_tests(&frozen, m_prior, uses_prior).unwrap();
        assert_eq!(tests.len(), 2);
        assert_eq!(tests[1], Some(frozen.finalists[1].claim.test));
        tests[0].map(|test| match test {
            StatTest::Permutation { resamples, seed: 7 } => resamples,
            other => panic!("{other:?}"),
        })
    };
    use Correction::{BenjaminiHochberg as BH, BenjaminiYekutieli as BY};
    use Direction::{Greater, TwoSided};
    // Look 2 over M = 2,000: alpha / 4.
    assert_eq!(count(BH, Greater, 1000, 1), Some(160_000));
    assert_eq!(count(BH, TwoSided, 1000, 1), Some(320_000));
    let harmonic: f64 = (1..=2000).map(|i| 1.0 / f64::from(i)).sum();
    let by = count(BY, TwoSided, 1000, 1).unwrap();
    assert_eq!(by, (320_000.0 * harmonic).ceil() as u32);
    // With them, a perfect separation is certified. With the old count it could not be: its
    // smallest p-value was twice, or nine times, the level of rank 1.
    let harmonic: f64 = (1..=64).map(|i| 1.0 / f64::from(i)).sum();
    let first_look = (2.0 * 64.0 * harmonic / 0.025).ceil() as u32;
    for (correction, uses_prior, resamples) in [(BH, 1, 160_000), (BY, 0, first_look)] {
        let found = case(correction, TwoSided).certify(0, uses_prior).unwrap();
        assert_eq!(verdicts(&found)[0], VaultVerdict::Certified, "{found:?}");
        assert_eq!(
            found.certificates[0].vault.as_ref().unwrap().test,
            StatTest::Permutation { resamples, seed: 7 }
        );
    }
    // Over the limit: refused here, whatever the Vault would have said.
    assert_eq!(count(BH, TwoSided, 10_000_000, 1), None);
    let mut refused = case(BH, TwoSided);
    refused.evidence[0].sample = None;
    let refused = refused.certify(10_000_000, 1).unwrap();
    assert_eq!(
        verdicts(&refused),
        [VaultVerdict::InsufficientData, VaultVerdict::Certified]
    );
    assert_eq!(refused.certificates[0].p_used.p(), 1.0);
    assert_eq!(refused.certificates[0].rank, 2);
    assert_eq!(
        (refused.summary.denominator, refused.summary.finalists),
        (10_001_000, 2)
    );
}
