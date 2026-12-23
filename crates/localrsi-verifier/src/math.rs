//! Compensated sums, distribution tails in log space, and the seeded generator.
//!
//! Every tail is computed from its small side (NUM-02) and returned as a natural logarithm, so
//! a p-value keeps its magnitude after `f64` underflows (NUM-01).

use std::f64::consts::{LN_2, PI, SQRT_2};

use localrsi_types::{
    error::VerifyError,
    id::ContentHash,
    num::{FiniteF64, PValue},
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use statrs::function::{erf::erfc, gamma::ln_gamma};

/// `z` with `P(|Z| > z) = 0.05`.
pub(crate) const Z95: f64 = 1.959_963_984_540_054;
/// What a perfect fit reports: below the display bound of `1e-300` (ST-16).
pub(crate) const LN_P_PERFECT: f64 = -301.0 * std::f64::consts::LN_10;
const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_8;

pub(crate) fn invalid(message: impl Into<String>) -> VerifyError {
    VerifyError::Arrow(arrow_schema::ArrowError::InvalidArgumentError(
        message.into(),
    ))
}

pub(crate) fn finite(value: f64) -> Result<FiniteF64, VerifyError> {
    Ok(FiniteF64::new(value)?)
}

/// `ln p` above zero is rounding: a probability is at most 1.
pub(crate) fn p_from_ln(ln_p: f64) -> Result<PValue, VerifyError> {
    // `from_log10(0)` is exactly 1.
    let ln_p = ln_p.min(0.0);
    if ln_p > -600.0 {
        return Ok(PValue::new(ln_p.exp().min(1.0))?);
    }
    Ok(PValue::from_log10(ln_p / std::f64::consts::LN_10)?)
}

/// Neumaier summation (NUM-04).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Sum {
    total: f64,
    carry: f64,
}

impl Sum {
    pub(crate) fn add(&mut self, value: f64) {
        let next = self.total + value;
        self.carry += if self.total.abs() >= value.abs() {
            (self.total - next) + value
        } else {
            (value - next) + self.total
        };
        self.total = next;
    }

    pub(crate) fn get(self) -> f64 {
        self.total + self.carry
    }
}

impl FromIterator<f64> for Sum {
    fn from_iter<I: IntoIterator<Item = f64>>(values: I) -> Self {
        let mut sum = Self::default();
        for value in values {
            sum.add(value);
        }
        sum
    }
}

pub(crate) fn sum(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().collect::<Sum>().get()
}

/// Mean and unbiased variance. Centered on the first value, so equal inputs give exactly 0.
pub(crate) fn mean_variance(values: &[f64]) -> (f64, f64) {
    let Some(&origin) = values.first() else {
        return (0.0, 0.0);
    };
    let n = values.len() as f64;
    let shift = sum(values.iter().map(|x| x - origin)) / n;
    if values.len() < 2 {
        return (origin, 0.0);
    }
    let squares = sum(values.iter().map(|x| (x - origin - shift).powi(2)));
    let slack = sum(values.iter().map(|x| x - origin - shift));
    let variance = ((squares - slack * slack / n) / (n - 1.0)).max(0.0);
    (origin + shift, variance)
}

/// Largest magnitude, or 1 when everything is zero.
pub(crate) fn magnitude(values: impl IntoIterator<Item = f64>) -> f64 {
    let largest = values.into_iter().fold(0.0f64, |m, x| m.max(x.abs()));
    if largest > 0.0 { largest } else { 1.0 }
}

/// `ln(1 - exp(x))` for `x <= 0`. Used only where the result is the large side of a tail.
pub(crate) fn ln_one_minus_exp(x: f64) -> f64 {
    if x > -LN_2 {
        (-x.exp_m1()).ln()
    } else {
        (-x.exp()).ln_1p()
    }
}

// ---------------------------------------------------------------- normal

/// `ln P(Z > z)`.
pub(crate) fn ln_normal_sf(z: f64) -> f64 {
    if z <= 20.0 {
        return (erfc(z / SQRT_2) / 2.0).ln();
    }
    let w = 1.0 / (z * z);
    let series = 1.0 - w * (1.0 - w * (3.0 - w * (15.0 - w * (105.0 - w * 945.0))));
    -z * z / 2.0 - z.ln() - LN_SQRT_2PI + series.ln()
}

#[cfg(test)]
pub(crate) fn normal_sf(z: f64) -> f64 {
    ln_normal_sf(z).exp()
}

/// `z` with `P(Z > z) = p`, for `0 < p < 1`.
pub(crate) fn normal_isf(p: f64) -> f64 {
    let target = p.ln();
    bisect(-40.0, 40.0, |z| ln_normal_sf(z) > target)
}

/// Point where `above` turns from true to false. 100 halvings reach the last bit.
pub(crate) fn bisect(mut low: f64, mut high: f64, above: impl Fn(f64) -> bool) -> f64 {
    for _ in 0..100 {
        let middle = low + (high - low) / 2.0;
        if middle <= low || middle >= high {
            break;
        }
        if above(middle) {
            low = middle;
        } else {
            high = middle;
        }
    }
    low + (high - low) / 2.0
}

// ---------------------------------------------------------------- Student t

/// `ln(Γ(a + 1/2) / Γ(a))`. The series avoids the difference of two large logarithms.
fn ln_gamma_half_step(a: f64) -> f64 {
    if a < 20.0 {
        return ln_gamma(a + 0.5) - ln_gamma(a);
    }
    let w = 1.0 / (a * a);
    let series = -1.0 / 8.0
        + w * (1.0 / 192.0 + w * (-1.0 / 640.0 + w * (17.0 / 14336.0 - w * 31.0 / 18432.0)));
    0.5 * a.ln() + series / a
}

/// Continued fraction of the incomplete beta function (modified Lentz).
fn beta_fraction(a: f64, b: f64, x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let guard = |v: f64| if v.abs() < TINY { TINY } else { v };
    let mut c = 1.0;
    let mut d = 1.0 / guard(1.0 - (a + b) * x / (a + 1.0));
    let mut h = d;
    for m in 1..=20_000 {
        let m = f64::from(m);
        let even = m * (b - m) * x / ((a + 2.0 * m - 1.0) * (a + 2.0 * m));
        d = 1.0 / guard(1.0 + even * d);
        c = guard(1.0 + even / c);
        h *= d * c;
        let odd = -(a + m) * (a + b + m) * x / ((a + 2.0 * m) * (a + 2.0 * m + 1.0));
        d = 1.0 / guard(1.0 + odd * d);
        c = guard(1.0 + odd / c);
        let step = d * c;
        h *= step;
        if (step - 1.0).abs() < 1e-16 {
            break;
        }
    }
    h
}

/// `ln P(|T| > |t|)` for `df > 0`: `I_x(df/2, 1/2)` with `x = df / (df + t²)`.
pub(crate) fn ln_t_two_sided(t: f64, df: f64) -> f64 {
    let t = t.abs();
    if t == 0.0 {
        return 0.0;
    }
    // t²/df without overflow.
    let root = t / df.sqrt();
    if df >= LARGE_DF && root < 1e150 {
        return LN_2 + ln_normal_sf(hill(root * root, df));
    }
    beta_tail(root, df)
}

/// From here on the continued fraction loses `df * 1e-16`, and Hill's expansion is exact.
const LARGE_DF: f64 = 1e5;

/// The normal deviate with the same tail as `t`, for `ratio = t²/df` (Hill, CACM algorithm 395).
fn hill(ratio: f64, df: f64) -> f64 {
    let a = df - 0.5;
    let b = 48.0 * a * a;
    let y = a * ratio.ln_1p();
    let correction = ((-0.4 * y - 3.3) * y - 24.0) * y - 85.5;
    ((correction / (0.8 * y * y + 100.0 + b) + y + 3.0) / b + 1.0) * y.sqrt()
}

fn beta_tail(root: f64, df: f64) -> f64 {
    let (ln_x, ln_y) = if root < 1e150 {
        let ratio = root * root;
        (-ratio.ln_1p(), -(1.0 / ratio).ln_1p())
    } else {
        (-2.0 * root.ln(), 0.0)
    };
    let (a, b) = (df / 2.0, 0.5);
    // ln(1/B(a, 1/2)) = ln Γ(a + 1/2) - ln Γ(a) - ln Γ(1/2)
    let front = a * ln_x + b * ln_y + ln_gamma_half_step(a) - 0.5 * PI.ln();
    let x = ln_x.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        front - a.ln() + beta_fraction(a, b, x).ln()
    } else {
        // Here p is above 0.05, so its complement is the side that converges.
        let lower = front - b.ln() + beta_fraction(b, a, ln_y.exp()).ln();
        ln_one_minus_exp(lower.min(-f64::MIN_POSITIVE))
    }
}

/// `t` with `P(|T| > t) = 0.05`.
pub(crate) fn t_critical95(df: f64) -> f64 {
    let target = 0.05f64.ln();
    let exponent = bisect(0.0, 700.0, |e| ln_t_two_sided(e.exp(), df) > target);
    exponent.exp()
}

// ---------------------------------------------------------------- chi-square

/// `ln P(X² > x)` with `df` degrees of freedom: the upper incomplete gamma function.
pub(crate) fn ln_chi_square_sf(x: f64, df: f64) -> f64 {
    let (a, x) = (df / 2.0, x / 2.0);
    if x <= 0.0 {
        return 0.0;
    }
    let front = a * x.ln() - x - ln_gamma(a);
    if x < a + 1.0 {
        // The lower side converges here, and the tail is above 0.3.
        let (mut term, mut total, mut k) = (1.0 / a, 1.0 / a, a);
        while term > total * 1e-17 {
            k += 1.0;
            term *= x / k;
            total += term;
        }
        return ln_one_minus_exp((front + total.ln()).min(-f64::MIN_POSITIVE));
    }
    let mut b = x + 1.0 - a;
    let mut c = 1e300;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..=100_000 {
        let i = f64::from(i);
        let numerator = -i * (i - a);
        b += 2.0;
        d = 1.0 / (numerator * d + b);
        c = b + numerator / c;
        let step = d * c;
        h *= step;
        if (step - 1.0).abs() < 1e-16 {
            break;
        }
    }
    front + h.ln()
}

// ---------------------------------------------------------------- hypergeometric

/// Error of Stirling's formula: `ln n! - ln(√(2πn) (n/e)^n)`.
fn stirling_error(n: f64) -> f64 {
    const TABLE: [f64; 16] = [
        0.0,
        0.081_061_466_795_327_26,
        0.041_340_695_955_409_29,
        0.027_677_925_684_998_34,
        0.020_790_672_103_765_093,
        0.016_644_691_189_821_193,
        0.013_876_128_823_070_748,
        0.011_896_709_945_891_77,
        0.010_411_265_261_972_096,
        0.009_255_462_182_712_733,
        0.008_330_563_433_362_87,
        0.007_573_675_487_951_841,
        0.006_942_840_107_209_53,
        0.006_408_994_188_004_207,
        0.005_951_370_112_758_848,
        0.005_554_733_551_962_801,
    ];
    if n <= 15.0 {
        return TABLE.get(n as usize).copied().unwrap_or(0.0);
    }
    let w = 1.0 / (n * n);
    (1.0 / 12.0 - w * (1.0 / 360.0 - w * (1.0 / 1260.0 - w * (1.0 / 1680.0 - w * (1.0 / 1188.0)))))
        / n
}

/// Loader's deviance term `x ln(x/m) + m - x`.
fn deviance(x: f64, m: f64) -> f64 {
    if (x - m).abs() < 0.1 * (x + m) {
        let v = (x - m) / (x + m);
        let mut total = (x - m) * v;
        let mut term = 2.0 * x * v;
        for j in 1..1000 {
            term *= v * v;
            let next = total + term / f64::from(2 * j + 1);
            if next == total {
                break;
            }
            total = next;
        }
        return total;
    }
    x * (x / m).ln() + m - x
}

/// `ln` of the binomial probability of `x` in `n` (Loader's `dbinom_raw`).
fn ln_binomial(x: f64, n: f64, p: f64, q: f64) -> f64 {
    if x == 0.0 {
        return if n == 0.0 {
            0.0
        } else if p < 0.1 {
            -deviance(n, n * q) - n * p
        } else {
            n * q.ln()
        };
    }
    if x == n {
        return if q < 0.1 {
            -deviance(n, n * p) - n * q
        } else {
            n * p.ln()
        };
    }
    let core = stirling_error(n)
        - stirling_error(x)
        - stirling_error(n - x)
        - deviance(x, n * p)
        - deviance(n - x, n * q);
    core - 0.5 * ((2.0 * PI).ln() + x.ln() + (-x / n).ln_1p())
}

/// First cell of a 2x2 table with row sums `n1`, `n2` and first column sum `k`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Hypergeometric {
    pub(crate) n1: u64,
    pub(crate) n2: u64,
    pub(crate) k: u64,
}

impl Hypergeometric {
    pub(crate) fn low(self) -> u64 {
        self.k.saturating_sub(self.n2)
    }

    pub(crate) fn high(self) -> u64 {
        self.k.min(self.n1)
    }

    pub(crate) fn mode(self) -> u64 {
        let numerator = (u128::from(self.k) + 1) * (u128::from(self.n1) + 1);
        let mode = numerator / (u128::from(self.n1) + u128::from(self.n2) + 2);
        u64::try_from(mode)
            .unwrap_or(u64::MAX)
            .clamp(self.low(), self.high())
    }

    pub(crate) fn ln_pmf(self, x: u64) -> f64 {
        let total = self.n1 as f64 + self.n2 as f64;
        let (k, n1, n2, x) = (self.k as f64, self.n1 as f64, self.n2 as f64, x as f64);
        if k == 0.0 || k == total {
            return 0.0;
        }
        let (p, q) = (k / total, (total - k) / total);
        ln_binomial(x, n1, p, q) + ln_binomial(k - x, n2, p, q) - ln_binomial(k, total, p, q)
    }

    /// `P(x + 1) / P(x)`.
    pub(crate) fn ratio_up(self, x: u64) -> f64 {
        let above = u128::from(self.n1 - x) * u128::from(self.k - x);
        let below =
            u128::from(x + 1) * (u128::from(self.n2) + u128::from(x) + 1 - u128::from(self.k));
        above as f64 / below as f64
    }

    /// `Σ P(j) / P(from)` for `j` from `from` up to `high`, or down to `low`, stopping when the
    /// terms no longer count. `from` must not lie on the far side of the mode.
    fn relative_tail(self, from: u64, upward: bool) -> f64 {
        let (mut x, mut term, mut total) = (from, 1.0, Sum::default());
        total.add(1.0);
        loop {
            if upward {
                if x >= self.high() {
                    break;
                }
                term *= self.ratio_up(x);
                x += 1;
            } else {
                if x <= self.low() {
                    break;
                }
                x -= 1;
                term /= self.ratio_up(x);
            }
            total.add(term);
            if term < 1e-18 * total.get() {
                break;
            }
        }
        total.get()
    }

    /// `ln P(X >= x)`.
    pub(crate) fn ln_upper(self, x: u64) -> f64 {
        let mode = self.mode();
        if x <= self.low() {
            return 0.0;
        }
        if x >= mode {
            return self.ln_pmf(x) + self.relative_tail(x, true).ln();
        }
        // The tail holds the mode: sum outward from it, both ways.
        let up = self.relative_tail(mode, true);
        let (mut j, mut term, mut down) = (mode, 1.0, Sum::default());
        while j > x {
            j -= 1;
            term /= self.ratio_up(j);
            down.add(term);
            if term < 1e-18 {
                break;
            }
        }
        (self.ln_pmf(mode) + (up + down.get()).ln()).min(0.0)
    }

    /// `ln P(X <= x)`.
    pub(crate) fn ln_lower(self, x: u64) -> f64 {
        // Swap the rows: n2-row counts are k - X.
        let swapped = Self {
            n1: self.n2,
            n2: self.n1,
            k: self.k,
        };
        swapped.ln_upper(self.k - x.min(self.k))
    }

    /// `ln` of the sum of every `P(j) <= P(x) (1 + 1e-7)`.
    pub(crate) fn ln_two_sided(self, x: u64) -> f64 {
        const TIE: f64 = 1e-7;
        let (mode, observed) = (self.mode(), self.ln_pmf(x));
        let near = |j: u64| self.ln_pmf(j) - observed <= TIE;
        if near(mode) {
            return 0.0;
        }
        let own = self.relative_tail(x, x > mode);
        // The probability falls monotonically away from the mode: find where the other tail starts.
        let start = if x > mode {
            if near(self.low()) {
                let (mut inside, mut outside) = (self.low(), mode);
                while outside - inside > 1 {
                    let middle = inside + (outside - inside) / 2;
                    if near(middle) {
                        inside = middle;
                    } else {
                        outside = middle;
                    }
                }
                Some(inside)
            } else {
                None
            }
        } else if near(self.high()) {
            let (mut outside, mut inside) = (mode, self.high());
            while inside - outside > 1 {
                let middle = outside + (inside - outside) / 2;
                if near(middle) {
                    inside = middle;
                } else {
                    outside = middle;
                }
            }
            Some(inside)
        } else {
            None
        };
        let other = start.map_or(0.0, |start| {
            (self.ln_pmf(start) - observed).exp() * self.relative_tail(start, x < mode)
        });
        (observed + (own + other).ln()).min(0.0)
    }

    /// One draw by inversion, walking outward from the mode. About one standard deviation of steps.
    pub(crate) fn sample(self, ln_mode: f64, random: &mut Random) -> u64 {
        let mode = self.mode();
        let top = ln_mode.exp();
        let mut left = random.unit() - top;
        let (mut up, mut p_up) = (mode, top);
        let (mut down, mut p_down) = (mode, top);
        while left > 0.0 {
            let (can_up, can_down) = (up < self.high(), down > self.low());
            if !can_up && !can_down {
                break;
            }
            if can_up {
                p_up *= self.ratio_up(up);
                up += 1;
                left -= p_up;
                if left <= 0.0 {
                    return up;
                }
            }
            if can_down {
                down -= 1;
                p_down /= self.ratio_up(down);
                left -= p_down;
                if left <= 0.0 {
                    return down;
                }
            }
            if p_up < 1e-20 && p_down < 1e-20 {
                break;
            }
        }
        mode
    }
}

// ---------------------------------------------------------------- randomness

/// ChaCha8 with its own integer and float mapping, so a `rand` upgrade cannot change a result.
#[derive(Debug, Clone)]
pub(crate) struct Random(ChaCha8Rng);

impl Random {
    pub(crate) fn new(domain: &str, parts: &[&[u8]]) -> Self {
        Self(ChaCha8Rng::from_seed(
            ContentHash::of_parts(domain, parts).0,
        ))
    }

    /// 64 random bits.
    pub(crate) fn bits(&mut self) -> u64 {
        self.0.next_u64()
    }

    /// Uniform on `[0, 1)`, 53 bits.
    pub(crate) fn unit(&mut self) -> f64 {
        (self.0.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Uniform on `0..n`, without bias (Lemire). `n > 0`.
    pub(crate) fn below(&mut self, n: usize) -> usize {
        let n = n.max(1) as u64;
        loop {
            let wide = u128::from(self.0.next_u64()) * u128::from(n);
            if (wide as u64) >= n.wrapping_neg() % n {
                return (wide >> 64) as usize;
            }
        }
    }

    pub(crate) fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, self.below(i + 1));
        }
    }

    /// Standard normal, for simulations in tests.
    #[cfg(test)]
    pub(crate) fn normal(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.unit()).ln()).sqrt();
        radius * (2.0 * PI * self.unit()).cos()
    }
}

#[cfg(test)]
pub(crate) fn close(found: f64, wanted: f64, relative: f64) {
    let error = (found - wanted).abs() / wanted.abs().max(f64::MIN_POSITIVE);
    assert!(
        error <= relative,
        "found {found:e}, wanted {wanted:e}, relative error {error:e}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stirling_table_matches_the_factorials() {
        let mut ln_factorial = 0.0;
        for n in 1..=40 {
            let n = f64::from(n);
            ln_factorial += n.ln();
            let exact = ln_factorial - (LN_SQRT_2PI + 0.5 * n.ln() + n * n.ln() - n);
            assert!((stirling_error(n) - exact).abs() < 1e-13, "{n}");
        }
    }

    #[test]
    fn hypergeometric_sums_to_one() {
        for (n1, n2, k) in [(5, 7, 4), (30, 20, 25), (400, 900, 700), (3, 3, 6)] {
            let h = Hypergeometric { n1, n2, k };
            let total = sum((h.low()..=h.high()).map(|x| h.ln_pmf(x).exp()));
            close(total, 1.0, 1e-12);
            for x in h.low()..=h.high() {
                let upper = sum((x..=h.high()).map(|x| h.ln_pmf(x).exp()));
                let lower = sum((h.low()..=x).map(|x| h.ln_pmf(x).exp()));
                close(h.ln_upper(x).exp(), upper, 1e-11);
                close(h.ln_lower(x).exp(), lower, 1e-11);
            }
        }
    }

    #[test]
    fn st_20_normal_tail_is_continuous_and_never_zero() {
        // Vector of ST-20 at z = 40.
        let log10 = (LN_2 + ln_normal_sf(40.0)) / std::f64::consts::LN_10;
        assert!((log10 + 349.135_98).abs() < 5e-6, "{log10}");
        close(ln_normal_sf(20.0 + 1e-12), ln_normal_sf(20.0), 1e-11);
        close(normal_sf(Z95), 0.025, 1e-10);
        close(normal_isf(0.025), Z95, 1e-10);
        assert!(ln_normal_sf(1e100).is_finite());
    }

    #[test]
    fn student_tail_agrees_with_closed_forms() {
        for t in [1e-6, 0.3, 1.0, 2.5, 40.0, 1e6] {
            // df 1: 1 - (2/π) atan t = (2/π) atan(1/t).
            close(
                ln_t_two_sided(t, 1.0).exp(),
                2.0 / PI * (1.0 / t).atan(),
                1e-12,
            );
            // df 2: 1 - t/√(2 + t²) = 2 / (√(2+t²) (√(2+t²) + t)).
            let root = (2.0 + t * t).sqrt();
            close(
                ln_t_two_sided(t, 2.0).exp(),
                2.0 / (root * (root + t)),
                1e-12,
            );
        }
        // Large df approaches the normal: the first correction is (z³ + z)/(4 df) φ(z).
        let df = 1e9;
        close(ln_t_two_sided(3.0, df).exp(), 2.0 * normal_sf(3.0), 1e-7);
        close(t_critical95(1e12), Z95, 1e-10);
        close(t_critical95(1.0), 12.706_204_736_174_7, 1e-11);
        // Both methods agree where one takes over from the other.
        for t in [1e-3, 0.5, 1.96, 5.0, 30.0, 300.0] {
            let root = t / LARGE_DF.sqrt();
            let expansion = LN_2 + ln_normal_sf(hill(root * root, LARGE_DF));
            // NUM-09 allows more below p = 1e-100.
            let allowed = if expansion < -230.0 { 1e-6 } else { 3e-10 };
            assert!(
                (expansion - beta_tail(root, LARGE_DF)).abs() < allowed,
                "{t}"
            );
        }
        assert!(ln_t_two_sided(1e200, 5.0).is_finite());
        assert!(ln_t_two_sided(1e200, 5.0) < -2000.0);
    }

    #[test]
    fn chi_square_tail_agrees_with_closed_forms() {
        for x in [1e-9, 0.5, 1.9, 2.1, 30.0, 5000.0] {
            // df 2 is exponential, df 4 has one more term, df 1 is a squared normal.
            close(ln_chi_square_sf(x, 2.0), -x / 2.0, 1e-9);
            close(ln_chi_square_sf(x, 4.0), -x / 2.0 + (x / 2.0).ln_1p(), 1e-6);
            let normal = LN_2 + ln_normal_sf(x.sqrt());
            close(ln_chi_square_sf(x, 1.0), normal, 1e-9);
        }
    }

    #[test]
    fn sums_keep_small_terms() {
        assert_eq!(sum([1e100, 1.0, -1e100]), 1.0);
        assert_eq!(mean_variance(&[0.1; 7]), (0.1, 0.0));
    }

    #[test]
    fn hypergeometric_samples_follow_the_distribution() {
        let h = Hypergeometric {
            n1: 12,
            n2: 9,
            k: 8,
        };
        let mut random = Random::new("test", &[]);
        let ln_mode = h.ln_pmf(h.mode());
        let mut counts = [0u32; 9];
        for _ in 0..40_000 {
            counts[h.sample(ln_mode, &mut random) as usize] += 1;
        }
        for x in h.low()..=h.high() {
            let expected = h.ln_pmf(x).exp();
            let found = f64::from(counts[x as usize]) / 40_000.0;
            assert!((found - expected).abs() < 4.0 * (expected / 40_000.0).sqrt() + 1e-9);
        }
    }
}
