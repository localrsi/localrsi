//! Statistics for qualification (section 2.4) and for the B1 metrics (BST-1): Wald and Welch z,
//! Poisson rate z, exact Clopper-Pearson and Wilson bounds.

/// Returned for a nonzero difference with zero estimated variance, so callers stay finite.
const HUGE_Z: f64 = 1.0e6;

/// Successes and rows inside and outside a group.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct Two {
    pub n_in: u64,
    pub k_in: u64,
    pub n_out: u64,
    pub k_out: u64,
}

impl Two {
    pub(super) fn add(&mut self, inside: bool, success: bool) {
        if inside {
            self.n_in += 1;
            self.k_in += u64::from(success);
        } else {
            self.n_out += 1;
            self.k_out += u64::from(success);
        }
    }

    pub(super) fn p_in(&self) -> f64 {
        share(self.k_in, self.n_in)
    }

    pub(super) fn p_out(&self) -> f64 {
        share(self.k_out, self.n_out)
    }

    /// `p_in - p_out`, 0 when a group is empty.
    pub(super) fn diff(&self) -> f64 {
        if self.n_in == 0 || self.n_out == 0 {
            return 0.0;
        }
        self.p_in() - self.p_out()
    }

    /// Unpooled variance of [`Self::diff`].
    pub(super) fn var(&self) -> f64 {
        if self.n_in == 0 || self.n_out == 0 {
            return 0.0;
        }
        let (p, q) = (self.p_in(), self.p_out());
        p * (1.0 - p) / self.n_in as f64 + q * (1.0 - q) / self.n_out as f64
    }

    /// Two-proportion z with the pooled null variance; 0 when a group is empty.
    pub(super) fn pooled_z(&self) -> f64 {
        if self.n_in == 0 || self.n_out == 0 {
            return 0.0;
        }
        let pooled = share(self.k_in + self.k_out, self.n_in + self.n_out);
        let var = pooled * (1.0 - pooled) * (1.0 / self.n_in as f64 + 1.0 / self.n_out as f64);
        ratio_z(self.diff(), var)
    }

    /// Wald two-proportion z; 0 when a group is empty.
    pub(super) fn z(&self) -> f64 {
        if self.n_in == 0 || self.n_out == 0 {
            return 0.0;
        }
        ratio_z(self.diff(), self.var())
    }
}

fn share(k: u64, n: u64) -> f64 {
    if n == 0 { 0.0 } else { k as f64 / n as f64 }
}

/// `diff / sqrt(var)`, kept finite.
pub(super) fn ratio_z(diff: f64, var: f64) -> f64 {
    if var > 0.0 {
        diff / libm::sqrt(var)
    } else if diff > 0.0 {
        HUGE_Z
    } else if diff < 0.0 {
        -HUGE_Z
    } else {
        0.0
    }
}

/// Running count, sum and sum of squares.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct Moments {
    pub n: u64,
    sum: f64,
    squares: f64,
}

impl Moments {
    pub(super) fn add(&mut self, x: f64) {
        self.n += 1;
        self.sum += x;
        self.squares += x * x;
    }

    pub(super) fn mean(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.sum / self.n as f64
        }
    }

    /// Sample variance.
    pub(super) fn var(&self) -> f64 {
        if self.n < 2 {
            return 0.0;
        }
        let n = self.n as f64;
        ((self.squares - self.sum * self.sum / n) / (n - 1.0)).max(0.0)
    }
}

/// Welch z for `mean(a) - mean(b)`; 0 when either side has fewer than 2 values.
pub(super) fn welch_z(a: &Moments, b: &Moments) -> f64 {
    if a.n < 2 || b.n < 2 {
        return 0.0;
    }
    ratio_z(
        a.mean() - b.mean(),
        a.var() / a.n as f64 + b.var() / b.n as f64,
    )
}

/// z for the difference of two Poisson rates `count / exposure`.
pub(super) fn poisson_z(count_a: u64, exposure_a: f64, count_b: u64, exposure_b: f64) -> f64 {
    if exposure_a <= 0.0 || exposure_b <= 0.0 {
        return 0.0;
    }
    let (a, b) = (count_a as f64, count_b as f64);
    ratio_z(
        a / exposure_a - b / exposure_b,
        a / (exposure_a * exposure_a) + b / (exposure_b * exposure_b),
    )
}

/// One-sided upper bound of a binomial proportion with `failures` of `trials`, exact
/// (Clopper-Pearson). It solves `I_p(failures + 1, trials - failures) = confidence` for `p` by
/// bisection on the regularized incomplete beta function. Returns 1 when `trials` is 0, when
/// every trial failed, or when `confidence` is outside `(0, 1)`.
pub fn clopper_pearson_upper(failures: u64, trials: u64, confidence: f64) -> f64 {
    let valid = confidence > 0.0 && confidence < 1.0;
    if trials == 0 || failures >= trials || !valid {
        return 1.0;
    }
    let a = failures as f64 + 1.0;
    let b = (trials - failures) as f64;
    let (mut low, mut high) = (0.0_f64, 1.0_f64);
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        if middle <= low || middle >= high {
            break;
        }
        if regularized_beta(a, b, middle) < confidence {
            low = middle;
        } else {
            high = middle;
        }
    }
    high
}

/// One-sided Wilson score upper bound of a binomial proportion for normal quantile `z`
/// (1.6449 for 95%). Returns 1 when `trials` is 0.
pub fn wilson_upper(failures: u64, trials: u64, z: f64) -> f64 {
    if trials == 0 || !z.is_finite() {
        return 1.0;
    }
    let n = trials as f64;
    let p = failures.min(trials) as f64 / n;
    let z2 = z * z;
    let centre = p + z2 / (2.0 * n);
    let margin = z * libm::sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n));
    ((centre + margin) / (1.0 + z2 / n)).clamp(0.0, 1.0)
}

/// `I_x(a, b)`, continued fraction of Numerical Recipes (section 6.4) with modified Lentz.
fn regularized_beta(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let log_front = libm::lgamma(a + b) - libm::lgamma(a) - libm::lgamma(b)
        + a * libm::log(x)
        + b * libm::log1p(-x);
    let front = libm::exp(log_front);
    if x < (a + 1.0) / (a + b + 2.0) {
        front * beta_fraction(a, b, x) / a
    } else {
        1.0 - front * beta_fraction(b, a, 1.0 - x) / b
    }
}

fn beta_fraction(a: f64, b: f64, x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    const EPSILON: f64 = 1e-16;
    let guard = |value: f64| if value.abs() < TINY { TINY } else { value };
    let (sum, plus, minus) = (a + b, a + 1.0, a - 1.0);
    let mut c = 1.0;
    let mut d = 1.0 / guard(1.0 - sum * x / plus);
    let mut h = d;
    for m in 1..=1_000_u32 {
        let m = f64::from(m);
        let m2 = 2.0 * m;
        let even = m * (b - m) * x / ((minus + m2) * (a + m2));
        d = 1.0 / guard(1.0 + even * d);
        c = guard(1.0 + even / c);
        h *= d * c;
        let odd = -(a + m) * (sum + m) * x / ((a + m2) * (plus + m2));
        d = 1.0 / guard(1.0 + odd * d);
        c = guard(1.0 + odd / c);
        let step = d * c;
        h *= step;
        if (step - 1.0).abs() < EPSILON {
            break;
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `P(X <= x)` for `X ~ Binomial(n, p)`, summed directly in log space.
    fn binomial_cdf(x: u64, n: u64, p: f64) -> f64 {
        (0..=x)
            .map(|k| {
                let (k, n) = (k as f64, n as f64);
                libm::exp(
                    libm::lgamma(n + 1.0) - libm::lgamma(k + 1.0) - libm::lgamma(n - k + 1.0)
                        + k * libm::log(p)
                        + (n - k) * libm::log1p(-p),
                )
            })
            .sum()
    }

    #[test]
    fn clopper_pearson_known_values() {
        assert!((clopper_pearson_upper(0, 10, 0.95) - 0.2589).abs() < 5e-5);
        assert!((clopper_pearson_upper(1, 10, 0.95) - 0.3942).abs() < 5e-5);
        for n in [1_u64, 20, 80, 125, 250] {
            let closed = 1.0 - libm::pow(0.05, 1.0 / n as f64);
            assert!(
                (clopper_pearson_upper(0, n, 0.95) - closed).abs() < 1e-12,
                "{n}"
            );
        }
        for (x, n) in [(3_u64, 80_u64), (4, 100), (6, 125), (1, 2), (37, 50)] {
            let upper = clopper_pearson_upper(x, n, 0.95);
            assert!((binomial_cdf(x, n, upper) - 0.05).abs() < 1e-9, "{x}/{n}");
        }
        assert!((clopper_pearson_upper(0, 10, 0.95) - clopper_pearson_upper(0, 10, 0.90)) > 0.0);
        assert_eq!(
            clopper_pearson_upper(0, 0, 0.95).to_bits(),
            1.0_f64.to_bits()
        );
        assert_eq!(
            clopper_pearson_upper(5, 5, 0.95).to_bits(),
            1.0_f64.to_bits()
        );
        assert_eq!(
            clopper_pearson_upper(1, 5, 1.5).to_bits(),
            1.0_f64.to_bits()
        );
    }

    #[test]
    fn wilson_known_values() {
        assert!((wilson_upper(0, 10, 1.644_853_626_951_472_2) - 0.212_9).abs() < 1e-3);
        assert!((wilson_upper(5, 10, 1.959_963_984_540_054) - 0.763_4).abs() < 1e-3);
        assert_eq!(wilson_upper(0, 0, 1.96).to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn z_helpers_stay_finite() {
        let mut two = Two::default();
        assert_eq!(two.z().to_bits(), 0.0_f64.to_bits());
        two.add(true, true);
        two.add(false, false);
        assert!(two.z().is_finite() && two.z() > 0.0);
        let mut a = Moments::default();
        let mut b = Moments::default();
        for x in [1.0, 2.0, 3.0] {
            a.add(x);
            b.add(x + 10.0);
        }
        assert!(welch_z(&a, &b) < -10.0);
        assert!(poisson_z(10, 10.0, 100, 10.0) < -8.0);
    }
}
