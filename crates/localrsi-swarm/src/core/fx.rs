//! Integer and fixed-point arithmetic of the reducer (CP-22).
//!
//! `ln`, `exp` and `pow` of the platform can differ in the last bit between machines, and a replay
//! must agree bit for bit. Everything here is exact integer arithmetic.

/// Q32.32.
pub(crate) type Q32 = i64;
pub(crate) const ONE: Q32 = 1 << 32;

/// `floor(log2(x) * 2^16)` up to an error of one unit, by repeated squaring. 0 for `x <= 1`.
#[must_use]
pub(crate) const fn log2_q16(x: u64) -> u64 {
    if x <= 1 {
        return 0;
    }
    let whole = x.ilog2() as u64;
    // The mantissa in [1, 2), as Q1.63.
    let mut mantissa = (x as u128) << (63 - whole);
    let mut fraction = 0u64;
    let mut bit = 0;
    while bit < 16 {
        mantissa = (mantissa * mantissa) >> 63;
        fraction <<= 1;
        if mantissa >> 64 != 0 {
            mantissa >>= 1;
            fraction |= 1;
        }
        bit += 1;
    }
    (whole << 16) | fraction
}

/// `ln` of a Q32.32 value of at least 1, as Q16.16. 45426 is `ln(2) * 2^16`.
#[must_use]
pub(crate) const fn ln_of_q32(x: Q32) -> u64 {
    if x <= ONE {
        return 0;
    }
    ((log2_q16(x as u64) - (32 << 16)) * 45_426) >> 16
}

/// `a * b` in Q32.32.
#[must_use]
pub(crate) const fn mul(a: Q32, b: Q32) -> Q32 {
    clamp_i128((a as i128 * b as i128) >> 32)
}

/// `a / b` in Q32.32. 0 when `b` is 0.
#[must_use]
pub(crate) const fn div(a: Q32, b: Q32) -> Q32 {
    if b == 0 {
        return 0;
    }
    clamp_i128(((a as i128) << 32) / b as i128)
}

/// `sqrt(x)` in Q32.32. 0 for negative input.
#[must_use]
pub(crate) const fn sqrt(x: Q32) -> Q32 {
    if x <= 0 {
        return 0;
    }
    ((x as u128) << 32).isqrt() as Q32
}

const fn clamp_i128(x: i128) -> i64 {
    if x > i64::MAX as i128 {
        i64::MAX
    } else if x < i64::MIN as i128 {
        i64::MIN
    } else {
        x as i64
    }
}

/// `sqrt(ln(total) / (2 * count))`, the exploration term of UCB1. Both arguments are Q32.32.
#[must_use]
pub(crate) const fn ucb_radius(total: Q32, count: Q32) -> Q32 {
    let ln = (ln_of_q32(total) as i64) << 16;
    sqrt(div(ln, count.saturating_mul(2)))
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    /// `floor(log2(x) * 2^16)` is `n` exactly when `2^n <= x^65536 < 2^(n+1)`. Both sides are
    /// too large to compute, so the bound is checked with 256-bit products of the mantissa,
    /// rounded down and up.
    fn bounds(x: u64) -> (u64, u64) {
        let whole = u64::from(x.ilog2());
        let (mut low, mut high) = (
            (u128::from(x)) << (127 - whole),
            (u128::from(x)) << (127 - whole),
        );
        let (mut floor, mut ceil) = (0u64, 0u64);
        for _ in 0..16 {
            let (down, up) = (square(low, false), square(high, true));
            (low, floor) = (down.0, (floor << 1) | down.1);
            (high, ceil) = (up.0, (ceil << 1) | up.1);
        }
        ((whole << 16) | floor, (whole << 16) | ceil)
    }

    /// Squares a Q1.127 value and halves it when the result reaches 2.
    fn square(value: u128, round_up: bool) -> (u128, u64) {
        let (a, b) = (value >> 64, value & u128::from(u64::MAX));
        let cross = a * b;
        let low = b * b;
        let mut carry = (low >> 64) + 2 * (cross & u128::from(u64::MAX));
        if round_up {
            carry += 1;
        }
        // The square as Q2.126 in the upper 128 bits.
        let mut upper = a * a + 2 * (cross >> 64) + (carry >> 64);
        if round_up {
            upper += 1;
        }
        if upper >> 127 != 0 {
            (upper, 1)
        } else {
            (upper << 1, 0)
        }
    }

    #[test]
    fn cp_22_log2_matches_reference() {
        for power in 0..64u64 {
            assert_eq!(log2_q16(1 << power), power << 16);
        }
        assert_eq!(log2_q16(3), 103_872);
        assert_eq!(log2_q16(10), 217_705);
        assert_eq!(ln_of_q32(1_000 * ONE), 452_705);
    }

    proptest! {
        #[test]
        fn cp_22_log2_is_within_one_unit(x in 2u64..) {
            let (low, high) = bounds(x);
            prop_assert!(low <= high && high - low <= 1);
            let value = log2_q16(x);
            prop_assert!(value + 1 >= low && value <= high, "{x}: {value} not in {low}..={high}");
        }

        #[test]
        fn cp_22_square_roots_are_floors(x in 0i64..i64::MAX) {
            let root = u128::from(sqrt(x) as u64);
            let scaled = (x as u128) << 32;
            prop_assert!(root * root <= scaled && (root + 1) * (root + 1) > scaled);
        }

        #[test]
        fn division_reverses_multiplication(a in -30_000i64..30_000, b in 1i64..60_000) {
            let product = mul(a << 32, b << 32);
            prop_assert_eq!(div(product, b << 32), a << 32);
        }
    }

    #[test]
    fn extreme_values_saturate_instead_of_wrapping() {
        assert_eq!(mul(i64::MAX, i64::MAX), i64::MAX);
        assert_eq!(mul(i64::MIN, i64::MAX), i64::MIN);
        assert_eq!(div(1, 0), 0);
        assert_eq!(log2_q16(0), 0);
        assert_eq!(log2_q16(u64::MAX), (64 << 16) - 1);
        assert_eq!(ucb_radius(ONE, ONE), 0);
    }
}
