//! Random streams of `06` section 2.2 and the numeric helpers that must give the same bytes on
//! arm64 and x86_64: `ln`, `exp` and `sqrt` come from `libm`, and no fused multiply-add is used.

const KEY_CONTEXT: &str = "localrsi trapbench v1";
const SPLIT_CONTEXT: &str = "localrsi trapbench v1 split";
/// 2^-53.
const INV_2_53: f64 = 1.0 / 9_007_199_254_740_992.0;
/// 2^-54, added before the inverse normal so its argument is never 0.
const HALF_ULP: f64 = INV_2_53 / 2.0;
const BUFFER: usize = 512;

/// One column's stream:
/// `key = blake3::derive_key("localrsi trapbench v1", seed_le64 || scenario || 0 || table || 0 || column)`,
/// then the BLAKE3 XOF of `key`, read as little-endian `u64` words.
pub(super) struct Stream {
    reader: blake3::OutputReader,
    buffer: [u8; BUFFER],
    position: usize,
}

impl Stream {
    pub(super) fn new(seed: u64, scenario: &str, table: &str, column: &str) -> Self {
        let mut material = Vec::with_capacity(10 + scenario.len() + table.len() + column.len());
        material.extend_from_slice(&seed.to_le_bytes());
        material.extend_from_slice(scenario.as_bytes());
        material.push(0);
        material.extend_from_slice(table.as_bytes());
        material.push(0);
        material.extend_from_slice(column.as_bytes());
        let key = blake3::derive_key(KEY_CONTEXT, &material);
        let mut hasher = blake3::Hasher::new();
        hasher.update(&key);
        Self {
            reader: hasher.finalize_xof(),
            buffer: [0; BUFFER],
            position: BUFFER,
        }
    }

    fn next_u64(&mut self) -> u64 {
        if self.position >= BUFFER {
            self.reader.fill(&mut self.buffer);
            self.position = 0;
        }
        let mut word = [0_u8; 8];
        if let Some(bytes) = self.buffer.get(self.position..self.position + 8) {
            word.copy_from_slice(bytes);
        }
        self.position += 8;
        u64::from_le_bytes(word)
    }

    /// `U = (x >> 11) * 2^-53`, uniform on `[0, 1)`.
    pub(super) fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * INV_2_53
    }

    /// `Z = PPND16(U + 2^-54)`.
    pub(super) fn normal(&mut self) -> f64 {
        ppnd16(self.uniform() + HALF_ULP)
    }

    /// Uniform integer in `0..n`, from one uniform draw. `n = 0` returns 0.
    pub(super) fn below(&mut self, n: usize) -> usize {
        let draw = (self.uniform() * n as f64) as usize;
        draw.min(n.saturating_sub(1))
    }

    pub(super) fn chance(&mut self, p: f64) -> bool {
        self.uniform() < p
    }

    /// Index drawn with probability proportional to `weights`, from one uniform draw.
    pub(super) fn weighted(&mut self, weights: &[f64]) -> usize {
        let total: f64 = weights.iter().sum();
        let mut target = self.uniform() * total;
        for (index, weight) in weights.iter().enumerate() {
            if target < *weight {
                return index;
            }
            target -= weight;
        }
        weights.len().saturating_sub(1)
    }
}

/// Key of the generator's own entity split, used only to qualify scenarios (`06`, section 2.4).
pub(super) fn split_key(seed: u64, scenario: &str) -> [u8; 32] {
    let mut material = seed.to_le_bytes().to_vec();
    material.extend_from_slice(scenario.as_bytes());
    blake3::derive_key(SPLIT_CONTEXT, &material)
}

/// `keyed_blake3(entity_id_le32) mod 100`; Discovery is `< 60`.
pub(super) fn bucket(key: &[u8; 32], entity_id: u32) -> u8 {
    let hash = blake3::keyed_hash(key, &entity_id.to_le_bytes());
    let mut word = [0_u8; 8];
    if let Some(bytes) = hash.as_bytes().get(..8) {
        word.copy_from_slice(bytes);
    }
    u8::try_from(u64::from_le_bytes(word) % 100).unwrap_or(u8::MAX)
}

pub(super) fn logistic(x: f64) -> f64 {
    1.0 / (1.0 + libm::exp(-x))
}

pub(super) fn logit(p: f64) -> f64 {
    libm::log(p / (1.0 - p))
}

/// Inverse standard normal CDF, Wichura (1988) algorithm AS 241, `PPND16`. About 16 digits.
#[allow(
    clippy::excessive_precision,
    reason = "the coefficients are copied as published in AS 241"
)]
pub(super) fn ppnd16(p: f64) -> f64 {
    const SPLIT1: f64 = 0.425;
    const SPLIT2: f64 = 5.0;
    const CONST1: f64 = 0.180625;
    const CONST2: f64 = 1.6;
    const A: [f64; 8] = [
        3.3871328727963666080e0,
        1.3314166789178437745e+2,
        1.9715909503065514427e+3,
        1.3731693765509461125e+4,
        4.5921953931549871457e+4,
        6.7265770927008700853e+4,
        3.3430575583588128105e+4,
        2.5090809287301226727e+3,
    ];
    const B: [f64; 8] = [
        1.0,
        4.2313330701600911252e+1,
        6.8718700749205790830e+2,
        5.3941960214247511077e+3,
        2.1213794301586595867e+4,
        3.9307895800092710610e+4,
        2.8729085735721942674e+4,
        5.2264952788528545610e+3,
    ];
    const C: [f64; 8] = [
        1.42343711074968357734e0,
        4.63033784615654529590e0,
        5.76949722146069140550e0,
        3.64784832476320460504e0,
        1.27045825245236838258e0,
        2.41780725177450611770e-1,
        2.27238449892691845833e-2,
        7.74545014278341407640e-4,
    ];
    const D: [f64; 8] = [
        1.0,
        2.05319162663775882187e0,
        1.67638483018380384940e0,
        6.89767334985100004550e-1,
        1.48103976427480074590e-1,
        1.51986665636164571966e-2,
        5.47593808499534494600e-4,
        1.05075007164441684324e-9,
    ];
    const E: [f64; 8] = [
        6.65790464350110377720e0,
        5.46378491116411436990e0,
        1.78482653991729133580e0,
        2.96560571828504891230e-1,
        2.65321895265761230930e-2,
        1.24266094738807843860e-3,
        2.71155556874348757815e-5,
        2.01033439929228813265e-7,
    ];
    const F: [f64; 8] = [
        1.0,
        5.99832206555887937690e-1,
        1.36929880922735805310e-1,
        1.48753612908506148525e-2,
        7.86869131145613259100e-4,
        1.84631831751005468180e-5,
        1.42151175831644588870e-7,
        2.04426310338993978564e-15,
    ];

    // Keep the argument inside (0, 1): `U + 2^-54` rounds to 1.0 for the largest `U`.
    let p = p.clamp(HALF_ULP, 1.0 - INV_2_53);
    let q = p - 0.5;
    if q.abs() <= SPLIT1 {
        let r = CONST1 - q * q;
        return q * horner(&A, r) / horner(&B, r);
    }
    let tail = if q < 0.0 { p } else { 1.0 - p };
    let mut r = libm::sqrt(-libm::log(tail));
    let value = if r <= SPLIT2 {
        r -= CONST2;
        horner(&C, r) / horner(&D, r)
    } else {
        r -= SPLIT2;
        horner(&E, r) / horner(&F, r)
    };
    if q < 0.0 { -value } else { value }
}

/// `c[0] + c[1] x + … + c[7] x^7` by Horner's rule, with separate multiply and add.
fn horner(coefficients: &[f64; 8], x: f64) -> f64 {
    coefficients
        .iter()
        .rev()
        .fold(0.0, |accumulator, coefficient| {
            accumulator * x + coefficient
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_are_deterministic_and_independent_per_column() {
        let mut a = Stream::new(1, "S1-1", "fact", "outcome");
        let mut b = Stream::new(1, "S1-1", "fact", "outcome");
        let mut c = Stream::new(1, "S1-1", "fact", "channel");
        let first: Vec<f64> = (0..200).map(|_| a.uniform()).collect();
        let again: Vec<f64> = (0..200).map(|_| b.uniform()).collect();
        let other: Vec<f64> = (0..200).map(|_| c.uniform()).collect();
        assert_eq!(first, again);
        assert_ne!(first, other);
        assert!(first.iter().all(|u| (0.0..1.0).contains(u)));
        let mean = first.iter().sum::<f64>() / 200.0;
        assert!((mean - 0.5).abs() < 0.08, "mean {mean}");
    }

    #[test]
    fn inverse_normal_matches_known_quantiles() {
        assert!((ppnd16(0.975) - 1.959_963_984_540_054).abs() < 1e-14);
        assert!((ppnd16(0.5)).abs() < 1e-15);
        assert!((ppnd16(0.025) + 1.959_963_984_540_054).abs() < 1e-14);
        assert!((ppnd16(1e-10) + 6.361_340_902_404_056).abs() < 1e-9);
        assert!(ppnd16(1.0).is_finite() && ppnd16(0.0).is_finite());
    }

    #[test]
    fn buckets_split_about_sixty_forty() {
        let key = split_key(3, "S1-2");
        let discovery = (1..=10_000_u32).filter(|id| bucket(&key, *id) < 60).count();
        assert!((5_800..=6_200).contains(&discovery), "{discovery}");
    }
}
