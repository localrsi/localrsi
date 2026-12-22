//! Near-duplicate text: MinHash with 128 permutations, then the exact Jaccard index (SP-02).

use std::collections::HashMap;

const PERMUTATIONS: usize = 128;
/// 16 bands of 8 rows find a pair with a Jaccard index of 0.9 with probability 0.9998.
const BAND: usize = 8;
/// Longer texts are compared on their first shingles only.
const SHINGLES_MAX: usize = 4_096;
/// Members of one bucket that a new text is compared with, so one hot bucket stays linear.
const COMPARE_MAX: usize = 8;
/// Shorter texts repeat by chance ("no issues found"). Exact duplicates cover them.
pub(crate) const MIN_WORDS: usize = 5;

/// SplitMix64: a fixed bijection of 64-bit words.
const fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn word_hash(word: &str) -> u64 {
    // FNV-1a over lowercase characters.
    word.chars()
        .flat_map(char::to_lowercase)
        .fold(0xcbf2_9ce4_8422_2325, |hash, c| {
            (hash ^ u64::from(u32::from(c))).wrapping_mul(0x0100_0000_01b3)
        })
}

/// Sorted distinct hashes of word trigrams. `None` for a short text.
fn shingles(text: &str) -> Option<Vec<u64>> {
    let words: Vec<u64> = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .take(SHINGLES_MAX + 2)
        .map(word_hash)
        .collect();
    if words.len() < MIN_WORDS {
        return None;
    }
    let mut out: Vec<u64> = words
        .windows(3)
        .map(|w| w.iter().fold(0, |hash, word| mix(hash ^ word)))
        .collect();
    out.sort_unstable();
    out.dedup();
    Some(out)
}

fn jaccard(a: &[u64], b: &[u64]) -> f64 {
    let (mut i, mut j, mut both) = (0, 0, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                both += 1;
                i += 1;
                j += 1;
            }
        }
    }
    both as f64 / (a.len() + b.len() - both).max(1) as f64
}

/// Pairs of rows whose texts have a Jaccard index of at least `threshold`. Each row is linked to
/// an earlier one, so the pairs span the clusters without listing every combination.
pub(crate) fn near_duplicates<'a>(
    texts: impl Iterator<Item = (usize, &'a str)>,
    threshold: f64,
) -> Vec<(usize, usize)> {
    let keys: Vec<u64> = (0..PERMUTATIONS as u64)
        .map(|i| mix(i ^ 0x6c72_7369))
        .collect();
    let mut kept: Vec<(usize, Vec<u64>)> = vec![];
    let mut buckets: HashMap<(usize, u64), Vec<usize>> = HashMap::new();
    let mut pairs = vec![];
    for (row, text) in texts {
        let Some(set) = shingles(text) else { continue };
        let mut signature = [u64::MAX; PERMUTATIONS];
        for shingle in &set {
            for (slot, key) in signature.iter_mut().zip(&keys) {
                *slot = (*slot).min(mix(shingle ^ key));
            }
        }
        let bands: Vec<(usize, u64)> = signature
            .chunks_exact(BAND)
            .map(|band| band.iter().fold(0, |hash, v| mix(hash ^ v)))
            .enumerate()
            .collect();
        let found = bands.iter().find_map(|band| {
            buckets
                .get(band)?
                .iter()
                .take(COMPARE_MAX)
                .find(|other| jaccard(&kept[**other].1, &set) >= threshold)
                .copied()
        });
        if let Some(other) = found {
            pairs.push((kept[other].0, row));
        }
        let id = kept.len();
        kept.push((row, set));
        for band in bands {
            let bucket = buckets.entry(band).or_default();
            if bucket.len() < COMPARE_MAX {
                bucket.push(id);
            }
        }
    }
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sentence(seed: usize, words: usize) -> String {
        (0..words)
            .map(|i| format!("w{}", mix((seed * 1_000 + i) as u64) % 5_000))
            .collect::<Vec<_>>()
            .join(" ")
    }

    #[test]
    fn finds_edits_and_leaves_different_texts_alone() {
        let mut texts: Vec<String> = (0..200).map(|i| sentence(i, 80)).collect();
        // One changed word touches 3 of 78 trigrams on each side: J = 75 / 81.
        texts.push(texts[7].replacen(' ', " changed ", 1).to_uppercase());
        texts.push(format!("{} {}", sentence(9, 40), sentence(999, 40)));
        let pairs = near_duplicates(texts.iter().map(String::as_str).enumerate(), 0.9);
        assert_eq!(pairs, [(7, 200)]);
    }

    #[test]
    fn a_thousand_copies_are_one_cluster_and_stay_linear() {
        let text = sentence(1, 60);
        let pairs = near_duplicates((0..1_000).map(|i| (i, text.as_str())), 0.9);
        assert_eq!(pairs.len(), 999);
        assert!(near_duplicates([(0, "too short"), (1, "too short")].into_iter(), 0.9).is_empty());
    }
}
