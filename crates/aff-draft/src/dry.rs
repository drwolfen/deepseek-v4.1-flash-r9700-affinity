//! SAM/SIMD-backed DRY repetition penalty scanner replacing the naive O(dry_window * ng) loop.

use crate::sam::{slice_ends_with_u32, slice_eq_u32, AffSam};

#[inline]
fn record_continuation(cont: &mut Vec<(u32, u32)>, nx: u32) {
    for c in cont.iter_mut() {
        if c.0 == nx {
            c.1 += 1;
            return;
        }
    }
    cont.push((nx, 1));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn dry_scan_matches_avx2(
    history: &[u32],
    lo: usize,
    end: usize,
    ng: usize,
    cont: &mut Vec<(u32, u32)>,
) -> usize {
    use std::arch::x86_64::*;

    let key = &history[end - ng..end];
    let k0 = key[0];
    let klast = key[ng - 1];
    let v_k0 = _mm256_set1_epi32(k0 as i32);
    let v_klast = _mm256_set1_epi32(klast as i32);
    let ptr = history.as_ptr();
    let limit = end - ng - lo;
    let mut occurrences = 0usize;
    let mut pos = 0usize;

    while pos + 8 <= limit {
        let a0 = _mm256_loadu_si256(ptr.add(lo + pos) as *const __m256i);
        let mut eq = _mm256_cmpeq_epi32(a0, v_k0);
        if ng >= 2 {
            let a1 = _mm256_loadu_si256(ptr.add(lo + pos + ng - 1) as *const __m256i);
            eq = _mm256_and_si256(eq, _mm256_cmpeq_epi32(a1, v_klast));
        }
        let mut mask = _mm256_movemask_epi8(eq) as u32;
        while mask != 0 {
            let lane = (mask.trailing_zeros() as usize) >> 2;
            mask &= !(0xFu32 << (lane * 4));
            let idx = lo + pos + lane;
            let matched = if ng <= 2 {
                true
            } else if ng >= 10 {
                crate::sam::slice_eq_u32_avx2(&history[idx + 1..idx + ng - 1], &key[1..ng - 1])
            } else {
                history[idx + 1..idx + ng - 1] == key[1..ng - 1]
            };
            if matched {
                occurrences += 1;
                record_continuation(cont, history[idx + ng]);
            }
        }
        pos += 8;
    }

    while pos < limit {
        let idx = lo + pos;
        if history[idx] == k0 && history[idx + ng - 1] == klast {
            if ng <= 2 || history[idx + 1..idx + ng - 1] == key[1..ng - 1] {
                occurrences += 1;
                record_continuation(cont, history[idx + ng]);
            }
        }
        pos += 1;
    }

    occurrences
}

/// Scans `history[lo..end]` (where `lo = end.saturating_sub(dry_window + dry_ngram)`) for
/// repeated occurrences of the trailing `dry_ngram`-gram, returning continuation tokens whose
/// count meets `dry_min_repeats.max(2)` in first-seen order.
///
/// When `sam` is provided and matches `history`, `sam.match_len() < dry_ngram` short-circuits in O(1).
pub fn dry_scan_window(
    sam: Option<&AffSam>,
    history: &[u32],
    dry_ngram: usize,
    dry_window: usize,
    dry_min_repeats: usize,
) -> Vec<u32> {
    if dry_ngram == 0 || history.len() <= dry_ngram + 1 {
        return Vec::new();
    }
    let end = history.len();
    let key = &history[end - dry_ngram..end];

    // O(1) fast-path via Suffix Automaton when SAM tracks this history.
    if let Some(s) = sam {
        if s.len() == end
            && s.match_len() < dry_ngram
            && slice_ends_with_u32(s.tokens(), key)
        {
            return Vec::new();
        }
    }

    let lo = end.saturating_sub(dry_window.saturating_add(dry_ngram));
    if end <= lo + dry_ngram {
        return Vec::new();
    }

    let need = dry_min_repeats.max(2) as u32;
    let mut cont: Vec<(u32, u32)> = Vec::new();
    let limit = end - dry_ngram - lo;

    let occurrences = {
        #[cfg(target_arch = "x86_64")]
        {
            if limit >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                unsafe { dry_scan_matches_avx2(history, lo, end, dry_ngram, &mut cont) }
            } else {
                dry_scan_matches_scalar(history, lo, end, dry_ngram, &mut cont)
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            dry_scan_matches_scalar(history, lo, end, dry_ngram, &mut cont)
        }
    };

    if (occurrences as u32) < need {
        return Vec::new();
    }
    cont.into_iter()
        .filter_map(|(tok, cnt)| (cnt >= need).then_some(tok))
        .collect()
}

fn dry_scan_matches_scalar(
    history: &[u32],
    lo: usize,
    end: usize,
    ng: usize,
    cont: &mut Vec<(u32, u32)>,
) -> usize {
    let key = &history[end - ng..end];
    let k0 = key[0];
    let klast = key[ng - 1];
    let mut occurrences = 0usize;
    for idx in lo..(end - ng) {
        if history[idx] == k0
            && history[idx + ng - 1] == klast
            && (ng <= 2 || slice_eq_u32(&history[idx + 1..idx + ng - 1], &key[1..ng - 1]))
        {
            occurrences += 1;
            record_continuation(cont, history[idx + ng]);
        }
    }
    occurrences
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_dry_scan(
        history: &[u32],
        dry_ngram: usize,
        dry_window: usize,
        dry_min_repeats: usize,
    ) -> Vec<u32> {
        if dry_ngram == 0 || history.len() <= dry_ngram + 1 {
            return Vec::new();
        }
        let end = history.len();
        let lo = end.saturating_sub(dry_window.saturating_add(dry_ngram));
        if end <= lo + dry_ngram {
            return Vec::new();
        }
        let need = dry_min_repeats.max(2) as u32;
        let mut cont: Vec<(u32, u32)> = Vec::new();
        let mut occurrences = 0u32;
        for i in lo..(end - dry_ngram) {
            let mut same = true;
            for k in 0..dry_ngram {
                if history[i + k] != history[end - dry_ngram + k] {
                    same = false;
                    break;
                }
            }
            if !same {
                continue;
            }
            occurrences += 1;
            let nx = history[i + dry_ngram];
            let mut found = false;
            for c in cont.iter_mut() {
                if c.0 == nx {
                    c.1 += 1;
                    found = true;
                    break;
                }
            }
            if !found {
                cont.push((nx, 1));
            }
        }
        if occurrences < need {
            return Vec::new();
        }
        cont.into_iter()
            .filter_map(|(tok, cnt)| (cnt >= need).then_some(tok))
            .collect()
    }

    #[test]
    fn test_dry_scan_parity_random_and_looping() {
        let mut rng: u64 = 0x1234_5678_9abc_def0;
        let mut next_u32 = || -> u32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 32) as u32
        };

        // 1. Random high-entropy stream across multiple ngram lengths and windows.
        let random_hist: Vec<u32> = (0..1024).map(|_| next_u32() % 64).collect();
        let mut sam_rand = AffSam::new();
        sam_rand.push_slice(&random_hist);

        for &ng in &[1usize, 2, 4, 8, 12] {
            for &win in &[0usize, 16, 128, 512, 2048] {
                for &min_rep in &[1usize, 2, 3] {
                    let expected = naive_dry_scan(&random_hist, ng, win, min_rep);
                    assert_eq!(dry_scan_window(None, &random_hist, ng, win, min_rep), expected);
                    assert_eq!(
                        dry_scan_window(Some(&sam_rand), &random_hist, ng, win, min_rep),
                        expected
                    );
                }
            }
        }

        // 2. Looping stream with multiple distinct continuations and O(1) SAM negative fast-path.
        let mut loop_hist = Vec::with_capacity(600);
        for rep in 0..30u32 {
            for k in 0..8u32 {
                loop_hist.push(500 + k);
            }
            loop_hist.push(if rep % 3 == 0 { 900 } else { 901 });
            for k in 0..6u32 {
                loop_hist.push(700 + (rep * 7 + k) % 200);
            }
        }
        // End with the 8-gram anchor.
        loop_hist.extend(500..508);

        let mut sam_loop = AffSam::new();
        sam_loop.push_slice(&loop_hist);

        for &ng in &[1usize, 2, 4, 8, 12, 16] {
            for &win in &[32usize, 128, 512, 1024] {
                for &min_rep in &[2usize, 3, 4] {
                    let expected = naive_dry_scan(&loop_hist, ng, win, min_rep);
                    let got_simd = dry_scan_window(None, &loop_hist, ng, win, min_rep);
                    let got_sam = dry_scan_window(Some(&sam_loop), &loop_hist, ng, win, min_rep);
                    assert_eq!(got_simd, expected);
                    assert_eq!(got_sam, expected);
                }
            }
        }

        // Confirm non-empty detection on the planted loop at ng=8, win=512, min_rep=2.
        let hits = dry_scan_window(Some(&sam_loop), &loop_hist, 8, 512, 2);
        assert_eq!(hits, vec![900, 901]);

        // Confirm O(1) fast-path when trailing ng-gram is unique.
        loop_hist.extend([999_001, 999_002, 999_003, 999_004, 999_005, 999_006, 999_007, 999_008]);
        sam_loop.push_slice(&loop_hist[sam_loop.len()..]);
        assert!(sam_loop.match_len() < 8);
        assert!(dry_scan_window(Some(&sam_loop), &loop_hist, 8, 512, 2).is_empty());
    }
}
