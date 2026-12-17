use std::collections::HashSet;
use std::hash::BuildHasher;
use std::ops::Range;

use crate::domain::{BatchSize, CueIndex, DEFAULT_GAP_MS, DurationMs};
use crate::subtitle::TranslatableCue;

/// Configuration governing how untranslated cues are grouped into LLM request batches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkConfig {
    /// Maximum number of cues per batch (`>= 1`).
    pub batch_size: BatchSize,
    /// Minimum silence gap between adjacent cues that triggers a batch split (`0` disables gap splitting).
    pub gap_ms: DurationMs,
}

impl Default for ChunkConfig {
    fn default() -> Self {
        Self {
            batch_size: BatchSize::default(),
            gap_ms: DurationMs::new(DEFAULT_GAP_MS),
        }
    }
}

/// Plans contiguous index ranges into `cues` for all untranslated cues.
///
/// Rules:
/// - Cues whose [`CueIndex`] is present in `completed` are skipped.
/// - Batches never span across an already-completed cue.
/// - A new batch starts when the current batch reaches `config.batch_size.get()`.
/// - When `config.gap_ms.get() > 0`, a new batch starts if the saturating silence gap
///   between consecutive untranslated cues meets or exceeds `config.gap_ms`.
#[must_use]
pub fn plan_batches<S: BuildHasher>(
    cues: &[TranslatableCue],
    completed: &HashSet<CueIndex, S>,
    config: ChunkConfig,
) -> Vec<Range<usize>> {
    let mut batches = Vec::new();
    let mut current_start: Option<usize> = None;
    let max_batch = config.batch_size.get();
    let check_gap = config.gap_ms.get() > 0;

    for (idx, cue) in cues.iter().enumerate() {
        if completed.contains(&cue.cue_index) {
            if let Some(start) = current_start.take() {
                batches.push(start..idx);
            }
            continue;
        }

        match current_start {
            None => {
                current_start = Some(idx);
            }
            Some(start) => {
                let batch_full = idx - start >= max_batch;
                let silence_split =
                    check_gap && cue.start_ms.gap_after(cues[idx - 1].end_ms) >= config.gap_ms;

                if batch_full || silence_split {
                    batches.push(start..idx);
                    current_start = Some(idx);
                }
            }
        }
    }

    if let Some(start) = current_start {
        batches.push(start..cues.len());
    }

    batches
}

/// Splits any remaining untranslated ordinals inside `span` into ascending contiguous sub-spans.
///
/// Used after partial batch salvage so each retry receives exact adjacent `### PREVIOUS` and
/// `### UPCOMING` context windows without spanning over newly salvaged cues.
#[must_use]
pub fn contiguous_subspans<S: BuildHasher>(
    span: Range<usize>,
    completed: &HashSet<CueIndex, S>,
    cues: &[TranslatableCue],
) -> Vec<Range<usize>> {
    let end = span.end.min(cues.len());
    if span.start >= end {
        return Vec::new();
    }

    let mut subspans = Vec::new();
    let mut current_start: Option<usize> = None;

    for (idx, cue) in cues.iter().enumerate().take(end).skip(span.start) {
        if completed.contains(&cue.cue_index) {
            if let Some(start) = current_start.take() {
                subspans.push(start..idx);
            }
        } else if current_start.is_none() {
            current_start = Some(idx);
        }
    }

    if let Some(start) = current_start {
        subspans.push(start..end);
    }

    subspans
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{PromptId, Sha256Hex, SubtitleFormat, TimestampMs};
    use crate::subtitle::tags;

    fn make_cues(times: &[(u64, u64)]) -> Vec<TranslatableCue> {
        times
            .iter()
            .enumerate()
            .map(|(i, &(start, end))| {
                let raw = format!("Line {i}");
                TranslatableCue {
                    prompt_id: PromptId::from_one_based(i + 1).expect("valid prompt id"),
                    cue_index: CueIndex::new(i * 2),
                    start_ms: TimestampMs::new(start),
                    end_ms: TimestampMs::new(end),
                    speaker: None,
                    style: None,
                    raw_sha256: Sha256Hex::sha256_bytes(raw.as_bytes()),
                    masked: tags::mask_cue(&raw, SubtitleFormat::Srt),
                    raw_text: raw,
                }
            })
            .collect()
    }

    fn cfg(batch_size: usize, gap_ms: u64) -> ChunkConfig {
        ChunkConfig {
            batch_size: BatchSize::new(batch_size).expect("non-zero batch size"),
            gap_ms: DurationMs::new(gap_ms),
        }
    }

    #[test]
    fn empty_single_and_all_completed_cues() {
        let empty: Vec<TranslatableCue> = Vec::new();
        let completed = HashSet::new();
        assert_eq!(
            plan_batches(&empty, &completed, cfg(20, 2500)),
            Vec::<Range<usize>>::new()
        );

        let single = make_cues(&[(0, 1000)]);
        assert_eq!(plan_batches(&single, &completed, cfg(20, 2500)), vec![0..1]);

        let all_done: HashSet<CueIndex> = single.iter().map(|c| c.cue_index).collect();
        assert_eq!(
            plan_batches(&single, &all_done, cfg(20, 2500)),
            Vec::<Range<usize>>::new()
        );
    }

    #[test]
    fn exact_batch_size_boundaries() {
        let cues = make_cues(&[
            (0, 1000),
            (1100, 2000),
            (2100, 3000),
            (3100, 4000),
            (4100, 5000),
        ]);
        let completed = HashSet::new();

        // N = 4 -> cues.len() = N + 1 -> [0..4, 4..5]
        assert_eq!(
            plan_batches(&cues, &completed, cfg(4, 2500)),
            vec![0..4, 4..5]
        );
        // N = 5 -> cues.len() = N -> [0..5]
        assert_eq!(plan_batches(&cues, &completed, cfg(5, 2500)), vec![0..5]);
        // N = 6 -> cues.len() = N - 1 -> [0..5]
        assert_eq!(plan_batches(&cues, &completed, cfg(6, 2500)), vec![0..5]);
        // N = 1 -> singleton batches
        assert_eq!(
            plan_batches(&cues, &completed, cfg(1, 2500)),
            vec![0..1, 1..2, 2..3, 3..4, 4..5]
        );
    }

    #[test]
    fn silence_gap_threshold_and_disable_behavior() {
        // Gaps:
        // 0->1: 2499ms (< 2500, no split)
        // 1->2: 2500ms (== 2500, splits)
        // 2->3: 5000ms (> 2500, splits)
        let cues = make_cues(&[(0, 1000), (3499, 4000), (6500, 7000), (12000, 13000)]);
        let completed = HashSet::new();

        assert_eq!(
            plan_batches(&cues, &completed, cfg(20, 2500)),
            vec![0..2, 2..3, 3..4]
        );

        // gap_ms == 0 disables silence-gap splitting even for huge gaps.
        assert_eq!(plan_batches(&cues, &completed, cfg(20, 0)), vec![0..4]);
    }

    #[test]
    fn regressed_and_overlapping_timestamps_saturate_to_zero_gap() {
        // Overlapping (1500 < 2000) and regressed (500 < 3000) both saturate to 0ms gap
        // and must not trigger a silence-gap split, even when gap_ms == 1.
        let cues = make_cues(&[(1000, 2000), (1500, 3000), (500, 1200)]);
        let completed = HashSet::new();

        assert_eq!(plan_batches(&cues, &completed, cfg(20, 1)), vec![0..3]);
    }

    #[test]
    fn completed_cues_break_contiguous_runs_without_spanning() {
        // Tight timestamps (no silence gaps), but cues 1 and 4 are completed.
        let cues = make_cues(&[
            (0, 1000),
            (1000, 2000),
            (2000, 3000),
            (3000, 4000),
            (4000, 5000),
            (5000, 6000),
        ]);
        let mut completed = HashSet::new();
        completed.insert(cues[1].cue_index);
        completed.insert(cues[4].cue_index);

        assert_eq!(
            plan_batches(&cues, &completed, cfg(20, 2500)),
            vec![0..1, 2..4, 5..6]
        );
    }

    #[test]
    fn contiguous_subspans_splits_non_contiguous_missing_cues() {
        let cues = make_cues(
            &(0..10)
                .map(|i| (i * 1000, i * 1000 + 500))
                .collect::<Vec<_>>(),
        );
        // Missing cues: {0, 1, 5, 8, 9}; completed: {2, 3, 4, 6, 7}.
        let mut completed = HashSet::new();
        for idx in [2_usize, 3, 4, 6, 7] {
            completed.insert(cues[idx].cue_index);
        }

        assert_eq!(
            contiguous_subspans(0..10, &completed, &cues),
            vec![0..2, 5..6, 8..10]
        );

        // Sub-range within cues and empty/all-done ranges.
        assert_eq!(
            contiguous_subspans(1..9, &completed, &cues),
            vec![1..2, 5..6, 8..9]
        );
        assert_eq!(
            contiguous_subspans(2..5, &completed, &cues),
            Vec::<Range<usize>>::new()
        );
        assert_eq!(
            contiguous_subspans(5..5, &completed, &cues),
            Vec::<Range<usize>>::new()
        );
    }

    /// Deterministic xorshift64 PRNG for seeded differential tests.
    struct Rng(u64);

    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn gen_range(&mut self, upper: usize) -> usize {
            if upper == 0 {
                return 0;
            }
            usize::try_from(self.next_u64() % u64::try_from(upper).expect("fits u64"))
                .expect("bounded by upper")
        }
    }

    #[derive(Default)]
    struct TrialCoverage {
        saw_empty_result: bool,
        saw_silence_split: bool,
        saw_batch_limit_split: bool,
    }

    fn verify_trial_batches(
        trial: usize,
        cues: &[TranslatableCue],
        completed: &HashSet<CueIndex>,
        config: ChunkConfig,
        cov: &mut TrialCoverage,
    ) {
        let batches = plan_batches(cues, completed, config);
        let expected_indices: Vec<usize> = cues
            .iter()
            .enumerate()
            .filter(|(_, cue)| !completed.contains(&cue.cue_index))
            .map(|(idx, _)| idx)
            .collect();

        if expected_indices.is_empty() {
            assert_eq!(batches, Vec::<Range<usize>>::new());
            cov.saw_empty_result = true;
            return;
        }

        let mut flattened = Vec::new();
        let mut prev_end = 0_usize;

        for (batch_idx, span) in batches.iter().enumerate() {
            assert!(!span.is_empty(), "empty batch at trial {trial}");
            assert!(span.len() <= config.batch_size.get());
            assert!(span.end <= cues.len());
            if batch_idx > 0 {
                assert!(prev_end <= span.start, "overlapping or unsorted batches");
                if prev_end == span.start {
                    let hit_size = batches[batch_idx - 1].len() == config.batch_size.get();
                    let hit_gap = config.gap_ms.get() > 0
                        && cues[span.start]
                            .start_ms
                            .gap_after(cues[span.start - 1].end_ms)
                            >= config.gap_ms;
                    assert!(hit_size || hit_gap, "unjustified split at trial {trial}");
                    cov.saw_batch_limit_split |= hit_size;
                    cov.saw_silence_split |= hit_gap;
                }
            }
            prev_end = span.end;

            for idx in span.clone() {
                assert!(!completed.contains(&cues[idx].cue_index));
                if idx > span.start && config.gap_ms.get() > 0 {
                    let gap = cues[idx].start_ms.gap_after(cues[idx - 1].end_ms);
                    assert!(gap < config.gap_ms);
                }
                flattened.push(idx);
            }
        }

        assert_eq!(flattened, expected_indices);
    }

    #[test]
    fn seeded_differential_plan_batches_matches_reference_invariants() {
        let mut rng = Rng(0x5EED_C0DE_7777_0001);
        let batch_sizes = [1_usize, 2, 3, 5, 12];
        let gap_thresholds = [0_u64, 500, 2500];

        let mut cov = TrialCoverage::default();
        let mut saw_completed_skip = false;
        let mut saw_regressed_ts = false;

        for trial in 0..200 {
            let len = if trial == 0 { 0 } else { rng.gen_range(40) };
            let mut times = Vec::with_capacity(len);
            let mut cursor = 1_000_u64;

            for _ in 0..len {
                let start = match rng.gen_range(5) {
                    0 => {
                        saw_regressed_ts = true;
                        cursor.saturating_sub(300)
                    }
                    1 => cursor + u64::try_from(rng.gen_range(400)).unwrap_or(0),
                    2 => cursor + 500 + u64::try_from(rng.gen_range(1900)).unwrap_or(0),
                    _ => cursor + 2500 + u64::try_from(rng.gen_range(5000)).unwrap_or(0),
                };
                let duration = 200 + u64::try_from(rng.gen_range(1500)).unwrap_or(0);
                let end = start + duration;
                times.push((start, end));
                cursor = end;
            }

            let cues = make_cues(&times);
            let mut completed = HashSet::new();
            let fill_pct = [0, 100, 30, 65][trial % 4];
            for cue in &cues {
                if rng.gen_range(100) < fill_pct {
                    completed.insert(cue.cue_index);
                    saw_completed_skip = true;
                }
            }

            let config = cfg(
                batch_sizes[rng.gen_range(batch_sizes.len())],
                gap_thresholds[rng.gen_range(gap_thresholds.len())],
            );
            verify_trial_batches(trial, &cues, &completed, config, &mut cov);
        }

        assert!(cov.saw_empty_result);
        assert!(cov.saw_silence_split);
        assert!(cov.saw_batch_limit_split);
        assert!(saw_completed_skip);
        assert!(saw_regressed_ts);
    }
}
