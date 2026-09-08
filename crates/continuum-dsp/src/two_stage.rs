//! Two-stage convolution: a small-block `UniformPartitionedConvolver` for
//! genuine low latency on the impulse's first `large_block` samples, and a
//! separate large-block convolver for everything after that -- much less
//! CPU than one uniform block size for the whole impulse, which matters
//! here since a roomtone recording can run several seconds long.
//!
//! The split point is deliberately `large_block`, not arbitrary: stage 2
//! processes `impulse[large_block..]` shifted down to start at index 0,
//! and a `large_block`-size overlap-save convolver has exactly
//! `large_block` samples of its own inherent processing latency -- which
//! exactly cancels the delay-compensation that shifting the impulse by
//! `large_block` would otherwise require. So stage 2's output block, once
//! ready, is already correctly time-aligned with no separate delay line
//! needed.
//!
//! This is the same two-tier idea KlangFalter's `TwoStageFFTConvolver`
//! uses (GPLv3, read for the concept only), minus its extra small-block
//! "bridge" tier: that tier exists to buffer against background-thread
//! scheduling slack once processing moves off the audio thread, which
//! isn't built here.

use crate::partitioned::UniformPartitionedConvolver;

pub struct TwoStageConvolver {
    small_block: usize,
    stage1: UniformPartitionedConvolver,
    stage2: Option<Stage2>,
}

struct Stage2 {
    convolver: UniformPartitionedConvolver,
    large_block: usize,
    fill: Vec<f32>,
    fill_pos: usize,
    drain: Vec<f32>,
    drain_pos: usize,
}

impl TwoStageConvolver {
    pub fn new(impulse: &[f32], small_block: usize, large_block: usize) -> Self {
        assert!(
            small_block > 0 && large_block >= small_block && large_block.is_multiple_of(small_block),
            "large_block must be a positive multiple of small_block"
        );

        let stage1_len = large_block.min(impulse.len());
        let stage1 = UniformPartitionedConvolver::new(&impulse[..stage1_len], small_block);

        let stage2 = if impulse.len() > large_block {
            Some(Stage2 {
                convolver: UniformPartitionedConvolver::new(&impulse[large_block..], large_block),
                large_block,
                fill: vec![0.0; large_block],
                fill_pos: 0,
                drain: vec![0.0; large_block],
                drain_pos: 0,
            })
        } else {
            None
        };

        Self {
            small_block,
            stage1,
            stage2,
        }
    }

    pub fn latency_samples(&self) -> usize {
        self.stage1.latency_samples()
    }

    /// Processes exactly one `small_block`-length block.
    pub fn process_block(&mut self, input: &[f32], output: &mut [f32]) {
        assert_eq!(input.len(), self.small_block);
        assert_eq!(output.len(), self.small_block);

        self.stage1.process_block(input, output);

        if let Some(stage2) = &mut self.stage2 {
            for (i, &drained) in stage2.drain[stage2.drain_pos..stage2.drain_pos + self.small_block]
                .iter()
                .enumerate()
            {
                output[i] += drained;
            }
            stage2.drain_pos += self.small_block;

            stage2.fill[stage2.fill_pos..stage2.fill_pos + self.small_block].copy_from_slice(input);
            stage2.fill_pos += self.small_block;

            if stage2.fill_pos == stage2.large_block {
                // Reuse `fill`/`drain` in place rather than allocating a
                // fresh Vec here -- this runs on the real-time audio
                // thread, where a heap allocation is a dropout risk. Safe
                // to alias-free: `fill` has just been fully written this
                // round (the input for this convolution), and `drain` has
                // just been fully read out by the loop above, so both are
                // free to be reused as the input/output pair below.
                stage2.convolver.process_block(&stage2.fill, &mut stage2.drain);
                stage2.fill_pos = 0;
                stage2.drain_pos = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convolve::convolve;

    fn run_blocked(convolver: &mut TwoStageConvolver, input: &[f32], block_size: usize) -> Vec<f32> {
        let mut output = Vec::with_capacity(input.len());
        for chunk in input.chunks(block_size) {
            let mut padded_in = vec![0.0f32; block_size];
            padded_in[..chunk.len()].copy_from_slice(chunk);
            let mut out = vec![0.0f32; block_size];
            convolver.process_block(&padded_in, &mut out);
            output.extend_from_slice(&out[..chunk.len()]);
        }
        output
    }

    #[test]
    #[should_panic(expected = "must be a positive multiple")]
    fn large_block_not_a_multiple_of_small_block_panics() {
        // process_block's stage-2 fill/drain slicing relies on large_block
        // being an exact multiple of small_block -- see the invariant
        // documented on `TwoStageConvolver::new`. This must be caught here
        // at construction, not left to panic later inside process_block.
        let impulse = vec![1.0f32; 50];
        let _ = TwoStageConvolver::new(&impulse, 3, 10);
    }

    #[test]
    fn impulse_entirely_within_stage1_matches_direct_convolution() {
        let impulse = vec![1.0, 0.5, -0.25, 0.1];
        let input = vec![1.0, 0.0, 0.5, 0.0, -0.3, 0.0, 0.0, 0.0];
        let small_block = 8;
        let large_block = 16; // impulse (len 4) fits entirely in stage1's range
        let mut convolver = TwoStageConvolver::new(&impulse, small_block, large_block);

        let blocked = run_blocked(&mut convolver, &input, small_block);
        let reference = convolve(&input, &impulse);
        for i in 0..reference.len().min(blocked.len()) {
            assert!((blocked[i] - reference[i]).abs() < 1e-4, "sample {i}");
        }
    }

    #[test]
    fn impulse_spanning_both_stages_matches_direct_convolution() {
        let small_block = 16;
        let large_block = 32;
        // Impulse spans well past large_block, exercising stage 2.
        let impulse: Vec<f32> = (0..96).map(|i| ((i as f32) * 0.29).sin() * 0.3).collect();
        let input: Vec<f32> = (0..320).map(|i| ((i as f32) * 0.07).cos() * 0.4).collect();

        let mut convolver = TwoStageConvolver::new(&impulse, small_block, large_block);
        let blocked = run_blocked(&mut convolver, &input, small_block);
        let reference = convolve(&input, &impulse);

        for i in 0..input.len() {
            assert!(
                (blocked[i] - reference[i]).abs() < 2e-3,
                "sample {i}: blocked={} reference={}",
                blocked[i],
                reference[i]
            );
        }
    }

    #[test]
    fn stage2_contributes_nothing_during_its_own_latency_window() {
        // A unit impulse placed right at the stage1/stage2 boundary: its
        // contribution must appear at exactly the right absolute sample,
        // not early and not more than one large_block late.
        let small_block = 8;
        let large_block = 16;
        let mut impulse = vec![0.0f32; 40];
        impulse[20] = 1.0; // inside stage2's range (offset >= large_block)
        let mut input = vec![0.0f32; 80];
        input[0] = 1.0;

        let mut convolver = TwoStageConvolver::new(&impulse, small_block, large_block);
        let blocked = run_blocked(&mut convolver, &input, small_block);
        let reference = convolve(&input, &impulse);

        for i in 0..input.len() {
            assert!(
                (blocked[i] - reference[i]).abs() < 1e-4,
                "sample {i}: blocked={} reference={}",
                blocked[i],
                reference[i]
            );
        }
    }
}
