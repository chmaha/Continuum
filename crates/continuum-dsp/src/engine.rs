//! Ties `noise::NoiseGenerator` and `two_stage::TwoStageConvolver` together:
//! two independent (decorrelated) white noise sources, each continuously
//! convolved against the loaded roomtone impulse response, producing
//! endless generated roomtone. Purely generative -- there is no dry input
//! to mix against (see `ContinuumEngine::process`'s doc comment), so this
//! is the plugin's entire audio path, always 100% wet by construction.

use std::collections::VecDeque;

use crate::noise::{fill_white_noise, NoiseGenerator};
use crate::two_stage::TwoStageConvolver;

/// Different fixed seeds for L/R so a mono IR still produces a decorrelated
/// (audibly wide) stereo result, not the same signal panned to both sides.
const SEED_L: u32 = 0x2545_F491;
const SEED_R: u32 = 0x9E37_79B9;

pub struct ContinuumEngine {
    left: TwoStageConvolver,
    right: TwoStageConvolver,
    noise_l: NoiseGenerator,
    noise_r: NoiseGenerator,
    noise_scratch_l: Vec<f32>,
    noise_scratch_r: Vec<f32>,
    conv_scratch_l: Vec<f32>,
    conv_scratch_r: Vec<f32>,
    out_fifo_l: VecDeque<f32>,
    out_fifo_r: VecDeque<f32>,
}

impl ContinuumEngine {
    /// `channels` is the normalized IR (`ir::load_ir_normalized`): 1
    /// channel (mono, used for both L and R, each fed its own decorrelated
    /// noise source) or 2 (stereo, channel 0 -> L, channel 1 -> R).
    pub fn new(channels: &[Vec<f32>], small_block: usize, large_block: usize) -> Self {
        assert!(!channels.is_empty(), "IR must have at least one channel");
        let ir_l = channels[0].as_slice();
        let ir_r = channels.get(1).map(|c| c.as_slice()).unwrap_or(ir_l);

        let fifo_cap = small_block * 4;
        Self {
            left: TwoStageConvolver::new(ir_l, small_block, large_block),
            right: TwoStageConvolver::new(ir_r, small_block, large_block),
            noise_l: NoiseGenerator::new(SEED_L),
            noise_r: NoiseGenerator::new(SEED_R),
            noise_scratch_l: vec![0.0; small_block],
            noise_scratch_r: vec![0.0; small_block],
            conv_scratch_l: vec![0.0; small_block],
            conv_scratch_r: vec![0.0; small_block],
            out_fifo_l: VecDeque::with_capacity(fifo_cap),
            out_fifo_r: VecDeque::with_capacity(fifo_cap),
        }
    }

    pub fn latency_samples(&self) -> usize {
        self.left.latency_samples()
    }

    /// Fills `out_l`/`out_r` (arbitrary, equal length -- doesn't need to be
    /// a multiple of `small_block`) with freshly generated roomtone at
    /// `noise_rms_linear`. There is no input signal to process here: this
    /// plugin has no audio input port at all (see the plugin crate's
    /// `AUDIO_IO_LAYOUTS`), it's a self-contained generator, so "100% wet"
    /// isn't a mix setting -- it's the only thing this engine can produce.
    pub fn process(&mut self, out_l: &mut [f32], out_r: &mut [f32], noise_rms_linear: f32) {
        let n = out_l.len();
        assert_eq!(out_r.len(), n);
        for i in 0..n {
            if self.out_fifo_l.is_empty() {
                self.run_block(noise_rms_linear);
            }
            out_l[i] = self.out_fifo_l.pop_front().unwrap_or(0.0);
            out_r[i] = self.out_fifo_r.pop_front().unwrap_or(0.0);
        }
    }

    fn run_block(&mut self, noise_rms_linear: f32) {
        fill_white_noise(&mut self.noise_l, &mut self.noise_scratch_l, noise_rms_linear);
        fill_white_noise(&mut self.noise_r, &mut self.noise_scratch_r, noise_rms_linear);
        self.left.process_block(&self.noise_scratch_l, &mut self.conv_scratch_l);
        self.right.process_block(&self.noise_scratch_r, &mut self.conv_scratch_r);
        self.out_fifo_l.extend(self.conv_scratch_l.iter().copied());
        self.out_fifo_r.extend(self.conv_scratch_r.iter().copied());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn produces_continuous_nonzero_output_from_a_simple_ir() {
        let ir = vec![vec![1.0, 0.5, 0.25, 0.1]];
        let mut engine = ContinuumEngine::new(&ir, 16, 64);
        let mut out_l = vec![0.0f32; 4000];
        let mut out_r = vec![0.0f32; 4000];
        engine.process(&mut out_l, &mut out_r, 0.1);
        // Past the initial latency window, the output should be genuinely
        // nonzero (real convolved noise, not silence).
        let tail_rms: f32 = {
            let tail = &out_l[500..];
            (tail.iter().map(|&s| s * s).sum::<f32>() / tail.len() as f32).sqrt()
        };
        assert!(tail_rms > 0.0, "expected nonzero generated roomtone");
    }

    #[test]
    fn arbitrary_chunk_sizes_match_exact_small_block_calls() {
        let ir = vec![vec![0.8, 0.3, 0.1, 0.05, 0.02]];
        let small_block = 8;
        let large_block = 16;

        let mut exact = ContinuumEngine::new(&ir, small_block, large_block);
        let mut exact_l = vec![0.0f32; 400];
        let mut exact_r = vec![0.0f32; 400];
        for chunk in 0..(400 / small_block) {
            let start = chunk * small_block;
            let end = start + small_block;
            exact.process(&mut exact_l[start..end], &mut exact_r[start..end], 0.05);
        }

        let mut ragged = ContinuumEngine::new(&ir, small_block, large_block);
        let mut ragged_l = vec![0.0f32; 400];
        let mut ragged_r = vec![0.0f32; 400];
        let chunk_sizes = [3, 1, 50, 7, 20, 1, 2, 100];
        let mut pos = 0;
        for &size in chunk_sizes.iter().cycle() {
            if pos >= 400 {
                break;
            }
            let end = (pos + size).min(400);
            ragged.process(&mut ragged_l[pos..end], &mut ragged_r[pos..end], 0.05);
            pos = end;
        }

        // Both engines draw from the SAME deterministic noise generator
        // seeds, so with the same total sample count consumed in the same
        // order, block-boundary placement shouldn't change the result --
        // this is really testing the FIFO adapter's correctness (does it
        // ever skip/repeat/misalign samples across a run_block boundary),
        // mirroring the ragged-chunk test the two-stage/true-stereo
        // engines this was adapted from already use.
        assert_eq!(exact_l, ragged_l);
        assert_eq!(exact_r, ragged_r);
    }

    #[test]
    fn mono_ir_gives_decorrelated_not_identical_stereo() {
        let ir = vec![vec![1.0]]; // identity IR -- output is raw noise
        let mut engine = ContinuumEngine::new(&ir, 16, 64);
        let mut out_l = vec![0.0f32; 2000];
        let mut out_r = vec![0.0f32; 2000];
        engine.process(&mut out_l, &mut out_r, 0.1);
        assert_ne!(out_l, out_r, "L and R should be decorrelated, not identical");
    }

    #[test]
    fn latency_matches_stage1_partition_size() {
        let ir = vec![vec![1.0; 500]];
        let engine = ContinuumEngine::new(&ir, 64, 256);
        assert_eq!(engine.latency_samples(), 64);
    }
}
