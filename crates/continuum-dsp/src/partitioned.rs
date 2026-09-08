//! Real-time-capable convolution via uniform-partitioned overlap-save.
//! `two_stage::TwoStageConvolver` builds on this as stage 1 (low latency
//! on the impulse's early samples), pairing it with a large-block instance
//! of this same convolver for the rest of a long impulse.
//!
//! Algorithm: the IR is split into `block_size`-length segments, each
//! FFT'd once at load time. Each new `block_size` samples of input is
//! combined with the previous block (2*block_size window, "overlap"),
//! FFT'd, and multiplied against every IR partition's spectrum, each
//! result accumulated into a running per-partition history so every
//! partition's contribution lands at the correct time offset. One
//! inverse FFT per input block recovers the (aliased) time-domain
//! result; discarding its first half is what "save" refers to -- only
//! the second half is free of circular-convolution wraparound.

use realfft::{num_complex::Complex32, ComplexToReal, RealFftPlanner, RealToComplex};
use std::sync::Arc;

pub struct UniformPartitionedConvolver {
    block_size: usize,
    fft_size: usize,
    num_partitions: usize,
    /// One spectrum per IR partition, precomputed at load time.
    ir_spectra: Vec<Vec<Complex32>>,
    /// Ring buffer of FFT'd input windows, most recent at `history_pos`.
    input_history: Vec<Vec<Complex32>>,
    history_pos: usize,
    /// Previous `block_size` raw input samples, for the overlap-save
    /// window.
    prev_block: Vec<f32>,
    r2c: Arc<dyn RealToComplex<f32>>,
    c2r: Arc<dyn ComplexToReal<f32>>,
    time_scratch: Vec<f32>,
    freq_scratch: Vec<Complex32>,
    accum: Vec<Complex32>,
}

impl UniformPartitionedConvolver {
    pub fn new(impulse: &[f32], block_size: usize) -> Self {
        assert!(block_size > 0);
        let fft_size = block_size * 2;
        let num_partitions = impulse.len().div_ceil(block_size).max(1);

        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(fft_size);
        let c2r = planner.plan_fft_inverse(fft_size);

        let ir_spectra = (0..num_partitions)
            .map(|p| {
                let start = p * block_size;
                let end = (start + block_size).min(impulse.len());
                let mut time_domain = vec![0.0f32; fft_size];
                time_domain[..end - start].copy_from_slice(&impulse[start..end]);
                let mut spectrum = r2c.make_output_vec();
                r2c.process(&mut time_domain, &mut spectrum).unwrap();
                spectrum
            })
            .collect();

        let input_history = (0..num_partitions)
            .map(|_| r2c.make_output_vec())
            .collect();

        Self {
            block_size,
            fft_size,
            num_partitions,
            ir_spectra,
            input_history,
            history_pos: 0,
            prev_block: vec![0.0; block_size],
            time_scratch: vec![0.0; fft_size],
            freq_scratch: r2c.make_output_vec(),
            accum: r2c.make_output_vec(),
            r2c,
            c2r,
        }
    }

    pub fn latency_samples(&self) -> usize {
        self.block_size
    }

    /// Processes exactly one `block_size`-length block. `input.len()`
    /// and `output.len()` must equal `block_size`.
    pub fn process_block(&mut self, input: &[f32], output: &mut [f32]) {
        assert_eq!(input.len(), self.block_size);
        assert_eq!(output.len(), self.block_size);

        self.time_scratch[..self.block_size].copy_from_slice(&self.prev_block);
        self.time_scratch[self.block_size..].copy_from_slice(input);
        self.r2c
            .process(&mut self.time_scratch, &mut self.freq_scratch)
            .unwrap();
        self.prev_block.copy_from_slice(input);

        self.input_history[self.history_pos].copy_from_slice(&self.freq_scratch);

        for value in self.accum.iter_mut() {
            *value = Complex32::new(0.0, 0.0);
        }
        for partition in 0..self.num_partitions {
            let history_idx = (self.history_pos + self.num_partitions - partition) % self.num_partitions;
            let input_spectrum = &self.input_history[history_idx];
            let ir_spectrum = &self.ir_spectra[partition];
            for i in 0..self.accum.len() {
                self.accum[i] += input_spectrum[i] * ir_spectrum[i];
            }
        }

        self.history_pos = (self.history_pos + 1) % self.num_partitions;

        self.c2r
            .process(&mut self.accum, &mut self.time_scratch)
            .unwrap();
        // realfft's inverse is unnormalized (scales by fft_size).
        let norm = 1.0 / self.fft_size as f32;
        for (o, t) in output
            .iter_mut()
            .zip(&self.time_scratch[self.block_size..])
        {
            *o = t * norm;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convolve::convolve;

    fn run_blocked(convolver: &mut UniformPartitionedConvolver, input: &[f32], block_size: usize) -> Vec<f32> {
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
    fn single_partition_matches_direct_convolution() {
        let impulse = vec![1.0, 0.5, -0.25, 0.1];
        let input = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let block_size = 8;
        let mut convolver = UniformPartitionedConvolver::new(&impulse, block_size);

        let blocked = run_blocked(&mut convolver, &input, block_size);
        let reference = convolve(&input, &impulse);

        for i in 0..reference.len().min(blocked.len()) {
            assert!(
                (blocked[i] - reference[i]).abs() < 1e-4,
                "sample {i}: blocked={} reference={}",
                blocked[i],
                reference[i]
            );
        }
    }

    #[test]
    fn multi_partition_matches_direct_convolution() {
        // Impulse spans 3 partitions at block_size=16 (len 40 > 32).
        let impulse: Vec<f32> = (0..40).map(|i| ((i as f32) * 0.37).sin() * 0.3).collect();
        let block_size = 16;
        let input: Vec<f32> = (0..96).map(|i| ((i as f32) * 0.11).cos() * 0.5).collect();

        let mut convolver = UniformPartitionedConvolver::new(&impulse, block_size);
        let blocked = run_blocked(&mut convolver, &input, block_size);
        let reference = convolve(&input, &impulse);

        for i in 0..input.len() {
            assert!(
                (blocked[i] - reference[i]).abs() < 1e-3,
                "sample {i}: blocked={} reference={}",
                blocked[i],
                reference[i]
            );
        }
    }

    #[test]
    fn unit_impulse_is_identity_through_blocks() {
        let impulse = vec![1.0];
        let input: Vec<f32> = (0..50).map(|i| (i as f32) * 0.01 - 0.25).collect();
        let mut convolver = UniformPartitionedConvolver::new(&impulse, 8);
        let blocked = run_blocked(&mut convolver, &input, 8);
        for i in 0..input.len() {
            assert!((blocked[i] - input[i]).abs() < 1e-4);
        }
    }

    #[test]
    fn latency_equals_block_size() {
        let convolver = UniformPartitionedConvolver::new(&[1.0, 0.5], 64);
        assert_eq!(convolver.latency_samples(), 64);
    }

}
