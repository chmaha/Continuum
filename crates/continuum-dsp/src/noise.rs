//! White noise source for the convolution engine's input. Real-time-safe
//! by construction: no heap allocation, no syscalls, no crate-provided RNG
//! (which typically pulls OS entropy or thread-local state neither of
//! which belongs on the audio thread) -- just a small allocation-free
//! xorshift32 generator seeded once at construction.

/// Deterministic, allocation-free xorshift32 PRNG. Not cryptographically
/// random -- doesn't need to be, this only has to sound like noise, not
/// resist prediction.
pub struct NoiseGenerator {
    state: u32,
}

impl NoiseGenerator {
    /// `seed` of 0 would make xorshift32 degenerate (it maps 0 to 0
    /// forever), so it's substituted with a fixed nonzero value.
    pub fn new(seed: u32) -> Self {
        Self {
            state: if seed == 0 { 0xA53F_1D2C } else { seed },
        }
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.state = x;
        x
    }

    /// One uniform sample in `[-1.0, 1.0)`.
    #[inline]
    pub fn next_sample(&mut self) -> f32 {
        (self.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
}

/// Standard deviation (== RMS) of a continuous uniform distribution on
/// `[-1, 1]` -- `1/sqrt(3)`, used to calibrate `next_sample()`'s raw output
/// to a target RMS level.
pub const UNIFORM_RMS: f32 = 0.577_350_26;

/// Fills `buf` with white noise at `target_rms_linear` (a linear RMS
/// level, e.g. `gain::db_to_linear(-50.0)` for -50dBFS).
pub fn fill_white_noise(gen: &mut NoiseGenerator, buf: &mut [f32], target_rms_linear: f32) {
    let scale = target_rms_linear / UNIFORM_RMS;
    for sample in buf.iter_mut() {
        *sample = gen.next_sample() * scale;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_stay_within_unit_range_before_scaling() {
        let mut gen = NoiseGenerator::new(12345);
        for _ in 0..10_000 {
            let s = gen.next_sample();
            assert!((-1.0..1.0).contains(&s), "sample {s} out of range");
        }
    }

    #[test]
    fn fill_white_noise_hits_target_rms() {
        let mut gen = NoiseGenerator::new(999);
        let mut buf = vec![0.0f32; 200_000];
        let target = 0.1f32;
        fill_white_noise(&mut gen, &mut buf, target);
        let sum_sq: f64 = buf.iter().map(|&s| (s as f64) * (s as f64)).sum();
        let rms = (sum_sq / buf.len() as f64).sqrt() as f32;
        assert!((rms - target).abs() < target * 0.02, "rms {rms} vs target {target}");
    }

    #[test]
    fn different_seeds_are_decorrelated() {
        let mut gen_a = NoiseGenerator::new(1);
        let mut gen_b = NoiseGenerator::new(2);
        let n = 5000;
        let a: Vec<f32> = (0..n).map(|_| gen_a.next_sample()).collect();
        let b: Vec<f32> = (0..n).map(|_| gen_b.next_sample()).collect();
        let mean_a: f64 = a.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
        let mean_b: f64 = b.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
        let cov: f64 = a
            .iter()
            .zip(&b)
            .map(|(&x, &y)| (x as f64 - mean_a) * (y as f64 - mean_b))
            .sum::<f64>()
            / n as f64;
        let var_a: f64 = a.iter().map(|&x| (x as f64 - mean_a).powi(2)).sum::<f64>() / n as f64;
        let var_b: f64 = b.iter().map(|&x| (x as f64 - mean_b).powi(2)).sum::<f64>() / n as f64;
        let correlation = cov / (var_a.sqrt() * var_b.sqrt());
        assert!(correlation.abs() < 0.05, "correlation {correlation} too high for decorrelated sources");
    }
}
