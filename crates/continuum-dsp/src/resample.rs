//! Linear-interpolation resampling for impulse responses at load time (not
//! real-time audio). A user's roomtone recording can be captured at any
//! sample rate; the host session runs at another, and the IR needs
//! resampling to match or its character (and the generated roomtone's
//! pitch) would be wrong. Linear interpolation is a deliberate
//! simplification for a one-time, offline IR resample -- not
//! real-time-audio-quality, but sufficient for this content and upgradable
//! later without an architecture change.

pub fn linear_resample(input: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if from_rate == to_rate || input.is_empty() {
        return input.to_vec();
    }
    let ratio = to_rate as f64 / from_rate as f64;
    let out_len = ((input.len() as f64) * ratio).round() as usize;
    (0..out_len)
        .map(|i| {
            let src_pos = i as f64 / ratio;
            let idx0 = src_pos.floor() as usize;
            let frac = (src_pos - idx0 as f64) as f32;
            let s0 = input[idx0.min(input.len() - 1)];
            let s1 = input[(idx0 + 1).min(input.len() - 1)];
            s0 + (s1 - s0) * frac
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_rate_is_unchanged() {
        let input = vec![1.0, 2.0, 3.0];
        assert_eq!(linear_resample(&input, 48_000, 48_000), input);
    }

    #[test]
    fn upsampling_doubles_length() {
        let input: Vec<f32> = (0..100).map(|i| i as f32).collect();
        let out = linear_resample(&input, 48_000, 96_000);
        assert_eq!(out.len(), 200);
    }

    #[test]
    fn downsampling_halves_length() {
        let input: Vec<f32> = (0..200).map(|i| i as f32).collect();
        let out = linear_resample(&input, 96_000, 48_000);
        assert_eq!(out.len(), 100);
    }

    #[test]
    fn linear_ramp_resamples_to_consistent_ramp() {
        // A perfect linear ramp should resample to another perfect
        // linear ramp (the one signal shape linear interpolation
        // reproduces exactly, aside from rounding at the very end).
        let input: Vec<f32> = (0..1000).map(|i| i as f32 * 0.1).collect();
        let out = linear_resample(&input, 96_000, 44_100);
        for i in 1..out.len() - 1 {
            let expected = i as f32 * 0.1 * (96_000.0 / 44_100.0);
            assert!((out[i] - expected).abs() < 0.05, "sample {i}: got {} expected {expected}", out[i]);
        }
    }

    #[test]
    fn empty_input_stays_empty() {
        assert!(linear_resample(&[], 96_000, 48_000).is_empty());
    }
}
