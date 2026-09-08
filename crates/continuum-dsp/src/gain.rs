//! Plain multi-channel gain/level utilities -- the same math as Bravo-7's
//! `gain` module, generalized from its fixed 4-channel `QuadBuffer` to a
//! plain `&[Vec<f32>]` since a user-recorded roomtone clip can be mono or
//! stereo, not always 4-channel true-stereo.

pub fn db_to_linear(db: f32) -> f32 {
    10f32.powf(db / 20.0)
}

pub fn linear_to_db(linear: f32) -> f32 {
    20.0 * linear.max(1e-12).log10()
}

pub fn peak(channels: &[Vec<f32>]) -> f32 {
    channels
        .iter()
        .flat_map(|c| c.iter())
        .fold(0.0f32, |m, &s| m.max(s.abs()))
}

pub fn rms(channels: &[Vec<f32>]) -> f32 {
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;
    for channel in channels {
        for &s in channel {
            sum_sq += (s as f64) * (s as f64);
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum_sq / count as f64).sqrt() as f32
    }
}

/// Total energy (sum of squares, not averaged by length) per channel -- see
/// `normalize_energy_gain`'s doc comment for why this (not RMS/peak) is
/// what a convolution IR should be normalized against.
pub fn per_channel_energy(channels: &[Vec<f32>]) -> Vec<f64> {
    channels
        .iter()
        .map(|c| c.iter().map(|&s| (s as f64) * (s as f64)).sum())
        .collect()
}

pub fn apply_gain(channel: &mut [f32], gain: f32) {
    for sample in channel.iter_mut() {
        *sample *= gain;
    }
}

/// The gain that makes this impulse response "gain-neutral": for an LTI
/// system fed broadband continuous input with power `sigma_x^2`, output
/// power is `sigma_y^2 = sigma_x^2 * sum(h[n]^2)` (Parseval). Equal output
/// and input loudness for continuous material needs `sum(h[n]^2) = 1`
/// (unit energy) -- `gain = 1/sqrt(sum(h[n]^2))` follows directly. This is
/// exactly the derivation behind Bravo-7's `ir::DEFAULT_NORMALIZE_TARGET_DBFS`
/// (ported here since a fresh, arbitrary user recording has no known
/// capture-level convention to anchor to the way a purpose-built IR
/// library might -- unit energy is the self-contained, general-purpose
/// choice for *any* impulse response).
///
/// Takes the gain implied by the loudest channel (most conservative, same
/// as Bravo-7's `load_preset_normalized`) so a mono or stereo capture's own
/// channel balance survives normalization rather than each channel being
/// pulled independently to the same target.
pub fn normalize_energy_gain(channels: &[Vec<f32>], target_dbfs: f32) -> f32 {
    let target = db_to_linear(target_dbfs) as f64;
    let max_sqrt_energy = per_channel_energy(channels)
        .into_iter()
        .fold(0.0f64, f64::max)
        .sqrt();
    if max_sqrt_energy > 0.0 {
        (target / max_sqrt_energy) as f32
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn db_linear_roundtrip() {
        assert!((db_to_linear(0.0) - 1.0).abs() < 1e-6);
        assert!((db_to_linear(-6.0) - 0.5012).abs() < 1e-3);
        assert!((linear_to_db(db_to_linear(-12.3)) - (-12.3)).abs() < 1e-3);
    }

    #[test]
    fn peak_finds_max_abs_across_channels() {
        let channels = vec![vec![0.1, -0.8, 0.05], vec![0.2, 0.3, -0.4]];
        assert!((peak(&channels) - 0.8).abs() < 1e-6);
    }

    #[test]
    fn rms_of_dc_signal_equals_its_magnitude() {
        let channels = vec![vec![0.5, 0.5, 0.5]];
        assert!((rms(&channels) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn normalize_energy_gain_hits_unit_energy_on_loudest_channel() {
        let channels = vec![vec![1.0, 0.0, 0.0], vec![0.5, 0.0, 0.0]];
        let gain = normalize_energy_gain(&channels, 0.0);
        let mut scaled = channels.clone();
        for c in scaled.iter_mut() {
            apply_gain(c, gain);
        }
        let energies = per_channel_energy(&scaled);
        let max_sqrt_energy_db = energies.iter().cloned().fold(0.0f64, f64::max).sqrt().log10() as f32 * 20.0;
        assert!(max_sqrt_energy_db.abs() < 0.01);
    }

    #[test]
    fn normalize_energy_gain_of_silence_is_unity() {
        let channels = vec![vec![0.0; 10]];
        assert!((normalize_energy_gain(&channels, 0.0) - 1.0).abs() < 1e-6);
    }
}
