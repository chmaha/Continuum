/// Direct time-domain convolution, O(n*m). This is a correctness reference
/// only -- for a several-second impulse response this is far too slow for
/// real-time use. The real engine is `two_stage::TwoStageConvolver`
/// (FFT-based partitioned convolution); this exists to have a
/// known-correct baseline to test that engine against.
pub fn convolve(input: &[f32], impulse: &[f32]) -> Vec<f32> {
    if input.is_empty() || impulse.is_empty() {
        return Vec::new();
    }
    let mut output = vec![0.0f32; input.len() + impulse.len() - 1];
    for (i, &x) in input.iter().enumerate() {
        if x == 0.0 {
            continue;
        }
        for (j, &h) in impulse.iter().enumerate() {
            output[i + j] += x * h;
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_impulse_is_identity() {
        let input = vec![0.5, -0.3, 0.8, 0.1];
        let output = convolve(&input, &[1.0]);
        assert_eq!(output, input);
    }

    #[test]
    fn delayed_impulse_shifts_signal() {
        let input = vec![0.5, -0.3, 0.8];
        let output = convolve(&input, &[0.0, 0.0, 1.0]);
        assert_eq!(output, vec![0.0, 0.0, 0.5, -0.3, 0.8]);
    }

    #[test]
    fn hand_computed_small_case() {
        // [1, 2, 3] * [1, 1] = [1, 3, 5, 3]
        let output = convolve(&[1.0, 2.0, 3.0], &[1.0, 1.0]);
        assert_eq!(output, vec![1.0, 3.0, 5.0, 3.0]);
    }

    #[test]
    fn output_length_is_n_plus_m_minus_1() {
        let output = convolve(&[0.0; 10], &[0.0; 5]);
        assert_eq!(output.len(), 14);
    }

    #[test]
    fn empty_input_or_impulse_yields_empty_output() {
        assert!(convolve(&[], &[1.0]).is_empty());
        assert!(convolve(&[1.0], &[]).is_empty());
    }
}
