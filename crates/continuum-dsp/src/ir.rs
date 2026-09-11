//! Loads a user-supplied roomtone recording (any format Symphonia can
//! decode -- WAV, AIFF, FLAC, MP3, OGG/Vorbis, M4A/AAC, ...) and turns it
//! into a normalized impulse response ready to hand to `engine::ContinuumEngine`.
//!
//! Unlike Bravo-7's `ir` module (which reads a fixed 4-channel true-stereo
//! FLAC pack), this has to cope with whatever a user actually drags in --
//! any sample format/rate, mono or stereo (or more channels, downmixed).

use std::fmt;
use std::io::Cursor;
use std::path::Path;

use symphonia::core::audio::{AudioBufferRef, SampleBuffer};
use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

/// Longest input recording Continuum will load. The loaded clip is used as
/// a convolution impulse response, not played back -- roomtone is
/// stationary noise by nature, so its whole spectral/decay character is
/// already captured in a couple of seconds, and every extra second is
/// pure added convolution cost (partitioned-convolution CPU scales with IR
/// length -- see `two_stage.rs`'s doc comment) for no audible benefit.
pub const MAX_INPUT_SECONDS: f32 = 10.0;

#[derive(Debug)]
pub enum IrError {
    Io(std::io::Error),
    Decode(SymphoniaError),
    NoAudioTrack,
    Empty,
    TooLong,
}

impl fmt::Display for IrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IrError::Io(e) => write!(f, "I/O error: {e}"),
            IrError::Decode(e) => write!(f, "decode error: {e}"),
            IrError::NoAudioTrack => write!(f, "no decodable audio track found"),
            IrError::Empty => write!(f, "file decoded to zero samples"),
            IrError::TooLong => write!(f, "recording is longer than {MAX_INPUT_SECONDS:.0}s -- Continuum only needs a short roomtone clip"),
        }
    }
}

impl std::error::Error for IrError {}

impl From<std::io::Error> for IrError {
    fn from(e: std::io::Error) -> Self {
        IrError::Io(e)
    }
}

/// A decoded recording, downmixed to at most 2 channels (mono stays mono;
/// anything with 2+ channels keeps just the first two -- a roomtone
/// capture is expected to be a simple mono or stereo mic recording, not a
/// surround source).
pub struct DecodedAudio {
    pub sample_rate: u32,
    pub channels: Vec<Vec<f32>>,
}

pub fn load_audio_file(path: &Path) -> Result<DecodedAudio, IrError> {
    let file = std::fs::File::open(path)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    decode_audio(mss, hint)
}

/// Same decode path as `load_audio_file`, but for audio baked into the
/// binary via `include_bytes!` (Continuum's built-in roomtone presets)
/// rather than a file on disk -- there's no path to read an extension
/// from, so the caller supplies one directly (e.g. `"flac"`) as a probe
/// hint.
pub fn load_audio_bytes(bytes: &'static [u8], ext_hint: &str) -> Result<DecodedAudio, IrError> {
    let mss = MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default());

    let mut hint = Hint::new();
    hint.with_extension(ext_hint);

    decode_audio(mss, hint)
}

fn decode_audio(mss: MediaSourceStream, hint: Hint) -> Result<DecodedAudio, IrError> {
    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())
        .map_err(IrError::Decode)?;
    let mut format = probed.format;

    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or(IrError::NoAudioTrack)?;
    let track_id = track.id;
    let sample_rate = track.codec_params.sample_rate.ok_or(IrError::NoAudioTrack)?;
    let source_channels = track
        .codec_params
        .channels
        .map(|c| c.count())
        .filter(|&n| n > 0)
        .unwrap_or(1);
    let out_channels = source_channels.min(2).max(1);

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(IrError::Decode)?;

    // Computed from the track's own rate, known up front, so an overlong
    // file can be rejected as soon as decoding crosses the limit instead
    // of always decoding the entire (possibly very long) file first.
    let max_samples = (sample_rate as f32 * MAX_INPUT_SECONDS) as usize;

    let mut channels: Vec<Vec<f32>> = vec![Vec::new(); out_channels];
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(SymphoniaError::ResetRequired) => break,
            Err(e) => return Err(IrError::Decode(e)),
        };
        if packet.track_id() != track_id {
            continue;
        }

        let decoded: AudioBufferRef = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(e) => return Err(IrError::Decode(e)),
        };

        let buf = sample_buf.get_or_insert_with(|| {
            let spec = *decoded.spec();
            let duration = decoded.capacity() as u64;
            SampleBuffer::<f32>::new(duration, spec)
        });
        buf.copy_interleaved_ref(decoded);
        append_downmixed(&mut channels, source_channels, buf.samples());

        if channels[0].len() > max_samples {
            return Err(IrError::TooLong);
        }
    }

    if channels.iter().all(|c| c.is_empty()) {
        return Err(IrError::Empty);
    }

    Ok(DecodedAudio { sample_rate, channels })
}

/// Appends one packet's interleaved samples to `channels`, downmixing
/// `source_channels` down to `channels.len()` (1 or 2): mono target
/// averages every source channel; stereo target keeps source channels 0
/// and 1 verbatim (ignoring any beyond that).
fn append_downmixed(channels: &mut [Vec<f32>], source_channels: usize, interleaved: &[f32]) {
    let out_channels = channels.len();
    for frame in interleaved.chunks(source_channels.max(1)) {
        if out_channels == 1 {
            let avg = frame.iter().copied().sum::<f32>() / frame.len().max(1) as f32;
            channels[0].push(avg);
        } else {
            channels[0].push(frame[0]);
            channels[1].push(*frame.get(1).unwrap_or(&frame[0]));
        }
    }
}

/// Reference level for `load_ir_normalized`: unit energy per channel
/// (`sum(h[n]^2) = 1`), the gain-neutral target derived in
/// `gain::normalize_energy_gain`'s doc comment.
pub const NORMALIZE_TARGET_DBFS: f32 = 0.0;

/// How much of the IR's start/end gets a raised-cosine fade -- a
/// user-recorded clip can start/end mid-waveform (no fade of its own),
/// which would otherwise convolve in as a broadband click at the head and
/// tail of every generated grain.
const EDGE_FADE_SECONDS: f32 = 0.005;

pub struct NormalizedIr {
    pub sample_rate: u32,
    pub channels: Vec<Vec<f32>>,
    /// RMS of the source recording (in dB), measured after DC removal and
    /// edge fades but *before* energy normalization -- i.e. before the
    /// clip-length-dependent gain that follows. This is what a caller
    /// wanting to recreate the original recording's own loudness should
    /// anchor to; the energy-normalization gain itself is not that value
    /// (it's `1/sqrt(sum(h[n]^2))`, which scales with `sqrt(clip length)`
    /// for a given RMS -- using it directly as a "restore original
    /// loudness" correction only happens to work out for one specific
    /// clip length, drifting off from the true RMS match for any other).
    pub source_rms_db: f32,
}

/// Loads `path` and prepares it as a ready-to-use impulse response: DC
/// removed, edges faded, and gain-normalized to unit energy so the
/// generated roomtone's loudness doesn't depend on how hot the original
/// recording happened to be.
pub fn load_ir_normalized(path: &Path) -> Result<NormalizedIr, IrError> {
    normalize_ir(load_audio_file(path)?)
}

/// Same normalization as `load_ir_normalized`, for one of Continuum's
/// built-in presets loaded via `load_audio_bytes`.
pub fn load_ir_normalized_bytes(bytes: &'static [u8], ext_hint: &str) -> Result<NormalizedIr, IrError> {
    normalize_ir(load_audio_bytes(bytes, ext_hint)?)
}

fn normalize_ir(mut audio: DecodedAudio) -> Result<NormalizedIr, IrError> {
    remove_dc(&mut audio.channels);
    apply_edge_fades(&mut audio.channels, audio.sample_rate, EDGE_FADE_SECONDS);

    let source_rms_db = crate::gain::linear_to_db(crate::gain::rms(&audio.channels));

    let gain = crate::gain::normalize_energy_gain(&audio.channels, NORMALIZE_TARGET_DBFS);
    for channel in audio.channels.iter_mut() {
        crate::gain::apply_gain(channel, gain);
    }

    Ok(NormalizedIr { sample_rate: audio.sample_rate, channels: audio.channels, source_rms_db })
}

fn remove_dc(channels: &mut [Vec<f32>]) {
    for channel in channels.iter_mut() {
        if channel.is_empty() {
            continue;
        }
        let mean = channel.iter().map(|&s| s as f64).sum::<f64>() / channel.len() as f64;
        let mean = mean as f32;
        for sample in channel.iter_mut() {
            *sample -= mean;
        }
    }
}

fn apply_edge_fades(channels: &mut [Vec<f32>], sample_rate: u32, fade_seconds: f32) {
    for channel in channels.iter_mut() {
        let n = channel.len();
        let fade_len = (((sample_rate as f32) * fade_seconds) as usize).min(n / 2);
        for i in 0..fade_len {
            let t = i as f32 / fade_len as f32;
            let g = 0.5 - 0.5 * (std::f32::consts::PI * t).cos();
            channel[i] *= g;
            let j = n - 1 - i;
            channel[j] *= g;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remove_dc_zeroes_the_mean() {
        let mut channels = vec![vec![1.0, 1.0, 1.0, 1.0]];
        remove_dc(&mut channels);
        for s in &channels[0] {
            assert!(s.abs() < 1e-6);
        }
    }

    #[test]
    fn edge_fades_zero_the_first_and_last_sample() {
        let mut channels = vec![vec![1.0; 2000]];
        apply_edge_fades(&mut channels, 48_000, 0.005);
        assert!(channels[0][0].abs() < 1e-6);
        assert!((channels[0][1999]).abs() < 1e-6);
        // Middle untouched.
        assert!((channels[0][1000] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn downmix_to_mono_averages_source_channels() {
        let mut channels = vec![Vec::new()];
        // Interleaved stereo: L=1.0, R=-1.0 -> averaged mono should be 0.
        append_downmixed(&mut channels, 2, &[1.0, -1.0, 0.5, 0.5]);
        assert!((channels[0][0]).abs() < 1e-6);
        assert!((channels[0][1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn downmix_to_stereo_keeps_first_two_channels() {
        let mut channels = vec![Vec::new(), Vec::new()];
        append_downmixed(&mut channels, 3, &[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]);
        assert_eq!(channels[0], vec![0.1, 0.4]);
        assert_eq!(channels[1], vec![0.2, 0.5]);
    }
}
