mod editor;
mod theme;

use continuum_dsp::engine::ContinuumEngine;
use nih_plug::prelude::*;
use nih_plug_egui::EguiState;
use serde::{Deserialize, Serialize};
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex};

/// Low-latency small-block size, and the head/tail split for
/// `TwoStageConvolver` -- same values Bravo-7 settled on after measuring
/// real IR CPU cost (SCOPE.md there): cheap enough for a low block size at
/// the start of the IR, without paying full uniform-partition cost for a
/// roomtone clip that runs many seconds long.
const SMALL_BLOCK: usize = 128;
const LARGE_BLOCK: usize = 4096;

/// The white noise fed into the convolution -- fixed, not a user control
/// (only Output Gain and the file loader are exposed, per spec). -50dBFS
/// keeps the driving noise well below full scale so a normalized IR (see
/// `continuum_dsp::ir::NORMALIZE_TARGET_DBFS`) convolved with it lands at a
/// sensible, headroom-safe level before Output Gain trims to taste.
pub(crate) const NOISE_RMS_DBFS: f32 = -50.0;

/// The loaded impulse response and its own audio data, persisted directly
/// in the plugin's state (project/preset) rather than just a file path --
/// a path can go stale (moved file, different machine); embedding the
/// actual (already-normalized) samples means a saved project always
/// recalls the exact same roomtone, portable across machines.
#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct IrState {
    pub(crate) file_name: Option<String>,
    pub(crate) sample_rate: u32,
    pub(crate) channels: Vec<Vec<f32>>,
    /// Bumped on every successful load; `process()` compares against its
    /// own last-seen value (see `ContinuumPlugin::last_seen_generation`)
    /// to know when to rebuild the engine, without ever needing to compare
    /// the (potentially large) `channels` data itself.
    pub(crate) generation: u64,
    /// Correction (in dB) applied on top of Output Gain so the generated
    /// roomtone's RMS matches the loaded recording's own original RMS
    /// (`NormalizedIr::source_rms_db`): since the engine's driving noise
    /// always sits at a fixed `NOISE_RMS_DBFS` and the loaded IR is always
    /// normalized to exactly unit energy (so it contributes no net
    /// gain/loss of its own -- see `continuum_dsp::gain::normalize_energy_gain`'s
    /// doc comment), the *only* thing standing between the driving noise's
    /// fixed level and the source recording's actual level is this
    /// difference: `source_rms_db - NOISE_RMS_DBFS`. (An earlier version
    /// of this used the energy-normalization gain directly as the
    /// correction, which is wrong: that gain is `1/sqrt(sum(h[n]^2))`,
    /// which for a given RMS scales with `sqrt(clip length)` -- it only
    /// happens to equal the right correction at one specific clip length.)
    /// Applied outside the `output_gain` param itself (not baked into its
    /// default) so Output Gain's own dB reading, and its double-click
    /// reset, stay exactly "relative to the matched level" for free.
    pub(crate) calibration_gain_db: f32,
}

impl Default for IrState {
    fn default() -> Self {
        Self { file_name: None, sample_rate: 0, channels: Vec::new(), generation: 0, calibration_gain_db: 0.0 }
    }
}

#[derive(Params)]
struct ContinuumParams {
    #[persist = "editor-state"]
    editor_state: Arc<EguiState>,

    // Stored as a linear gain multiplier, not raw dB -- SmoothingStyle::
    // Logarithmic needs a strictly positive value to interpolate in
    // log-space (matches the standard nih-plug gain-param pattern, see
    // e.g. the gain_gui_egui example and Bravo-7's own output_gain_db).
    #[id = "output_gain_db"]
    pub output_gain: FloatParam,

    #[id = "mute"]
    pub mute: BoolParam,

    #[persist = "ir"]
    ir_state: Arc<Mutex<IrState>>,
}

impl Default for ContinuumParams {
    fn default() -> Self {
        Self {
            editor_state: EguiState::from_size(editor::CANVAS_W as u32, editor::CANVAS_H as u32),
            output_gain: FloatParam::new(
                "Output Gain",
                1.0,
                FloatRange::Skewed {
                    min: util::db_to_gain(-12.0),
                    max: util::db_to_gain(12.0),
                    factor: FloatRange::gain_skew_factor(-12.0, 12.0),
                },
            )
            .with_smoother(SmoothingStyle::Logarithmic(50.0))
            .with_unit(" dB")
            .with_value_to_string(formatters::v2s_f32_gain_to_db(2))
            .with_string_to_value(formatters::s2v_f32_gain_to_db()),
            mute: BoolParam::new("Mute", false),
            ir_state: Arc::new(Mutex::new(IrState::default())),
        }
    }
}

/// A freshly built engine, handed from the background rebuild thread to
/// `process()` via `ContinuumPlugin::pending_engine`. Bundled with the
/// generation/calibration it was built for so `process()` can adopt all
/// three atomically when it picks the result up.
struct PendingEngine {
    generation: u64,
    engine: Option<ContinuumEngine>,
    calibration_gain_linear: f32,
}

pub struct ContinuumPlugin {
    params: Arc<ContinuumParams>,
    sample_rate: f32,
    engine: Option<ContinuumEngine>,
    /// The `IrState::generation` last actually adopted into `engine` --
    /// see that field's doc comment.
    last_seen_generation: u64,
    /// The `IrState::generation` a background rebuild has already been
    /// dispatched for -- only ever touched from `process()` on the audio
    /// thread, so plain (non-atomic) is fine. Prevents re-spawning a new
    /// background rebuild thread on every single block while the previous
    /// one for the same generation is still in flight.
    dispatched_generation: u64,
    /// Slot the background rebuild thread publishes its finished result
    /// into; `process()` does a non-blocking pickup each block.
    pending_engine: Arc<Mutex<Option<PendingEngine>>>,
    scratch_l: Vec<f32>,
    scratch_r: Vec<f32>,
    /// Linear form of `IrState::calibration_gain_db`, cached alongside
    /// `engine` (updated in lockstep whenever a rebuilt engine is adopted)
    /// so `process()` never needs to touch `ir_state`'s lock or redo the
    /// dB->linear conversion on the audio thread every block.
    calibration_gain_linear: f32,
}

impl Default for ContinuumPlugin {
    fn default() -> Self {
        Self {
            params: Arc::new(ContinuumParams::default()),
            sample_rate: 44_100.0,
            engine: None,
            last_seen_generation: 0,
            dispatched_generation: 0,
            pending_engine: Arc::new(Mutex::new(None)),
            scratch_l: Vec::new(),
            scratch_r: Vec::new(),
            calibration_gain_linear: 1.0,
        }
    }
}

impl ContinuumPlugin {
    /// Builds (or rebuilds) the convolution engine from whatever IR is
    /// currently in `ir_state`, synchronously on the calling thread.
    /// Called only from `initialize()`, where a one-off startup cost is
    /// normal and expected (unlike `process()`, which must never do this
    /// work inline -- see `spawn_rebuild`).
    fn rebuild_engine(&mut self, state: &IrState) {
        self.last_seen_generation = state.generation;
        self.dispatched_generation = state.generation;
        self.calibration_gain_linear = util::db_to_gain(state.calibration_gain_db);
        self.engine = build_engine(state, self.sample_rate);
    }

    /// Builds the convolution engine for `state` on a background thread
    /// and publishes it via `pending_engine`. Resampling the IR and
    /// FFT-planning every partition of it is real work -- proportional to
    /// IR length, see `two_stage.rs`'s doc comment -- so unlike the old
    /// synchronous `rebuild_engine` path, this must never block `process()`
    /// itself; `process()` only ever does a cheap non-blocking pickup of
    /// the finished result once it's ready (see its own doc comment).
    fn spawn_rebuild(&self, state: IrState) {
        let sample_rate = self.sample_rate;
        let pending = self.pending_engine.clone();
        std::thread::spawn(move || {
            let calibration_gain_linear = util::db_to_gain(state.calibration_gain_db);
            let engine = build_engine(&state, sample_rate);
            *pending.lock().expect("poisoned pending_engine mutex") = Some(PendingEngine {
                generation: state.generation,
                engine,
                calibration_gain_linear,
            });
        });
    }
}

/// Shared by both the synchronous startup path (`rebuild_engine`) and the
/// background rebuild path (`spawn_rebuild`).
fn build_engine(state: &IrState, sample_rate: f32) -> Option<ContinuumEngine> {
    if state.channels.is_empty() || state.channels.iter().all(|c| c.is_empty()) {
        return None;
    }
    let resampled: Vec<Vec<f32>> = state
        .channels
        .iter()
        .map(|c| continuum_dsp::resample::linear_resample(c, state.sample_rate, sample_rate as u32))
        .collect();
    Some(ContinuumEngine::new(&resampled, SMALL_BLOCK, LARGE_BLOCK))
}

impl Plugin for ContinuumPlugin {
    const NAME: &'static str = "Continuum";
    const VENDOR: &'static str = "chmaha";
    const URL: &'static str = "https://github.com/chmaha";
    const EMAIL: &'static str = "info@example.com";

    const VERSION: &'static str = env!("CARGO_PKG_VERSION");

    // No audio input port: Continuum is a self-contained generator (its
    // own internal white noise driven through the loaded roomtone IR),
    // not an effect processing incoming audio -- there is no dry signal to
    // ever mix in, which is what makes the output unconditionally 100% wet.
    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[AudioIOLayout {
        main_input_channels: None,
        main_output_channels: NonZeroU32::new(2),
        ..AudioIOLayout::const_default()
    }];

    type SysExMessage = ();
    type BackgroundTask = ();

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn editor(&mut self, _async_executor: AsyncExecutor<Self>) -> Option<Box<dyn Editor>> {
        let params = self.params.clone();
        nih_plug_egui::create_egui_editor(
            self.params.editor_state.clone(),
            editor::EditorState::new(),
            |ctx, _| theme::install_fonts(ctx),
            move |egui_ctx, setter, state| {
                nih_plug_egui::egui::CentralPanel::default().show(egui_ctx, |ui| {
                    editor::draw(ui, setter, &params, state);
                });
            },
        )
    }

    fn initialize(
        &mut self,
        _audio_io_layout: &AudioIOLayout,
        buffer_config: &BufferConfig,
        _context: &mut impl InitContext<Self>,
    ) -> bool {
        self.sample_rate = buffer_config.sample_rate;
        let state = self.params.ir_state.lock().expect("poisoned ir_state mutex").clone();
        self.rebuild_engine(&state);
        true
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
        _context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        let num_samples = buffer.samples();

        // Non-blocking: the audio thread must never wait on the GUI
        // thread's file-load lock. If contended (a load is actively
        // writing), just skip the check this block -- it'll be picked up
        // on a later one within a few milliseconds, imperceptible for a
        // one-off "load a new roomtone" action.
        let pending_reload = self.params.ir_state.try_lock().ok().and_then(|state| {
            (state.generation != self.dispatched_generation).then(|| state.clone())
        });
        if let Some(state) = pending_reload {
            // Dispatch, don't rebuild inline: rebuilding involves
            // resampling plus FFT-planning every IR partition, which does
            // not belong on the audio thread (see `spawn_rebuild`'s doc
            // comment). Tracking `dispatched_generation` here (rather than
            // only `last_seen_generation`, which only advances once the
            // background result is actually picked up below) keeps this
            // from spawning a new thread on every block while the
            // previous rebuild for the same generation is still running.
            self.dispatched_generation = state.generation;
            self.spawn_rebuild(state);
        }

        // Non-blocking pickup of whatever background rebuild has finished
        // since the last block, if any.
        if let Ok(mut pending) = self.pending_engine.try_lock() {
            if let Some(result) = pending.take() {
                self.engine = result.engine;
                self.calibration_gain_linear = result.calibration_gain_linear;
                self.last_seen_generation = result.generation;
            }
        }

        if self.scratch_l.len() < num_samples {
            self.scratch_l.resize(num_samples, 0.0);
            self.scratch_r.resize(num_samples, 0.0);
        }

        let noise_rms_linear = util::db_to_gain(NOISE_RMS_DBFS);
        if let Some(engine) = &mut self.engine {
            engine.process(&mut self.scratch_l[..num_samples], &mut self.scratch_r[..num_samples], noise_rms_linear);
        } else {
            self.scratch_l[..num_samples].fill(0.0);
            self.scratch_r[..num_samples].fill(0.0);
        }

        // Mute gates the final output rather than skipping engine.process()
        // above -- the convolution/FIFO state keeps advancing while muted,
        // so unmuting resumes mid-stream instead of restarting from a cold
        // (silent) engine state.
        let muted = self.params.mute.value();
        let output = buffer.as_slice();
        for i in 0..num_samples {
            // Always advance the smoother, even while muted, so the gain
            // doesn't jump when unmuting mid-ramp. Calibration is applied
            // outside the param itself -- see `IrState::calibration_gain_db`'s
            // doc comment -- so Output Gain's own dB reading (and its
            // double-click reset) stay relative to the matched level.
            let gain = self.params.output_gain.smoothed.next() * self.calibration_gain_linear;
            let gain = if muted { 0.0 } else { gain };
            output[0][i] = self.scratch_l[i] * gain;
            output[1][i] = self.scratch_r[i] * gain;
        }

        ProcessStatus::Normal
    }
}

impl ClapPlugin for ContinuumPlugin {
    const CLAP_ID: &'static str = "com.chmaha.continuum";
    const CLAP_DESCRIPTION: Option<&'static str> =
        Some("Endless generative roomtone from a short recorded sample, via convolution");
    const CLAP_MANUAL_URL: Option<&'static str> = Some(Self::URL);
    const CLAP_SUPPORT_URL: Option<&'static str> = None;
    const CLAP_FEATURES: &'static [ClapFeature] = &[
        ClapFeature::AudioEffect,
        ClapFeature::Reverb,
        ClapFeature::Stereo,
    ];
}

impl Vst3Plugin for ContinuumPlugin {
    const VST3_CLASS_ID: [u8; 16] = *b"ContinuumRoomtn1";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] =
        &[Vst3SubCategory::Fx, Vst3SubCategory::Generator];
}

nih_export_clap!(ContinuumPlugin);
nih_export_vst3!(ContinuumPlugin);
