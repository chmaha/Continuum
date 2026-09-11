//! "Deep-space drift" GUI: a drop zone (drag-and-drop or click-to-browse)
//! for the roomtone recording, and a single Output Gain knob -- the only
//! two controls this plugin has (see the crate root's module doc). See
//! `theme.rs` for the drawing primitives this is built from.

use crate::theme::{self, Knob};
use crate::{ContinuumParams, IrState};
use nih_plug::prelude::*;
use nih_plug_egui::egui::{self, Color32, RichText, Sense, Stroke, StrokeKind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub const CANVAS_W: f64 = 420.0;
// Grown from 480 to give the bigger, lower-positioned gain knob (and now
// the preset-slot row) room without cramming the drop zone or clipping
// the LCD readout. Doesn't need to be an exact fit -- `draw()` centers
// the whole column vertically at runtime, so any extra height here just
// becomes equal top/bottom breathing room, not asymmetric slack.
pub const CANVAS_H: f64 = 610.0;

// Named so `content_column_height` (used to keep the top/bottom margin
// symmetric) can stay in exact lockstep with what `draw()` actually lays
// out, instead of a second hand-copied set of numbers that could drift.
const GAP_WORDMARK_SUBTITLE: f32 = 3.0;
const GAP_SUBTITLE_DROPZONE: f32 = 20.0;
const DROP_ZONE_H: f32 = 160.0;
const GAP_DROPZONE_SLOTS: f32 = 8.0;
// Nudged up from 72 per direct request -- knob (+mute) sits a bit closer
// to the preset row now.
const GAP_SLOTS_KNOB: f32 = 50.0;
const GAP_GAIN_LABEL_KNOB: f32 = 8.0;
const KNOB_DIAMETER: f32 = 130.0;
const GAP_KNOB_LCD: f32 = 30.0;
// Bumped from 16 for a bit more presence in the knob block.
const LCD_DIGIT_H: f32 = 18.0;
// Resolution of the drop zone's waveform view.
const STATIC_WAVEFORM_COLUMNS: usize = 160;
const CLEAR_BTN_SIZE: f32 = 20.0;
const CLEAR_BTN_MARGIN: f32 = 8.0;
const ABOUT_BTN_SIZE: f32 = 22.0;
const ABOUT_BTN_MARGIN: f32 = 14.0;
const ABOUT_PANEL_SIZE: egui::Vec2 = egui::Vec2::new(280.0, 215.0);
const ABOUT_CLOSE_SIZE: f32 = 18.0;
const ABOUT_CLOSE_MARGIN: f32 = 10.0;
/// Matches the sibling Mainframe7 project's `credits::COPYRIGHT` text
/// verbatim (same vendor/brand across the product line).
const ABOUT_COPYRIGHT: &str = "\u{a9} 2026 Acoustic Alchemy. All rights reserved.";

#[derive(Clone)]
enum LoadStatus {
    Idle,
    Loading,
    Error(String),
}

pub struct EditorState {
    status: Arc<Mutex<LoadStatus>>,
    is_loading: Arc<AtomicBool>,
    /// Cached downsampled peaks for the waveform view, rebuilt only when
    /// `static_waveform_generation` falls behind `IrState::generation` --
    /// avoids re-scanning the full (potentially long) IR sample buffer
    /// every repaint frame just to redraw the same unchanged shape.
    static_waveform: Vec<f32>,
    static_waveform_generation: u64,
    /// Whether the About popup is currently open. Purely local UI state
    /// (not a param) -- like `LoadStatus`, there's no reason for a host or
    /// project file to remember this across sessions.
    show_about: bool,
}

impl EditorState {
    pub fn new() -> Self {
        Self {
            status: Arc::new(Mutex::new(LoadStatus::Idle)),
            is_loading: Arc::new(AtomicBool::new(false)),
            static_waveform: Vec::new(),
            static_waveform_generation: 0,
            show_about: false,
        }
    }
}

/// Built-in roomtone presets, baked directly into the binary rather than
/// read from disk at runtime -- like the fonts in `theme.rs`, this keeps
/// them available regardless of where the plugin is installed, and (per
/// `IrState`'s own doc comment) means a saved project recalls the exact
/// same roomtone without depending on the install surviving intact.
struct BuiltinPreset {
    name: &'static str,
    flac_bytes: &'static [u8],
    /// Manual nudge (in dB) on top of the usual RMS-match calibration --
    /// for a source recording that's technically fine but ends up
    /// noticeably quieter than the other built-in presets once loaded.
    extra_gain_db: f32,
}

static BUILTIN_PRESETS: [BuiltinPreset; 3] = [
    BuiltinPreset { name: "Rosemary Hall", flac_bytes: include_bytes!("../assets/roomtone/Hall.flac"), extra_gain_db: 0.0 },
    BuiltinPreset { name: "Ivory Chapel", flac_bytes: include_bytes!("../assets/roomtone/Chapel.flac"), extra_gain_db: 0.0 },
    BuiltinPreset { name: "Dutch Church", flac_bytes: include_bytes!("../assets/roomtone/Church.flac"), extra_gain_db: 10.0 },
];

/// Shared by `do_load` (user file) and `do_load_builtin` (embedded preset)
/// -- the only difference between the two is where the decoded+normalized
/// IR and its display name come from.
fn apply_loaded(
    name: String,
    extra_gain_db: f32,
    result: Result<continuum_dsp::ir::NormalizedIr, continuum_dsp::ir::IrError>,
    ir_state: &Arc<Mutex<IrState>>,
    status: &Arc<Mutex<LoadStatus>>,
) {
    match result {
        Ok(normalized) => {
            let mut state = ir_state.lock().expect("poisoned ir_state mutex");
            state.file_name = Some(name);
            state.sample_rate = normalized.sample_rate;
            state.channels = normalized.channels;
            // RMS-to-RMS match against the driving noise's fixed level --
            // see `IrState::calibration_gain_db`'s doc comment -- plus
            // whatever manual `extra_gain_db` nudge this source calls for
            // (always 0 for a user-dropped file, see `do_load`).
            state.calibration_gain_db = normalized.source_rms_db - crate::NOISE_RMS_DBFS + extra_gain_db;
            state.generation = state.generation.wrapping_add(1);
            drop(state);
            *status.lock().unwrap() = LoadStatus::Idle;
        }
        Err(e) => {
            *status.lock().unwrap() = LoadStatus::Error(e.to_string());
        }
    }
}

fn do_load(path: &Path, ir_state: &Arc<Mutex<IrState>>, status: &Arc<Mutex<LoadStatus>>) {
    *status.lock().unwrap() = LoadStatus::Loading;
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let result = continuum_dsp::ir::load_ir_normalized(path);
    apply_loaded(name, 0.0, result, ir_state, status);
}

fn do_load_builtin(preset: &'static BuiltinPreset, ir_state: &Arc<Mutex<IrState>>, status: &Arc<Mutex<LoadStatus>>) {
    *status.lock().unwrap() = LoadStatus::Loading;
    let result = continuum_dsp::ir::load_ir_normalized_bytes(preset.flac_bytes, "flac");
    apply_loaded(preset.name.to_owned(), preset.extra_gain_db, result, ir_state, status);
}

/// Removes the loaded roomtone, reverting to the empty/no-file state --
/// unlike `do_load`, this is cheap enough (no decode, no file I/O) to run
/// directly on the GUI thread rather than needing its own background
/// thread and `is_loading` guard.
fn clear_ir(ir_state: &Arc<Mutex<IrState>>, status: &Arc<Mutex<LoadStatus>>) {
    let mut state = ir_state.lock().expect("poisoned ir_state mutex");
    state.file_name = None;
    state.sample_rate = 0;
    state.channels = Vec::new();
    state.calibration_gain_db = 0.0;
    state.generation = state.generation.wrapping_add(1);
    drop(state);
    *status.lock().unwrap() = LoadStatus::Idle;
}

/// Loads `path` on a background thread -- decoding + normalizing a longer
/// recording is real work, and doing it on the GUI thread would freeze the
/// window's repaint while it runs. Guarded by `is_loading` so a drop or
/// click that lands mid-load is simply ignored rather than queued.
fn spawn_load(path: PathBuf, ir_state: Arc<Mutex<IrState>>, status: Arc<Mutex<LoadStatus>>, is_loading: Arc<AtomicBool>, ctx: egui::Context) {
    if is_loading.swap(true, Ordering::SeqCst) {
        return;
    }
    std::thread::spawn(move || {
        do_load(&path, &ir_state, &status);
        is_loading.store(false, Ordering::SeqCst);
        ctx.request_repaint();
    });
}

/// Loads a built-in preset on a background thread, same reasoning as
/// `spawn_load` -- decoding a FLAC clip is real work even though it's
/// already in memory rather than on disk.
fn spawn_load_builtin(preset: &'static BuiltinPreset, ir_state: Arc<Mutex<IrState>>, status: Arc<Mutex<LoadStatus>>, is_loading: Arc<AtomicBool>, ctx: egui::Context) {
    if is_loading.swap(true, Ordering::SeqCst) {
        return;
    }
    std::thread::spawn(move || {
        do_load_builtin(preset, &ir_state, &status);
        is_loading.store(false, Ordering::SeqCst);
        ctx.request_repaint();
    });
}

/// Opens a native file picker (on its own thread, same reasoning as
/// `spawn_load`) and loads whatever the user picks.
fn spawn_browse(ir_state: Arc<Mutex<IrState>>, status: Arc<Mutex<LoadStatus>>, is_loading: Arc<AtomicBool>, ctx: egui::Context) {
    if is_loading.swap(true, Ordering::SeqCst) {
        return;
    }
    std::thread::spawn(move || {
        let picked = rfd::FileDialog::new()
            .add_filter("Audio", &["wav", "wave", "aiff", "aif", "flac", "mp3", "ogg", "m4a", "aac"])
            .set_title("Load Roomtone Recording")
            .pick_file();
        if let Some(path) = picked {
            do_load(&path, &ir_state, &status);
        }
        is_loading.store(false, Ordering::SeqCst);
        ctx.request_repaint();
    });
}

pub fn draw(ui: &mut egui::Ui, setter: &ParamSetter, params: &ContinuumParams, state: &mut EditorState) {
    let canvas_rect = ui.max_rect();
    ui.painter().rect_filled(canvas_rect, 0.0, theme::VOID_950);

    egui::Frame::NONE
        .inner_margin(egui::Margin::symmetric(26, 24))
        .show(ui, |ui| {
            // Symmetric top/bottom whitespace: egui's stock layouts don't
            // vertically-center a stack of separately-added widgets on
            // their own (checked against egui 0.31's source -- `main_align`
            // is only honored by a couple of self-contained widgets like
            // Button, not by a generic container), so the column's total
            // height is computed up front from the exact same constants
            // and font metrics it's built from below, then split evenly as
            // a top pad -- whatever's left over at the bottom is, by
            // construction, the same amount.
            let available_h = ui.available_height();
            let content_h = content_column_height(ui);
            let top_pad = ((available_h - content_h) / 2.0).max(0.0);

            ui.vertical_centered(|ui| {
                ui.add_space(top_pad);
                wordmark(ui);
                ui.add_space(GAP_WORDMARK_SUBTITLE);
                ui.label(RichText::new("ENDLESS ROOMTONE").font(theme::label_font(12.0)).color(theme::DIM_ASH));
                ui.add_space(GAP_SUBTITLE_DROPZONE);

                drop_zone(ui, params, state);

                ui.add_space(GAP_DROPZONE_SLOTS);
                preset_slots(ui, params, state);

                ui.add_space(GAP_SLOTS_KNOB);
                gain_knob(ui, setter, params);
            });
        });

    // Drawn last, directly against `canvas_rect` rather than inside the
    // centered content frame above, so it sits in a fixed corner
    // regardless of the content column's own layout, and the popup (when
    // open) can dim/cover the *entire* canvas rather than just the
    // content frame's inner-margin area.
    if about_button(ui, canvas_rect).clicked() {
        state.show_about = !state.show_about;
    }
    if state.show_about {
        about_popup(ui, canvas_rect, &mut state.show_about);
    }
}

/// Small circular "i" button, top-right corner of the canvas -- opens
/// `about_popup`. Kept visually quiet (dim border/glyph, only brightening
/// on hover) so it reads as a secondary affordance, not competing with the
/// drop zone or gain knob for attention.
fn about_button(ui: &mut egui::Ui, canvas_rect: egui::Rect) -> egui::Response {
    let rect = egui::Rect::from_min_size(
        egui::pos2(canvas_rect.right() - ABOUT_BTN_MARGIN - ABOUT_BTN_SIZE, canvas_rect.top() + ABOUT_BTN_MARGIN),
        egui::vec2(ABOUT_BTN_SIZE, ABOUT_BTN_SIZE),
    );
    let id = ui.id().with("about-button");
    let response = ui.interact(rect, id, Sense::click());

    if ui.is_rect_visible(rect) {
        let hovered = response.hovered();
        let border = if hovered { theme::ACCENT } else { theme::ACCENT_DIM };
        let glyph_color = if hovered { theme::ACCENT_GLOW } else { theme::DIM_ASH };
        let painter = ui.painter();
        painter.circle_stroke(rect.center(), rect.width() / 2.0, Stroke::new(1.2_f32, border));
        let galley = painter.layout_no_wrap("i".to_owned(), theme::label_font(rect.height() * 0.62), glyph_color);
        let text_pos = rect.center() - galley.size() / 2.0 - egui::vec2(galley.size().x * 0.04, 1.0);
        painter.galley(text_pos, galley, Color32::WHITE);
    }

    response
}

/// Modal-ish About popup: dims the whole canvas, shows plugin name,
/// version, and credits in a centered panel. Clicking the backdrop or the
/// panel's own close button dismisses it; clicking inside the panel does
/// not (see the panel-catching `ui.interact` below, registered after the
/// backdrop's so it takes input priority over the same screen area).
fn about_popup(ui: &mut egui::Ui, canvas_rect: egui::Rect, show_about: &mut bool) {
    let backdrop_id = ui.id().with("about-backdrop");
    let backdrop_response = ui.interact(canvas_rect, backdrop_id, Sense::click());
    ui.painter().rect_filled(canvas_rect, 0.0, Color32::from_black_alpha(190));
    if backdrop_response.clicked() {
        *show_about = false;
    }

    let panel_rect = egui::Rect::from_center_size(canvas_rect.center(), ABOUT_PANEL_SIZE);
    let panel_id = ui.id().with("about-panel");
    ui.interact(panel_rect, panel_id, Sense::click()); // swallow clicks so they don't fall through to the backdrop

    ui.painter().rect_filled(panel_rect, 14.0, theme::VOID_900);
    ui.painter().rect_stroke(panel_rect, 14.0, Stroke::new(1.5_f32, theme::ACCENT_DIM), StrokeKind::Inside);

    let mut inner = ui.new_child(egui::UiBuilder::new().max_rect(panel_rect.shrink(22.0)));
    inner.vertical_centered(|ui| {
        ui.label(RichText::new("CONTINUUM").font(theme::label_font(20.0)).color(theme::WARM_ASH));
        ui.add_space(4.0);
        ui.label(RichText::new(format!("v{}", env!("CARGO_PKG_VERSION"))).font(theme::mono_font(12.0)).color(theme::DIM_ASH));
        ui.add_space(10.0);
        ui.label(RichText::new(ABOUT_COPYRIGHT).font(theme::label_font(12.5)).color(theme::WARM_ASH));
        ui.add_space(14.0);
        ui.label(RichText::new("DSP: Christopher Hampson").font(theme::label_font(13.0)).color(theme::WARM_ASH));
        ui.add_space(6.0);
        ui.label(RichText::new("GUI: Chloe Roux").font(theme::label_font(13.0)).color(theme::WARM_ASH));
    });

    let close_rect = egui::Rect::from_min_size(
        egui::pos2(panel_rect.right() - ABOUT_CLOSE_MARGIN - ABOUT_CLOSE_SIZE, panel_rect.top() + ABOUT_CLOSE_MARGIN),
        egui::vec2(ABOUT_CLOSE_SIZE, ABOUT_CLOSE_SIZE),
    );
    if theme::clear_button(ui, close_rect).clicked() {
        *show_about = false;
    }
}

/// Exact total height of the column `draw()` lays out -- see its own
/// comment for why this needs to exist at all. Every term here mirrors a
/// constant or call used below, so it stays true by construction rather
/// than needing to be kept in sync by hand.
fn content_column_height(ui: &egui::Ui) -> f32 {
    let wordmark_h = ui.fonts(|f| f.row_height(&theme::wordmark_font(28.0)));
    let subtitle_h = ui.fonts(|f| f.row_height(&theme::label_font(12.0)));
    let gain_label_h = ui.fonts(|f| f.row_height(&theme::label_font(11.0)));
    let lcd_h = theme::lcd_panel_height(LCD_DIGIT_H);

    wordmark_h
        + GAP_WORDMARK_SUBTITLE
        + subtitle_h
        + GAP_SUBTITLE_DROPZONE
        + DROP_ZONE_H
        + GAP_DROPZONE_SLOTS
        + slot_button_height(ui)
        + GAP_SLOTS_KNOB
        + gain_label_h
        + GAP_GAIN_LABEL_KNOB
        + KNOB_DIAMETER
        + GAP_KNOB_LCD
        + lcd_h
}

/// Just the slot label's own row height plus 5px of breathing room top
/// and bottom -- no extra padding beyond that, per direct request.
fn slot_button_height(ui: &egui::Ui) -> f32 {
    ui.fonts(|f| f.row_height(&theme::label_font(16.0))) + 10.0
}

/// The built-in roomtone preset slots -- one click loads that preset's
/// embedded FLAC clip the same way a dropped/browsed file would, via
/// `spawn_load_builtin`.
fn preset_slots(ui: &mut egui::Ui, params: &ContinuumParams, editor_state: &EditorState) {
    const GAP: f32 = 10.0;
    let btn_h = slot_button_height(ui);
    let btn_w = (ui.available_width() - GAP * 2.0) / 3.0;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = GAP;
        for preset in BUILTIN_PRESETS.iter() {
            let label = preset.name.to_uppercase();
            let clicked = theme::preset_slot_button(ui, egui::vec2(btn_w, btn_h), &label).clicked();
            if clicked {
                spawn_load_builtin(preset, params.ir_state.clone(), editor_state.status.clone(), editor_state.is_loading.clone(), ui.ctx().clone());
            }
        }
    });
}

fn wordmark(ui: &mut egui::Ui) {
    let text = "C O N T I N U U M";
    let font = theme::wordmark_font(28.0);
    let glow_galley = ui.painter().layout_no_wrap(text.to_owned(), font.clone(), theme::ACCENT.gamma_multiply(0.35));
    let crisp_galley = ui.painter().layout_no_wrap(text.to_owned(), font, theme::ACCENT_GLOW);
    let size = crisp_galley.size();
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    let painter = ui.painter();
    painter.galley(rect.min + egui::vec2(0.0, 1.5), glow_galley, Color32::WHITE);
    painter.galley(rect.min, crisp_galley, Color32::WHITE);
}

fn drop_zone(ui: &mut egui::Ui, params: &ContinuumParams, editor_state: &mut EditorState) {
    let size = egui::vec2(ui.available_width(), 160.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());

    let hovering_file = ui.ctx().input(|i| !i.raw.hovered_files.is_empty());
    let is_loading = editor_state.is_loading.load(Ordering::SeqCst);

    let border_color = if hovering_file {
        theme::ACCENT_GLOW
    } else if response.hovered() {
        theme::ACCENT
    } else {
        theme::ACCENT_DIM
    };

    ui.painter().rect_filled(rect, 12.0, theme::VOID_900);
    theme::drift_field(ui, rect, 36);

    let status = editor_state.status.lock().unwrap().clone();
    let (file_name, duration_s, generation) = {
        let ir = params.ir_state.lock().expect("poisoned ir_state mutex");
        let duration = if ir.sample_rate > 0 && !ir.channels.is_empty() && !ir.channels[0].is_empty() {
            Some(ir.channels[0].len() as f32 / ir.sample_rate as f32)
        } else {
            None
        };
        (ir.file_name.clone(), duration, ir.generation)
    };

    // A successfully loaded IR (not mid-replace, not a failed replace)
    // shows the waveform view instead of the click/drop copy -- the
    // filename from a still-good previous load stays around during a
    // failed replace attempt (see `do_load`, which only overwrites
    // `ir_state` on success), so it's not enough to just check
    // `file_name.is_some()`.
    let loaded = file_name.is_some() && !is_loading && !matches!(status, LoadStatus::Error(_));

    if loaded {
        if editor_state.static_waveform_generation != generation {
            let ir = params.ir_state.lock().expect("poisoned ir_state mutex");
            editor_state.static_waveform =
                if ir.channels.is_empty() || ir.channels[0].is_empty() { Vec::new() } else { theme::downsample_peaks(&ir.channels[0], STATIC_WAVEFORM_COLUMNS) };
            editor_state.static_waveform_generation = generation;
        }

        // Leaves room at the top for the filename/duration caption, and at
        // the bottom-right for the clear button, so neither overlaps the
        // waveform's own glow.
        let waveform_rect = egui::Rect::from_min_max(
            egui::pos2(rect.left() + 10.0, rect.top() + 26.0),
            egui::pos2(rect.right() - 10.0, rect.bottom() - 12.0 - CLEAR_BTN_SIZE),
        );
        theme::waveform(ui, waveform_rect, &editor_state.static_waveform);

        let name = file_name.as_deref().unwrap_or_default();
        let dur = duration_s.map(|d| format!("  ·  {d:.1}s")).unwrap_or_default();
        let galley = ui.painter().layout_no_wrap(format!("{name}{dur}"), theme::mono_font(11.0), theme::ACCENT_GLOW.gamma_multiply(0.85));
        let text_pos = egui::pos2(rect.center().x - galley.size().x / 2.0, rect.top() + 10.0);
        ui.painter().galley(text_pos, galley, Color32::WHITE);

        let clear_rect = egui::Rect::from_min_size(
            egui::pos2(rect.right() - CLEAR_BTN_MARGIN - CLEAR_BTN_SIZE, rect.bottom() - CLEAR_BTN_MARGIN - CLEAR_BTN_SIZE),
            egui::vec2(CLEAR_BTN_SIZE, CLEAR_BTN_SIZE),
        );
        if theme::clear_button(ui, clear_rect).clicked() {
            clear_ir(&params.ir_state, &editor_state.status);
        }
    } else {
        // egui's stock layouts don't actually vertically-center a stack of
        // separately-added widgets (`main_align` is only honored by a
        // couple of self-contained widgets like Button, not by a generic
        // container -- checked against egui 0.31's source). So the top
        // padding is computed by hand from the real, loaded-font row
        // heights of whatever's about to be drawn, rather than a fixed
        // guessed offset that only looked right for one particular
        // status/filename combination.
        const GAP_AFTER_HEADLINE: f32 = 10.0;
        let headline_font = theme::label_font(16.0);
        // No blanket "or drag & drop a file" line -- drag-and-drop is
        // confirmed non-functional on this platform (the windowing
        // backend never wires OS drop events into egui at all; see
        // conversation), so advertising it here would just be misleading.
        // This second line is reserved for an actual status: an error, or
        // (while replacing) the filename of what's about to be swapped
        // out.
        let second_line_font = match (&status, &file_name) {
            (LoadStatus::Error(_), _) => Some(theme::label_font(11.0)),
            (_, Some(_)) => Some(theme::mono_font(12.0)),
            _ => None,
        };
        let content_h = ui.fonts(|f| {
            let mut h = f.row_height(&headline_font);
            if let Some(font) = &second_line_font {
                h += GAP_AFTER_HEADLINE + f.row_height(font);
            }
            h
        });
        let top_pad = ((rect.height() - content_h) / 2.0).max(0.0);

        // A plain `ui.allocate_new_ui` here would advance the *outer*
        // cursor a second time, based on this overlay's own (much
        // shorter) text content rather than the full box already reserved
        // by `allocate_exact_size` above -- egui's
        // `Layout::advance_after_rects` unconditionally sets the cursor to
        // the new rect's bottom edge, it doesn't just extend it, so that
        // second advance would rewind the outer cursor back up into the
        // middle of this box. `new_child` builds the same fixed-rect child
        // Ui without that side effect, since the space is already
        // accounted for and nothing later should move because of what's
        // drawn in here.
        let mut overlay = ui.new_child(egui::UiBuilder::new().max_rect(rect));
        overlay.vertical_centered(|ui| {
            ui.add_space(top_pad);
            let headline = if is_loading { "LOADING..." } else { "CLICK HERE TO BROWSE" };
            ui.label(RichText::new(headline).font(headline_font).color(theme::WARM_ASH));

            if second_line_font.is_some() {
                ui.add_space(GAP_AFTER_HEADLINE);
                match (&status, &file_name) {
                    (LoadStatus::Error(e), _) => {
                        ui.label(
                            RichText::new(format!("Couldn't load file — {e}"))
                                .font(theme::label_font(11.0))
                                .color(Color32::from_rgb(0xe0, 0x6b, 0x6b)),
                        );
                    }
                    (_, Some(name)) => {
                        let dur = duration_s.map(|d| format!("  ·  {d:.1}s")).unwrap_or_default();
                        ui.label(RichText::new(format!("{name}{dur}")).font(theme::mono_font(12.0)).color(theme::ACCENT_GLOW));
                    }
                    _ => {}
                }
            }
        });
    }

    // Drawn last so it stays crisp on top of the waveform fill / particle
    // field rather than being drawn under content that could bleed to the
    // box edges.
    ui.painter().rect_stroke(rect, 12.0, Stroke::new(1.5_f32, border_color), StrokeKind::Inside);

    if response.clicked() {
        spawn_browse(params.ir_state.clone(), editor_state.status.clone(), editor_state.is_loading.clone(), ui.ctx().clone());
    }

    // Scoped to `rect`: `i.raw.dropped_files` reports every file dropped
    // anywhere on the host window this frame, not just ones dropped over
    // this box, so without checking the pointer position against `rect`
    // a drop anywhere in the plugin window would silently replace the
    // loaded roomtone -- contradicting the drop zone's own visual
    // affordance. `interact_pos` (not `hover_pos`) deliberately keeps the
    // last real pointer position even if this frame also carries a
    // `PointerGone` event, which a drop can coincide with.
    let dropped = ui.ctx().input(|i| {
        let over_drop_zone = i.pointer.interact_pos().is_some_and(|pos| rect.contains(pos));
        if over_drop_zone { i.raw.dropped_files.clone() } else { Vec::new() }
    });
    if let Some(path) = dropped.into_iter().find_map(|f| f.path) {
        spawn_load(path, params.ir_state.clone(), editor_state.status.clone(), editor_state.is_loading.clone(), ui.ctx().clone());
    }
}

fn gain_knob(ui: &mut egui::Ui, setter: &ParamSetter, params: &ContinuumParams) {
    ui.vertical_centered(|ui| {
        ui.label(RichText::new("OUTPUT GAIN").font(theme::label_font(11.0)).color(theme::DIM_ASH));
        ui.add_space(GAP_GAIN_LABEL_KNOB);
        // The knob alone in `vertical_centered` stays exactly centered
        // regardless of what else is on the row -- the mute button is
        // placed afterwards via `ui.put` at an absolute rect derived from
        // the knob's own response.rect, so it can sit beside the knob
        // without pulling the knob itself off-center.
        let knob_response = ui.add(Knob::new(&params.output_gain, setter, KNOB_DIAMETER));

        let mute_size = 42.0;
        let mute_rect = egui::Rect::from_min_size(
            egui::pos2(knob_response.rect.right() + 26.0, knob_response.rect.center().y - mute_size / 2.0),
            egui::vec2(mute_size, mute_size),
        );
        ui.put(mute_rect, theme::MuteButton::new(&params.mute, setter, mute_size));
        let label_rect = egui::Rect::from_min_size(
            egui::pos2(mute_rect.left() - 8.0, mute_rect.bottom() + 4.0),
            egui::vec2(mute_size + 16.0, 12.0),
        );
        ui.put(label_rect, egui::Label::new(RichText::new("MUTE").font(theme::label_font(9.0)).color(theme::DIM_ASH)));

        // `knob_response.rect` is an exact bound on the knob's paint (its
        // drop-shadow etc. never spill past the allocated rect -- see
        // `paint_knob`), so this space is a real, non-overlapping gap, not
        // just a hopeful guess. Mainframe7 gets away with an even smaller
        // gap (6px) at this same 130px knob size for the same reason.
        ui.add_space(GAP_KNOB_LCD);
        let (numeric, suffix) = theme::split_numeric_suffix(&params.output_gain.to_string());
        theme::lcd_panel(ui, &numeric, &suffix, LCD_DIGIT_H, theme::ACCENT_GLOW, 6);
    });
}
