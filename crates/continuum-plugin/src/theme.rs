//! "Deep-space drift" visual language for Continuum's GUI -- near-black
//! indigo chassis, a soft violet accent, seven-segment LCD digit readout
//! (same drawing technique as the sibling Bravo-7/Mainframe7 projects'
//! hardware-rack GUIs, retinted), a custom circular knob, and a slowly
//! drifting particle field behind the drop zone for that "endless,
//! atmospheric" feel. Built from scratch on egui's own painter (no
//! image/sprite assets), so it stays crisp at any window size.

use nih_plug::prelude::{BoolParam, Param, ParamSetter};
use nih_plug_egui::egui::{
    self, Color32, FontData, FontDefinitions, FontFamily, FontId, Pos2, Rect, Response, Sense,
    Shape, Stroke, StrokeKind, Ui, Vec2, Widget,
};
use std::sync::Arc;

// ---------------------------------------------------------------------
// Palette
// ---------------------------------------------------------------------
pub const VOID_950: Color32 = Color32::from_rgb(0x0d, 0x0e, 0x12);
pub const VOID_900: Color32 = Color32::from_rgb(0x14, 0x15, 0x1e);
pub const SEAM: Color32 = Color32::from_rgb(0x07, 0x07, 0x0c);
pub const LCD_BG: Color32 = Color32::from_rgb(0x0a, 0x0a, 0x14);
pub const ACCENT: Color32 = Color32::from_rgb(0x8b, 0x7f, 0xf0); // soft violet
pub const ACCENT_GLOW: Color32 = Color32::from_rgb(0xb3, 0xa8, 0xff);
pub const ACCENT_DIM: Color32 = Color32::from_rgb(0x3a, 0x35, 0x63);
pub const WARM_ASH: Color32 = Color32::from_rgb(0xc7, 0xc5, 0xd6);
pub const DIM_ASH: Color32 = Color32::from_rgb(0x6e, 0x6c, 0x82);
pub const FAINT_ASH: Color32 = Color32::from_rgb(0x2c, 0x2b, 0x3a);

pub const FONT_WORDMARK: &str = "wordmark"; // Audiowide
pub const FONT_LABEL: &str = "label"; // Barlow Condensed SemiBold
pub const FONT_MONO: &str = "lcd_mono"; // Share Tech Mono

/// Loads the three bundled OFL Google Fonts (see `assets/fonts/`) and makes
/// "label" the default Proportional family so ordinary widget text picks
/// it up without needing an explicit `FontId` everywhere.
pub fn install_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    fonts.font_data.insert(
        FONT_WORDMARK.to_owned(),
        Arc::new(FontData::from_owned(include_bytes!("../assets/fonts/Audiowide-Regular.ttf").to_vec())),
    );
    fonts.font_data.insert(
        FONT_LABEL.to_owned(),
        Arc::new(FontData::from_owned(include_bytes!("../assets/fonts/BarlowCondensed-SemiBold.ttf").to_vec())),
    );
    fonts.font_data.insert(
        FONT_MONO.to_owned(),
        Arc::new(FontData::from_owned(include_bytes!("../assets/fonts/ShareTechMono-Regular.ttf").to_vec())),
    );

    fonts.families.insert(FontFamily::Name(FONT_WORDMARK.into()), vec![FONT_WORDMARK.to_owned()]);
    fonts.families.insert(FontFamily::Name(FONT_LABEL.into()), vec![FONT_LABEL.to_owned()]);
    fonts.families.insert(FontFamily::Name(FONT_MONO.into()), vec![FONT_MONO.to_owned()]);
    fonts.families.insert(FontFamily::Proportional, vec![FONT_LABEL.to_owned()]);
    fonts.families.insert(FontFamily::Monospace, vec![FONT_MONO.to_owned()]);
    ctx.set_fonts(fonts);

    // egui's default `interaction.selectable_labels = true` makes every
    // plain `ui.label(...)` respond to hover/drag as selectable text (an
    // I-beam cursor, drag-to-select) -- fine for a document, wrong for a
    // GUI chassis where labels sit on top of larger clickable regions
    // (e.g. the drop zone's "CLICK HERE TO BROWSE" text): the label would
    // otherwise claim the pointer for text selection instead of letting
    // the click reach the region underneath. Set once, globally, here
    // rather than patching every individual label.
    ctx.style_mut(|style| style.interaction.selectable_labels = false);
}

pub fn wordmark_font(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(FONT_WORDMARK.into()))
}
pub fn label_font(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(FONT_LABEL.into()))
}
pub fn mono_font(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(FONT_MONO.into()))
}

// ---------------------------------------------------------------------
// Seven-segment LCD digit rendering (used for the Output Gain readout)
// ---------------------------------------------------------------------
fn segments_on(ch: char) -> &'static str {
    match ch {
        '0' => "abcdef",
        '1' => "bc",
        '2' => "abdeg",
        '3' => "abcdg",
        '4' => "bcfg",
        '5' => "acdfg",
        '6' => "acdefg",
        '7' => "abc",
        '8' => "abcdefg",
        '9' => "abcdfg",
        '-' => "g",
        _ => "",
    }
}

/// Splits a formatted param string (e.g. "-3.00 dB") into its leading
/// numeric run and trailing unit text.
pub fn split_numeric_suffix(s: &str) -> (String, String) {
    let s = s.trim();
    let split_at = s
        .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+'))
        .unwrap_or(s.len());
    let (num, suffix) = s.split_at(split_at);
    (num.trim_start_matches('+').to_owned(), suffix.trim().to_owned())
}

fn hex_segment_h(painter: &egui::Painter, x0: f32, w: f32, ymid: f32, t: f32, color: Color32) {
    let chamfer = (t * 0.55).min(w * 0.4);
    let points = vec![
        Pos2::new(x0, ymid),
        Pos2::new(x0 + chamfer, ymid - t / 2.0),
        Pos2::new(x0 + w - chamfer, ymid - t / 2.0),
        Pos2::new(x0 + w, ymid),
        Pos2::new(x0 + w - chamfer, ymid + t / 2.0),
        Pos2::new(x0 + chamfer, ymid + t / 2.0),
    ];
    painter.add(Shape::convex_polygon(points, color, Stroke::NONE));
}

fn hex_segment_v(painter: &egui::Painter, xmid: f32, y0: f32, h: f32, t: f32, color: Color32) {
    let chamfer = (t * 0.55).min(h * 0.4);
    let points = vec![
        Pos2::new(xmid, y0),
        Pos2::new(xmid + t / 2.0, y0 + chamfer),
        Pos2::new(xmid + t / 2.0, y0 + h - chamfer),
        Pos2::new(xmid, y0 + h),
        Pos2::new(xmid - t / 2.0, y0 + h - chamfer),
        Pos2::new(xmid - t / 2.0, y0 + chamfer),
    ];
    painter.add(Shape::convex_polygon(points, color, Stroke::NONE));
}

fn draw_seg_digit(painter: &egui::Painter, origin: Pos2, digit_h: f32, ch: char, on_color: Color32, off_color: Color32) {
    let digit_w = digit_h * 0.56;
    let t = digit_h * 0.16;
    let on = segments_on(ch);
    let has = |c: char| on.contains(c);

    let x0 = origin.x;
    let y0 = origin.y;
    let x1 = x0 + digit_w;
    let ymid = y0 + digit_h / 2.0;
    let ybot = y0 + digit_h;

    let seg_h = |on: bool, x0: f32, w: f32, ymid: f32| {
        let color = if on { on_color } else { off_color };
        if on {
            hex_segment_h(painter, x0, w, ymid, t * 1.7, color.gamma_multiply(0.30));
        }
        hex_segment_h(painter, x0, w, ymid, t, color);
    };
    let seg_v = |on: bool, xmid: f32, y0: f32, h: f32| {
        let color = if on { on_color } else { off_color };
        if on {
            hex_segment_v(painter, xmid, y0, h, t * 1.7, color.gamma_multiply(0.30));
        }
        hex_segment_v(painter, xmid, y0, h, t, color);
    };

    seg_h(has('a'), x0, digit_w, y0);
    seg_h(has('g'), x0, digit_w, ymid);
    seg_h(has('d'), x0, digit_w, ybot);
    seg_v(has('f'), x0, y0, digit_h / 2.0);
    seg_v(has('b'), x1, y0, digit_h / 2.0);
    seg_v(has('e'), x0, ymid, digit_h / 2.0);
    seg_v(has('c'), x1, ymid, digit_h / 2.0);
}

pub fn lcd_readout(ui: &mut Ui, numeric: &str, suffix: &str, digit_h: f32, color: Color32, min_digits: usize) -> Response {
    let digit_w = digit_h * 0.56;
    let gap = digit_h * 0.20;
    let dot_w = digit_h * 0.16;

    let char_count = numeric.chars().count();
    let pad = min_digits.saturating_sub(char_count);
    let padded: std::borrow::Cow<str> = if pad > 0 {
        std::borrow::Cow::Owned(format!("{}{}", " ".repeat(pad), numeric))
    } else {
        std::borrow::Cow::Borrowed(numeric)
    };
    let numeric = padded.as_ref();

    let mut total_w = 0.0f32;
    for ch in numeric.chars() {
        total_w += if ch == '.' { dot_w + gap * 0.5 } else { digit_w + gap };
    }
    let suffix_font = label_font((digit_h * 0.42).max(9.0));
    let suffix_galley = if !suffix.is_empty() {
        let job = egui::text::LayoutJob::simple_singleline(suffix.to_uppercase(), suffix_font, color.gamma_multiply(0.7));
        Some(ui.fonts(|f| f.layout_job(job)))
    } else {
        None
    };
    let suffix_w = suffix_galley.as_ref().map(|g| g.size().x + gap).unwrap_or(0.0);

    let (rect, response) = ui.allocate_exact_size(Vec2::new(total_w + suffix_w, digit_h), Sense::hover());
    if !ui.is_rect_visible(rect) {
        return response;
    }
    let painter = ui.painter();
    let off_color = color.gamma_multiply(0.09);
    let mut x = rect.left();
    for ch in numeric.chars() {
        if ch == '.' {
            let dot_rect = Rect::from_min_size(Pos2::new(x, rect.top() + digit_h - dot_w), Vec2::splat(dot_w));
            painter.rect_filled(dot_rect.expand(dot_w * 0.4), 2.0, color.gamma_multiply(0.35));
            painter.rect_filled(dot_rect, 2.0, color);
            x += dot_w + gap * 0.5;
        } else {
            draw_seg_digit(painter, Pos2::new(x, rect.top()), digit_h, ch, color, off_color);
            x += digit_w + gap;
        }
    }
    if let Some(galley) = suffix_galley {
        let baseline_y = rect.top() + digit_h - galley.size().y * 0.75;
        painter.galley(Pos2::new(x, baseline_y), galley, color);
    }
    response
}

/// [`lcd_readout`], backed by its own dark "LCD screen" panel.
pub fn lcd_panel(ui: &mut Ui, numeric: &str, suffix: &str, digit_h: f32, color: Color32, min_digits: usize) -> Response {
    let pad = Vec2::new(digit_h * 0.16, digit_h * 0.12);
    egui::Frame::NONE
        .fill(LCD_BG)
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(0x03, 0x03, 0x08)))
        .corner_radius(digit_h * 0.16)
        .inner_margin(egui::Margin::symmetric(pad.x as i8, pad.y as i8))
        .show(ui, |ui| lcd_readout(ui, numeric, suffix, digit_h, color, min_digits))
        .inner
}

/// The exact total height `lcd_panel` occupies for a given `digit_h` --
/// mirrors its `pad.y` truncation to `i8` (the `Margin` type's field type)
/// so a layout doing its own space bookkeeping around the panel (see
/// `editor::content_column_height`) matches what actually gets painted,
/// not just an approximation of it.
pub fn lcd_panel_height(digit_h: f32) -> f32 {
    let pad_y = (digit_h * 0.12) as i8 as f32;
    digit_h + 2.0 * pad_y
}

// ---------------------------------------------------------------------
// Knob -- circular vertical-drag control bound to a nih-plug Param.
// ---------------------------------------------------------------------
pub struct Knob<'a, P: Param> {
    param: &'a P,
    setter: &'a ParamSetter<'a>,
    diameter: f32,
}

impl<'a, P: Param> Knob<'a, P> {
    pub fn new(param: &'a P, setter: &'a ParamSetter<'a>, diameter: f32) -> Self {
        Self { param, setter, diameter }
    }

    fn normalized(&self) -> f32 {
        self.param.modulated_normalized_value()
    }
}

const KNOB_DRAG_SENSITIVITY: f32 = 0.006;
const KNOB_DRAG_SENSITIVITY_FINE: f32 = 0.0006;

impl<P: Param> Widget for Knob<'_, P> {
    fn ui(self, ui: &mut Ui) -> Response {
        let size = Vec2::splat(self.diameter);
        let (rect, mut response) = ui.allocate_exact_size(size, Sense::click_and_drag());

        if response.drag_started() {
            self.setter.begin_set_parameter(self.param);
        }
        if response.dragged() {
            let dy = response.drag_delta().y;
            let sensitivity = if ui.input(|i| i.modifiers.shift) { KNOB_DRAG_SENSITIVITY_FINE } else { KNOB_DRAG_SENSITIVITY };
            let new_normalized = (self.normalized() - dy * sensitivity).clamp(0.0, 1.0);
            let value = self.param.preview_plain(new_normalized);
            self.setter.set_parameter(self.param, value);
            response.mark_changed();
        }
        if response.drag_stopped() {
            self.setter.end_set_parameter(self.param);
        }
        let reset = response.double_clicked() || (response.clicked() && ui.input(|i| i.modifiers.command));
        if reset {
            self.setter.begin_set_parameter(self.param);
            self.setter.set_parameter(self.param, self.param.default_plain_value());
            self.setter.end_set_parameter(self.param);
            response.mark_changed();
        }

        if ui.is_rect_visible(rect) {
            paint_knob(ui, rect, self.normalized(), response.dragged());
        }

        response
    }
}

fn arc_points(center: Pos2, radius: f32, start_deg: f32, end_deg: f32) -> Vec<Pos2> {
    let start = start_deg.to_radians();
    let end = end_deg.to_radians();
    let n = ((end - start).abs().to_degrees() / 0.5).ceil().max(24.0) as usize;
    (0..=n)
        .map(|i| {
            let t = start + (end - start) * (i as f32 / n as f32);
            center + Vec2::new(t.sin(), -t.cos()) * radius
        })
        .collect()
}

fn paint_knob(ui: &Ui, rect: Rect, normalized: f32, active: bool) {
    let painter = ui.painter();
    let center = rect.center();
    let radius = rect.width() / 2.0;
    let ring_w = radius * 0.14;
    let face_r = radius - ring_w * 1.3;

    let ring_r = radius - ring_w / 2.0;
    painter.add(Shape::line(arc_points(center, ring_r, -135.0, 135.0), Stroke::new(ring_w, FAINT_ASH)));
    if normalized > 0.001 {
        let sweep_end = -135.0 + normalized * 270.0;
        painter.add(Shape::line(arc_points(center, ring_r, -135.0, sweep_end), Stroke::new(ring_w, ACCENT)));
    }

    painter.circle_filled(center + Vec2::new(0.0, face_r * 0.10), face_r * 1.02, Color32::from_black_alpha(140));
    let edge_color = Color32::from_rgb(0x18, 0x18, 0x24);
    let center_color = if active { Color32::from_rgb(0x2e, 0x2c, 0x40) } else { Color32::from_rgb(0x27, 0x26, 0x36) };
    const GRADIENT_STEPS: usize = 14;
    for i in 0..GRADIENT_STEPS {
        let t = i as f32 / (GRADIENT_STEPS - 1) as f32;
        let r = face_r * (1.0 - t * 0.94);
        let color = edge_color.lerp_to_gamma(center_color, t);
        painter.circle_filled(center, r, color);
    }
    let shadow = ACCENT.gamma_multiply(0.25);
    let edge_r = face_r - 1.0;
    if normalized > 0.001 {
        let sweep_end = -135.0 + normalized * 270.0;
        painter.add(Shape::line(arc_points(center, edge_r, -135.0, sweep_end), Stroke::new(1.5_f32, shadow)));
    }
    painter.circle_stroke(center, face_r, Stroke::new(1.0_f32, SEAM));

    let angle_deg = -135.0 + normalized * 270.0;
    let angle = angle_deg.to_radians();
    let dir = Vec2::new(angle.sin(), -angle.cos());
    let dot_pos = center + dir * (face_r * 0.72);
    painter.circle_filled(dot_pos, radius * 0.055, ACCENT.gamma_multiply(0.5));
    painter.circle_filled(dot_pos, radius * 0.038, ACCENT_GLOW);
}

// ---------------------------------------------------------------------
// Mute button -- a small square toggle built from the same bordered,
// gradient-filled-face technique as `Knob`'s ring and face, so it reads
// as a sibling control rather than a bolted-on stock checkbox. Lit red
// (same red the drop zone's error text uses) when muted, matching the
// existing "off/alert" color instead of introducing a new one.
// ---------------------------------------------------------------------
pub const MUTE_LIT: Color32 = Color32::from_rgb(0xe0, 0x6b, 0x6b);

pub struct MuteButton<'a> {
    param: &'a BoolParam,
    setter: &'a ParamSetter<'a>,
    diameter: f32,
}

impl<'a> MuteButton<'a> {
    pub fn new(param: &'a BoolParam, setter: &'a ParamSetter<'a>, diameter: f32) -> Self {
        Self { param, setter, diameter }
    }
}

impl Widget for MuteButton<'_> {
    fn ui(self, ui: &mut Ui) -> Response {
        let size = Vec2::splat(self.diameter);
        let (rect, mut response) = ui.allocate_exact_size(size, Sense::click());

        if response.clicked() {
            let muted = self.param.value();
            self.setter.begin_set_parameter(self.param);
            self.setter.set_parameter(self.param, !muted);
            self.setter.end_set_parameter(self.param);
            response.mark_changed();
        }

        if ui.is_rect_visible(rect) {
            paint_mute_button(ui, rect, self.param.value(), response.hovered());
        }

        response
    }
}

fn paint_mute_button(ui: &Ui, rect: Rect, muted: bool, hovered: bool) {
    let painter = ui.painter();
    let w = rect.width();
    let border_w = w * 0.12;
    let rounding = w * 0.18;

    // Slow (~3.5s period) breathing pulse, 0..1. Piggybacks on the drop
    // zone's own drift_field animation for its repaint cadence (that's
    // always drawn alongside this button, so a continuous repaint is
    // already guaranteed -- no separate request_repaint needed here).
    let pulse = if muted { 0.5 + 0.5 * (ui.input(|i| i.time) as f32 * 1.8).sin() } else { 0.0 };

    if muted {
        // Soft halo: a handful of expanding, increasingly transparent
        // rounded rects behind the button face, breathing with `pulse`.
        const GLOW_LAYERS: usize = 5;
        for i in 0..GLOW_LAYERS {
            let t = i as f32 / (GLOW_LAYERS as f32 - 1.0);
            let expand = w * (0.08 + 0.55 * t);
            let alpha = 0.16 * (1.0 - t) * (0.45 + 0.55 * pulse);
            painter.rect_filled(rect.expand(expand), rounding + expand * 0.5, MUTE_LIT.gamma_multiply(alpha));
        }
    }

    // Same drop-shadow + concentric-fill gradient trick `paint_knob` uses
    // for its face, just applied to shrinking rounded rects instead of
    // shrinking circles.
    let shadow_rect = rect.translate(Vec2::new(0.0, w * 0.09));
    painter.rect_filled(shadow_rect, rounding, Color32::from_black_alpha(140));

    let edge_color = Color32::from_rgb(0x18, 0x18, 0x24);
    let center_color = if muted {
        Color32::from_rgb(0x40, 0x28, 0x28).lerp_to_gamma(Color32::from_rgb(0x5c, 0x2f, 0x2f), pulse * 0.6)
    } else {
        Color32::from_rgb(0x27, 0x26, 0x36)
    };
    const GRADIENT_STEPS: usize = 10;
    for i in 0..GRADIENT_STEPS {
        let t = i as f32 / (GRADIENT_STEPS - 1) as f32;
        let inset = w * 0.47 * t;
        let color = edge_color.lerp_to_gamma(center_color, t);
        painter.rect_filled(rect.shrink(inset), (rounding - inset).max(0.0), color);
    }

    let border_color = if muted {
        MUTE_LIT.gamma_multiply(0.7 + 0.3 * pulse)
    } else if hovered {
        ACCENT_DIM.lerp_to_gamma(ACCENT, 0.4)
    } else {
        FAINT_ASH
    };
    painter.rect_stroke(rect, rounding, Stroke::new(border_w, border_color), StrokeKind::Inside);

    let dot_color = if muted { MUTE_LIT.gamma_multiply(0.7 + 0.3 * pulse) } else { ACCENT_DIM.gamma_multiply(0.6) };
    let dot_rect = Rect::from_center_size(rect.center(), Vec2::splat(w * 0.3));
    painter.rect_filled(dot_rect, rounding * 0.4, dot_color);
}

// ---------------------------------------------------------------------
// Drifting particle field -- purely decorative "endless" texture painted
// behind the drop zone. Deterministic per-particle motion (a handful of
// sine terms with index-derived phase offsets), no RNG/state needed
// beyond `ui.input(|i| i.time)`, so it costs nothing to keep alive.
// ---------------------------------------------------------------------
pub fn drift_field(ui: &mut Ui, rect: Rect, particle_count: usize) {
    let time = ui.input(|i| i.time) as f32;
    let painter = ui.painter();
    for i in 0..particle_count {
        let fi = i as f32;
        // Index-derived pseudo-random-looking but fully deterministic
        // per-particle parameters (irrational multipliers keep phases from
        // lining up into a visible repeating pattern).
        let speed = 0.02 + (fi * 0.618_034).fract() * 0.05;
        let phase = fi * 2.399_963;
        let x = (fi * 0.381_966 + time * speed).fract();
        let y = 0.5 + 0.42 * ((time * (0.15 + fi * 0.011) + phase).sin());
        let pos = Pos2::new(rect.left() + x * rect.width(), rect.top() + y * rect.height());
        let twinkle = 0.35 + 0.65 * (0.5 + 0.5 * (time * 0.6 + phase * 1.7).sin());
        let r = 0.6 + (fi * 0.161_803).fract() * 1.6;
        painter.circle_filled(pos, r, ACCENT.gamma_multiply(0.22 * twinkle));
    }
    // Capped to ~30fps -- an unconditional `request_repaint()` here would
    // ask for the next frame as soon as this one finishes, with nothing
    // throttling the loop. Since this runs from the very first frame the
    // editor opens (no user action needed), that busy-loops the redraw
    // thread at whatever rate the backend can sustain, hammering the
    // window server with draw calls nonstop.
    ui.ctx().request_repaint_after(std::time::Duration::from_millis(33));
}

// ---------------------------------------------------------------------
// Roomtone waveform -- the static, normalized shape of the loaded IR,
// always on regardless of transport state (an earlier live-scrolling
// output view was tried and removed as not worth the complexity).
// ---------------------------------------------------------------------

/// Peak-per-bucket downsampling with global normalization (the tallest
/// point in view always reaches full height), so the shape reads clearly
/// regardless of how hot the original recording was. Peaks come back as
/// raw (unnormalized) magnitudes -- `waveform` below is what actually
/// normalizes for display.
pub fn downsample_peaks(samples: &[f32], columns: usize) -> Vec<f32> {
    if samples.is_empty() || columns == 0 {
        return Vec::new();
    }
    let bucket = ((samples.len() as f32 / columns as f32).ceil() as usize).max(1);
    samples.chunks(bucket).map(|chunk| chunk.iter().fold(0.0f32, |m, &s| m.max(s.abs()))).collect()
}

/// Draws `peaks` (raw magnitudes, any scale) as a filled, mirrored
/// waveform centered in `rect`, normalized here so the tallest point
/// always reaches full height. Barely breathes (a slow, subtle pulse)
/// rather than sitting fully static, so it reads as calm/at-rest while
/// still fitting the GUI's ambient, "endless drift" language rather than
/// looking inert.
pub fn waveform(ui: &Ui, rect: Rect, peaks: &[f32]) {
    let n = peaks.len();
    if n == 0 || rect.width() <= 0.0 || rect.height() <= 0.0 {
        return;
    }
    // Floored rather than early-returning on silence: with the floor,
    // `p / peak_max` comes out ~0 for every column and `amp`'s own
    // `.max(1.0)` below draws a thin flat line -- a visible "yes, it's
    // working, it's just silent" state instead of a blank box that could
    // read as broken rendering.
    let peak_max = peaks.iter().copied().fold(0.0f32, f32::max).max(1e-9);

    let painter = ui.painter();
    let mid_y = rect.center().y;
    let half_h = rect.height() * 0.5;
    let step = rect.width() / n as f32;

    let time = ui.input(|i| i.time) as f32;
    let pulse = 0.85 + 0.15 * (time * 0.4).sin();

    let fill_color = ACCENT.gamma_multiply(0.20 * pulse);
    let line_color = ACCENT.gamma_multiply(0.75 * pulse);
    let glow_color = line_color.gamma_multiply(0.35);

    let mut upper = Vec::with_capacity(n);
    let mut lower = Vec::with_capacity(n);
    for (i, &p) in peaks.iter().enumerate() {
        let x = rect.left() + (i as f32 + 0.5) * step;
        let amp = ((p / peak_max).clamp(0.0, 1.0) * half_h).max(1.0);
        upper.push(Pos2::new(x, mid_y - amp));
        lower.push(Pos2::new(x, mid_y + amp));
    }

    // Per-column quads rather than one big polygon: the overall outline is
    // typically concave (it zigzags with the waveform), but `convex_polygon`
    // requires convexity -- each individual quad between two adjacent
    // columns is always a simple, convex trapezoid since `upper` stays
    // strictly above the corresponding `lower` point by construction.
    for i in 0..n - 1 {
        let quad = vec![upper[i], upper[i + 1], lower[i + 1], lower[i]];
        painter.add(Shape::convex_polygon(quad, fill_color, Stroke::NONE));
    }

    // Soft wide glow pass behind a crisp outline on top, same layering
    // trick used elsewhere in this theme (knob shadow, mute halo).
    painter.add(Shape::line(upper.clone(), Stroke::new(3.0_f32, glow_color)));
    painter.add(Shape::line(lower.clone(), Stroke::new(3.0_f32, glow_color)));
    painter.add(Shape::line(upper, Stroke::new(1.2_f32, line_color)));
    painter.add(Shape::line(lower, Stroke::new(1.2_f32, line_color)));
}

// ---------------------------------------------------------------------
// Clear button -- removes the loaded roomtone without having to browse
// for a replacement. A small rounded square with a hand-drawn X (not a
// font glyph -- avoids depending on any of the three bundled fonts
// happening to include a suitable "x"/"close" character), red-tinted on
// hover to read as the destructive action it is (same red language the
// mute button and error text already use).
// ---------------------------------------------------------------------
pub fn clear_button(ui: &mut Ui, rect: Rect) -> Response {
    let id = ui.id().with("clear-roomtone");
    let response = ui.interact(rect, id, Sense::click());

    if ui.is_rect_visible(rect) {
        let hovered = response.hovered();
        let painter = ui.painter();
        let rounding = rect.width() * 0.28;
        let bg = if hovered { Color32::from_rgb(0x3a, 0x1c, 0x1c) } else { VOID_900 };
        let border = if hovered { MUTE_LIT } else { ACCENT_DIM };
        painter.rect_filled(rect, rounding, bg);
        painter.rect_stroke(rect, rounding, Stroke::new(1.2_f32, border), StrokeKind::Inside);

        let mark = rect.shrink(rect.width() * 0.3);
        let mark_color = if hovered { MUTE_LIT } else { DIM_ASH };
        painter.line_segment([mark.left_top(), mark.right_bottom()], Stroke::new(1.6_f32, mark_color));
        painter.line_segment([mark.right_top(), mark.left_bottom()], Stroke::new(1.6_f32, mark_color));
    }

    response
}

// Horizontal breathing room reserved on each side of a slot button's
// label -- the shrink-to-fit loop below targets `size.x` minus this much.
const SLOT_LABEL_H_PADDING: f32 = 10.0;
// Smallest the slot label font is allowed to shrink to before we just
// accept an overflow -- below this a preset name stops being legible.
const SLOT_LABEL_MIN_FONT: f32 = 10.0;

// ---------------------------------------------------------------------
// Preset-slot button -- loads one of the built-in roomtone presets (see
// `editor::BUILTIN_PRESETS`) on click; visually a smaller sibling of the
// drop zone's own bordered box (same corner radius family, same border
// color language).
// ---------------------------------------------------------------------
pub fn preset_slot_button(ui: &mut Ui, size: Vec2, label: &str) -> Response {
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    if ui.is_rect_visible(rect) {
        let border_color = if response.hovered() { ACCENT } else { ACCENT_DIM };
        ui.painter().rect_filled(rect, 8.0, VOID_900);
        ui.painter().rect_stroke(rect, 8.0, Stroke::new(1.5_f32, border_color), StrokeKind::Inside);
        // Preset names vary in length ("Dutch Church" vs "Rosemary Hall")
        // -- shrink the font in half-point steps rather than fixing it at
        // 16.0, so a longer name doesn't clip or spill past the border.
        let max_width = size.x - SLOT_LABEL_H_PADDING;
        let mut font_size = 16.0_f32;
        let galley = loop {
            let galley = ui.painter().layout_no_wrap(label.to_owned(), label_font(font_size), WARM_ASH);
            if galley.size().x <= max_width || font_size <= SLOT_LABEL_MIN_FONT {
                break galley;
            }
            font_size -= 0.5;
        };
        let text_pos = rect.center() - galley.size() / 2.0;
        ui.painter().galley(text_pos, galley, Color32::WHITE);
    }
    response
}
