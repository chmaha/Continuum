//! Dev-only binary for visually testing the GUI without a DAW.
//! `cargo run --release -p continuum-plugin --bin standalone`
use nih_plug::prelude::*;

fn main() {
    nih_export_standalone::<continuum_plugin::ContinuumPlugin>();
}
