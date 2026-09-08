#!/bin/sh
# Builds continuum-plugin's CLAP/VST3 bundles and installs them into this
# machine's local user plugin directories for testing in a DAW on Linux.
# Not a real release/packaging step -- Linux-only local dev loop, matching
# the sibling Bravo-7/Mainframe7 projects' own install.sh convention.
set -e

script_dir=$(cd "$(dirname "$0")" && pwd)
cd "$script_dir"

cargo xtask bundle continuum-plugin --release

name="Continuum"
mkdir -p "$HOME/.clap" "$HOME/.vst3"
cp "target/bundled/$name.clap" "$HOME/.clap/"
rm -rf "$HOME/.vst3/$name.vst3"
cp -r "target/bundled/$name.vst3" "$HOME/.vst3/"

echo "Installed to ~/.clap/$name.clap and ~/.vst3/$name.vst3"
