#!/usr/bin/env bash
set -euo pipefail

BIN="./target/release/runeforge"
if [ ! -x "$BIN" ]; then
    echo "[RuneForge] Building native release binary..."
    RUSTFLAGS="-C target-cpu=native" cargo build --release
fi

exec "$BIN" --train "$@"
