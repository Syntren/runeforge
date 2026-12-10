#!/usr/bin/env bash
set -euo pipefail

BIN="./target/release/runeforge"
NEEDS_BUILD=0
if [ ! -x "$BIN" ]; then
    NEEDS_BUILD=1
elif [ -n "$(find src Cargo.toml -type f -newer "$BIN" -print -quit)" ]; then
    NEEDS_BUILD=1
fi

if [ "$NEEDS_BUILD" -eq 1 ]; then
    echo "[RuneForge] Building native release binary..."
    RUSTFLAGS="-C target-cpu=native" cargo build --release
fi

exec "$BIN" --train "$@"
