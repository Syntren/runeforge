#!/usr/bin/env bash
set -euo pipefail
echo "Building RuneForge with native CPU optimizations (AVX2/FMA/AVX-512)..."
RUSTFLAGS="-C target-cpu=native" cargo build --release
echo "Running 5-run benchmark suite..."
./target/release/runeforge --bench --runs 5
