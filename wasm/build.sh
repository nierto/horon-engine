#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
RUSTFLAGS="${RUSTFLAGS:--D warnings}" cargo build \
  --manifest-path "$DIR/Cargo.toml" \
  --target wasm32-unknown-unknown \
  --release

cp "$DIR/target/wasm32-unknown-unknown/release/horon_wasm.wasm" "$DIR/horon_wasm.wasm"
ls -lh "$DIR/horon_wasm.wasm"
