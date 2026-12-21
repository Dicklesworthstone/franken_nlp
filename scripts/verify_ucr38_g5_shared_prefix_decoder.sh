#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[1/4] Checking rustfmt on UCR-38 G5 files..."
rustfmt --edition 2024 --check \
  src/shared_prefix_decoder.rs \
  tests/ucr38_g5_shared_prefix_decoder.rs \
  tests/fixtures/ucr38-g5-prefix-consumer/src/main.rs
echo "UCR38_RUSTFMT_PASS"

echo "[2/4] Running UCR-38 G5 shared-prefix qualification suite..."
cargo test --locked --test ucr38_g5_shared_prefix_decoder -- --nocapture

echo "[3/4] Running standalone G5 public-interface consumer (positive control)..."
cargo run --manifest-path tests/fixtures/ucr38-g5-prefix-consumer/Cargo.toml

echo "[4/4] Running standalone G5 consumer --failing-control (stale-generation negative control)..."
if cargo run --manifest-path tests/fixtures/ucr38-g5-prefix-consumer/Cargo.toml -- --failing-control; then
  echo "ERROR: UCR-38 negative control unexpectedly succeeded" >&2
  exit 1
else
  echo "UCR38_NEGATIVE_CONTROL_FAIL_EXPECTED=ok"
fi

echo "UCR38_E2E_ALL_PASS"
