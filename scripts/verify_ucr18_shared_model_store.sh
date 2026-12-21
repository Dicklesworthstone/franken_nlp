#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[1/4] Checking rustfmt on UCR-18 shared-store files..."
rustfmt --edition 2024 --check \
  src/shared_model_store.rs \
  tests/ucr18_shared_model_store.rs \
  tests/fixtures/ucr18-shared-store-consumer/src/main.rs
echo "UCR18_RUSTFMT_PASS"

echo "[2/4] Running UCR-18 shared model-store qualification suite (default features)..."
cargo test --locked --test ucr18_shared_model_store -- --nocapture

echo "[3/4] Running standalone public-interface consumer (positive control)..."
cargo run --manifest-path tests/fixtures/ucr18-shared-store-consumer/Cargo.toml

echo "[4/4] Running standalone consumer --failing-control (negative control)..."
if cargo run --manifest-path tests/fixtures/ucr18-shared-store-consumer/Cargo.toml -- --failing-control; then
  echo "ERROR: UCR-18 negative control unexpectedly succeeded" >&2
  exit 1
else
  echo "UCR18_NEGATIVE_CONTROL_FAIL_EXPECTED=ok"
fi

echo "UCR18_E2E_ALL_PASS"
