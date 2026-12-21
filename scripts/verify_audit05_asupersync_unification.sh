#!/usr/bin/env bash
set -euo pipefail

# FrankenOS Audit #5 (`GOV.03`, `AGT.13`, `AGT.19`) reproducible verification:
#   1. Compare default (runtime-free), production (`asupersync-runtime,metadata-store,frankentorch-leaves`),
#      and test-only (`asupersync-census`) dependency graphs; prove single crates.io `asupersync 0.7.0`
#      and zero `rayon`.
#   2. Run `dependency_policy`, `audit05_asupersync_unification`, hosted runtime suites,
#      `storage_policy` (`metadata-store`), and `g0_asupersync_census`.
#   3. Build & run standalone external multi-suite consumer (`franken_nlp` + `fsqlite 0.6.0` +
#      `asupersync 0.7.0`) and prove single runtime identity + caller-owned context.
#   4. Negative control: intentionally mismatched `asupersync = "=0.6.2"` graph is detected.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== 1. Dependency Graph Comparison (Default vs Production vs Census vs All-Features) ==="
if cargo tree --locked -i asupersync >/dev/null 2>&1; then
  echo "FAIL: default profile must remain runtime-free"
  exit 1
fi
echo "DEFAULT_PROFILE_RUNTIME_FREE=ok"

echo "--- Production feature union (asupersync-runtime,metadata-store,frankentorch-leaves) ---"
cargo tree --locked --features asupersync-runtime,metadata-store,frankentorch-leaves -i asupersync
echo "--- Test-only census feature (asupersync-census) ---"
cargo tree --locked --features asupersync-census -i asupersync
echo "--- Full --all-features ---"
cargo tree --locked --all-features -i asupersync

ASUP_COUNT="$(cargo metadata --locked --all-features --format-version 1 | jq '[.packages[] | select(.name == "asupersync")] | length')"
test "$ASUP_COUNT" -eq 1 || { echo "FAIL: expected 1 asupersync package, found $ASUP_COUNT"; exit 1; }
if cargo tree --locked --all-features -i rayon >/dev/null 2>&1; then
  echo "FAIL: rayon must not enter --all-features graph"
  exit 1
fi
echo "FNLP_AUDIT05_GRAPHS_PASS"

echo "=== 2. Policy, Streaming/Batching Cancellation, Hosted, Storage & Census Suites ==="
cargo test --locked --test dependency_policy
cargo test --locked --features asupersync-runtime --test audit05_asupersync_unification --test hosted_runtime --test hosted_int4_runtime --test hosted_int4_snapshot
cargo test --locked --features metadata-store --test storage_policy
CENSUS_TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/target}/census"
CARGO_TARGET_DIR="$CENSUS_TARGET_DIR" cargo test --locked --features asupersync-census --test g0_asupersync_census
echo "FNLP_AUDIT05_SUITES_PASS"

echo "=== 3. Standalone Multi-Suite Consumer (franken_nlp + fsqlite 0.6.0 + asupersync 0.7.0) ==="
CONSUMER_MANIFEST="$REPO_ROOT/tests/fixtures/audit05-suite-consumer/Cargo.toml"
cargo tree --manifest-path "$CONSUMER_MANIFEST" -i asupersync
CONSUMER_ASUP_COUNT="$(cargo metadata --manifest-path "$CONSUMER_MANIFEST" --format-version 1 | jq '[.packages[] | select(.name == "asupersync")] | length')"
test "$CONSUMER_ASUP_COUNT" -eq 1 || { echo "FAIL: consumer resolved $CONSUMER_ASUP_COUNT asupersync versions"; exit 1; }
cargo run --manifest-path "$CONSUMER_MANIFEST"
echo "FNLP_AUDIT05_CONSUMER_PASS"

echo "=== 4. Negative Control: Intentionally Mismatched Dependency Graph Detection ==="
NEG_DIR="${TMPDIR:-/tmp}/fnlp-audit05-neg-$$"
mkdir -p "$NEG_DIR/src"
cat > "$NEG_DIR/Cargo.toml" <<EOF
[package]
name = "audit05-mismatched-control"
version = "0.1.0"
edition = "2024"
publish = false

[workspace]

[dependencies]
asupersync = "=0.6.2"
franken_nlp = { path = "$REPO_ROOT", features = ["asupersync-runtime"] }
EOF
cat > "$NEG_DIR/src/main.rs" <<'EOF'
fn main() {}
EOF
NEG_ASUP_COUNT="$(cargo metadata --manifest-path "$NEG_DIR/Cargo.toml" --format-version 1 | jq '[.packages[] | select(.name == "asupersync")] | length')"
echo "NEGATIVE_CONTROL_ASUPERSYNC_COUNT=$NEG_ASUP_COUNT"
test "$NEG_ASUP_COUNT" -gt 1 || { echo "FAIL: negative control did not produce duplicate asupersync versions"; exit 1; }
echo "FNLP_AUDIT05_NEGATIVE_CONTROL_DETECTED"
echo "FNLP_AUDIT05_ALL_PASS"
