#!/usr/bin/env bash
# Enforce release dependency policy on the named `production` feature graph:
#   1. Cargo.toml defines `production` without `asupersync-census` or `test-internals`.
#   2. `cargo metadata --locked --features production` resolves zero `rayon` / `rayon-core`.
#   3. `cargo metadata --locked --features production` resolves exactly one `asupersync`
#      package from crates.io, with `test-internals` disabled.
#   4. `cargo tree --locked --features production -e normal,build` contains zero `rayon`
#      and exactly one `asupersync` identity.
set -euo pipefail

readonly REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

fail() {
    printf 'DEPENDENCY_POLICY RESULT=FAIL reason=%s\n' "$1" >&2
    exit 1
}

if [[ ! -f "${REPO_ROOT}/Cargo.toml" ]]; then
    fail 'missing-cargo-toml'
fi

PROD_LINE="$(awk '
    /^[[:space:]]*\[features\][[:space:]]*$/ { in_features = 1; next }
    in_features && /^[[:space:]]*\[/ { exit }
    in_features && /^[[:space:]]*production[[:space:]]*=/ { print; exit }
' "${REPO_ROOT}/Cargo.toml")"

if [[ -z "${PROD_LINE}" ]]; then
    fail 'missing-production-feature'
fi

case "${PROD_LINE}" in
    *asupersync-census*|*test-internals*)
        fail 'production-enables-test-internals'
        ;;
esac

command -v cargo >/dev/null 2>&1 || fail 'cargo-missing'
command -v python3 >/dev/null 2>&1 || fail 'python3-missing'

META_JSON="$(mktemp "${TMPDIR:-/tmp}/fnlp-dep-policy-meta.XXXXXX")"
TREE_TXT="$(mktemp "${TMPDIR:-/tmp}/fnlp-dep-policy-tree.XXXXXX")"

cargo metadata --locked --features production --format-version 1 >"${META_JSON}" \
    || fail 'cargo-metadata-failed'
cargo tree --locked --features production -e normal,build >"${TREE_TXT}" \
    || fail 'cargo-tree-failed'

python3 - "${META_JSON}" "${TREE_TXT}" <<'PY'
import json
import sys
from pathlib import Path

meta = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
tree_text = Path(sys.argv[2]).read_text(encoding="utf-8")

packages = {pkg["id"]: pkg for pkg in meta["packages"]}
resolve = meta["resolve"]
root_id = resolve.get("root")
if not root_id:
    print("DEPENDENCY_POLICY RESULT=FAIL reason=missing-resolve-root", file=sys.stderr)
    raise SystemExit(1)

nodes = {node["id"]: node for node in resolve.get("nodes", [])}

# Walk normal + build edges reachable from root under `--features production`.
reachable: set[str] = set()
stack = [root_id]
while stack:
    pid = stack.pop()
    if pid in reachable:
        continue
    reachable.add(pid)
    node = nodes.get(pid)
    if not node:
        continue
    for dep in node.get("deps", []):
        dep_kinds = dep.get("dep_kinds") or [{"kind": None}]
        if any(dk.get("kind") in (None, "build") for dk in dep_kinds):
            stack.append(dep["pkg"])

rayon_hits = sorted(
    f"{packages[pid]['name']}@{packages[pid]['version']}"
    for pid in reachable
    if packages[pid]["name"] in ("rayon", "rayon-core")
)
if rayon_hits:
    print(f"DEPENDENCY_POLICY RESULT=FAIL reason=rayon-in-production hits={','.join(rayon_hits)}", file=sys.stderr)
    raise SystemExit(1)

if "rayon v" in tree_text or "rayon-core v" in tree_text:
    print("DEPENDENCY_POLICY RESULT=FAIL reason=rayon-in-cargo-tree", file=sys.stderr)
    raise SystemExit(1)

asupersync_ids = sorted(
    pid for pid in reachable if packages[pid]["name"] == "asupersync"
)
if len(asupersync_ids) != 1:
    print(
        f"DEPENDENCY_POLICY RESULT=FAIL reason=asupersync-cardinality count={len(asupersync_ids)}",
        file=sys.stderr,
    )
    raise SystemExit(1)

asup_id = asupersync_ids[0]
asup_pkg = packages[asup_id]
asup_source = asup_pkg.get("source") or ""
if not asup_source.startswith("registry+"):
    print(
        f"DEPENDENCY_POLICY RESULT=FAIL reason=asupersync-not-registry source={asup_source}",
        file=sys.stderr,
    )
    raise SystemExit(1)

asup_features = set(nodes[asup_id].get("features", []))
if "test-internals" in asup_features:
    print("DEPENDENCY_POLICY RESULT=FAIL reason=asupersync-test-internals-enabled", file=sys.stderr)
    raise SystemExit(1)

print(
    f"DEPENDENCY_POLICY RESULT=PASS feature_graph=production "
    f"reachable_packages={len(reachable)} "
    f"asupersync={asup_pkg['version']} asupersync_count=1 "
    f"rayon_count=0 test_internals=absent"
)
PY
