#!/usr/bin/env bash
# End-to-end public verification bench for `hep-columns`:
#   1. Pure-Rust tests (default + --all-features), doctests, rustfmt, clippy, rustdoc.
#   2. Live cross-tool parity on the EXACT SAME `.root` input files (both `TTree` and Format 1.0
#      `ROOT::RNTuple`, generated deterministically by `uproot`), comparing pure-Rust
#      `hep-root` + `hep-columns` + `hep-hist` against `uproot` + `awkward` + `numpy` + `vector`
#      + `coffea` + `boost-histogram` across every single module, offset, mask, element, cutflow,
#      weight, and UHI histogram/profile.
#   3. Optional verification against any user-supplied real CMS NanoAOD `.root` file
#      (`--root-file /path/to/nanoaod.root`) and against the `hep_columns` Python bindings
#      (`--check-python-bindings`).
#
# Usage:
#   ./tests/oracle/verify_all.sh
#   ./tests/oracle/verify_all.sh --python /path/to/python3 --events 500
#   ./tests/oracle/verify_all.sh --root-file /path/to/nanoaod.root --max-events 1000
#   ./tests/oracle/verify_all.sh --skip-cargo --prebuilt target/release/examples --require-oracles

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT_DIR"

SKIP_CARGO=0
PREBUILT=""
REQUIRE_ORACLES=0
CHECK_PY_BINDINGS=0
PY="${PYTHON:-python3}"
EVENTS=500
MAX_EVENTS=""
USER_ROOT_FILES=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-cargo) SKIP_CARGO=1; shift ;;
        --prebuilt) PREBUILT="$2"; shift 2 ;;
        --require-oracles) REQUIRE_ORACLES=1; shift ;;
        --check-python-bindings) CHECK_PY_BINDINGS=1; shift ;;
        --python) PY="$2"; shift 2 ;;
        --events) EVENTS="$2"; shift 2 ;;
        --max-events) MAX_EVENTS="$2"; shift 2 ;;
        --root-file) USER_ROOT_FILES+=("$2"); shift 2 ;;
        -h|--help)
            sed -n '2,20p' "$0"
            exit 0
            ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

run_rust_parity() {
    if [[ -n "$PREBUILT" && -x "$PREBUILT/verify_parity" ]]; then
        "$PREBUILT/verify_parity" "$@"
    else
        cargo run --quiet --release --locked --all-features --example verify_parity -- "$@"
    fi
}

has_py() {
    "$PY" -c "import $1" >/dev/null 2>&1
}

if [[ "$SKIP_CARGO" -eq 0 ]]; then
    echo "=== 1. Pure-Rust tests, doctests, clippy, fmt, rustdoc ==="
    cargo fmt --check
    cargo test --all-targets --locked
    cargo test --all-targets --all-features --locked
    cargo test --doc --all-features --locked
    cargo clippy --all-targets --locked -- -D warnings
    cargo clippy --all-targets --all-features --locked -- -D warnings
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features --locked
fi

TMP="$(mktemp -d "${TMPDIR:-/tmp}/hep-columns-verify.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

PY_BINDING_ARGS=()
if [[ "$CHECK_PY_BINDINGS" -eq 1 ]]; then
    PY_BINDING_ARGS=(--check-python-bindings)
fi

echo "=== 2. Live cross-tool parity on uproot-generated NanoAOD TTree & Format 1.0 RNTuple ==="
if has_py "uproot, awkward, numpy, vector, coffea, boost_histogram"; then
    "$PY" tests/oracle/verify_parity.py generate "$TMP/fixtures" --events "$EVENTS"

    run_rust_parity run "$TMP/fixtures/nanoaod_fixture_ttree.root" "$TMP/out_ttree"
    run_rust_parity run "$TMP/fixtures/nanoaod_fixture_rntuple.root" "$TMP/out_rntuple"

    # Prove TTree and Format 1.0 RNTuple give 0-ULP bit-identical Rust outputs.
    "$PY" tests/oracle/verify_parity.py compare-dumps "$TMP/out_ttree" "$TMP/out_rntuple"

    # Compare both against uproot + awkward + numpy + vector + coffea + boost-histogram.
    "$PY" tests/oracle/verify_parity.py compare \
        "$TMP/fixtures/nanoaod_fixture_ttree.root" "$TMP/out_ttree" "${PY_BINDING_ARGS[@]}"
    "$PY" tests/oracle/verify_parity.py compare \
        "$TMP/fixtures/nanoaod_fixture_rntuple.root" "$TMP/out_rntuple" "${PY_BINDING_ARGS[@]}"
else
    msg="Skipping live Python parity oracle (needs uproot, awkward, numpy, vector, coffea, boost-histogram in $PY)"
    if [[ "$REQUIRE_ORACLES" -eq 1 ]]; then
        echo "ERROR: $msg" >&2
        exit 1
    fi
    echo "NOTE: $msg"
fi

if [[ "${#USER_ROOT_FILES[@]}" -gt 0 ]]; then
    echo "=== 3. Live cross-tool parity on user-supplied ROOT file(s) ==="
    if ! has_py "uproot, awkward, numpy, vector, coffea, boost_histogram"; then
        echo "ERROR: user --root-file requested, but required Python oracle packages are missing in $PY" >&2
        exit 1
    fi
    EXTRA_ARGS=()
    if [[ -n "$MAX_EVENTS" ]]; then
        EXTRA_ARGS=(--max-events "$MAX_EVENTS")
    fi
    idx=0
    for rfile in "${USER_ROOT_FILES[@]}"; do
        odir="$TMP/out_user_$idx"
        idx=$((idx + 1))
        run_rust_parity run "$rfile" "$odir" "${EXTRA_ARGS[@]}"
        "$PY" tests/oracle/verify_parity.py compare \
            "$rfile" "$odir" "${EXTRA_ARGS[@]}" "${PY_BINDING_ARGS[@]}"
    done
fi

echo "=== All requested hep-columns verifications passed ==="
