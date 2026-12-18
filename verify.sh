#!/usr/bin/env bash
# Re-run the published examples and check them against expected/.
#
#   bash verify.sh                    # the quickstart only (a few minutes, CPU)
#   bash verify.sh e4b                # one experiment
#   bash verify.sh all                # quickstart e1 e2 e4 e4_random e4b e4c e5 (many hours)
#   bash verify.sh --latency e4b      # also time the models (needs an otherwise idle machine)
#   bash verify.sh --tol 0.002 e1     # accept accuracy differences up to 0.002 (another machine)
#   bash verify.sh --clean all        # delete each example's quantized models once it is done (saves disk)
#   bash verify.sh --record all       # maintainers: rewrite expected/<name> from a clean, committed checkout
#
# Each experiment is run from scratch into runs/verify/<name> (removed first), with the same commands as in
# the header of its configuration file, then compared file by file with expected/<name> by
# scripts/expected.py. Accuracy, per-tensor SQNR, the repair rankings and the configuration findings are
# compared; latency is printed, never compared, because it depends on the machine. Data and models must be
# in place first (see REPRODUCE.md). Exit status: 0 when every experiment passes, 1 otherwise.
set -uo pipefail
cd "$(dirname "$0")"

# The int8audit command and the Python it is installed in: a local .venv if there is one, else the PATH.
if [ -x .venv/bin/int8audit ]; then
  INT8AUDIT=${INT8AUDIT:-.venv/bin/int8audit}; PYTHON=${PYTHON:-.venv/bin/python}
else
  INT8AUDIT=${INT8AUDIT:-int8audit}; PYTHON=${PYTHON:-python3}
fi
TOL=0 TOL_DB=0 LATENCY=0 RECORD=0 CLEAN=0
NAMES=()
while [ $# -gt 0 ]; do
  case $1 in
    --tol) TOL=$2; shift ;;
    --tol-db) TOL_DB=$2; shift ;;
    --latency) LATENCY=1 ;;
    --record) RECORD=1 ;;
    --clean) CLEAN=1 ;;
    -h|--help) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    all) NAMES+=(quickstart e1 e2 e4 e4_random e4b e4c e5) ;;
    quickstart|e1|e2|e3|e4|e4_random|e4b|e4c|e5) NAMES+=("$1") ;;
    *) echo "verify.sh: unknown argument '$1' (see --help)" >&2; exit 2 ;;
  esac
  shift
done
[ ${#NAMES[@]} -eq 0 ] && NAMES=(quickstart)

config_of() {
  case $1 in
    quickstart) echo configs/quickstart.yaml ;;
    e1) echo configs/e1_classification.yaml ;;
    e2) echo configs/e2_retrieval_cub.yaml ;;
    e3) echo configs/e3_latency.yaml ;;
    e4) echo configs/e4_repair.yaml ;;
    e4_random) echo configs/e4_repair_random.yaml ;;
    e4b) echo configs/e4b_repair_percentile.yaml ;;
    e4c) echo configs/e4c_repair_retrieval.yaml ;;
    e5) echo configs/e5_config_traps.yaml ;;
  esac
}

# The accuracy commands of each experiment, in the order of its configuration header.
commands_of() {
  case $1 in
    quickstart|e1) echo "check noise" ;;
    e2) echo "check noise locate" ;;
    e3) echo "check" ;;
    e4|e4b|e4c) echo "check noise repair" ;;
    e4_random) echo "check repair" ;;
    e5) echo "check" ;;
  esac
}

# The exit status each experiment's commands are expected to end with: E5 holds a deliberate error.
status_of() {
  case $1 in
    e5) echo 1 ;;
    *) echo 0 ;;
  esac
}

if [ $RECORD -eq 1 ]; then
  if [ -n "$(git status --porcelain -- src configs scripts verify.sh)" ]; then
    echo "verify.sh --record: commit the changes under src/, configs/ and scripts/ first" >&2; exit 2
  fi
  BASE=runs/expected_src
else
  BASE=runs/verify
  if [ ! -f expected/MANIFEST.json ]; then
    echo "verify.sh: expected/MANIFEST.json is missing" >&2; exit 2
  fi
  "$PYTHON" scripts/expected.py about expected/MANIFEST.json "${NAMES[@]}"
fi

FAILED=()
for name in "${NAMES[@]}"; do
  cfg=$(config_of "$name")
  out=$BASE/$name
  echo "== $name ($cfg) -> $out  $(date -u +%FT%TZ)"
  rm -rf "$out"
  ok=1
  for cmd in $(commands_of "$name"); do
    rc=0; "$INT8AUDIT" "$cmd" --config "$cfg" --out "$out" || rc=$?
    if [ "$rc" -ne "$(status_of "$name")" ]; then
      echo "verify.sh: '$cmd' exited $rc for $name (expected $(status_of "$name"))" >&2; ok=0; break
    fi
  done
  if [ $ok -eq 1 ] && [ $LATENCY -eq 1 ]; then
    "$INT8AUDIT" bench --config "$cfg" --out "$out" && "$INT8AUDIT" report --config "$cfg" --out "$out" \
      && { column -s, -t < "$out/latency.csv" 2>/dev/null || cat "$out/latency.csv"; }
  fi
  [ $CLEAN -eq 1 ] && rm -rf "$out/models"
  if [ $RECORD -eq 1 ]; then
    [ $ok -eq 1 ] || FAILED+=("$name")
  elif [ "$name" = e3 ]; then
    echo "e3 is latency only; nothing to compare (run with --latency to time the models)"
  elif [ $ok -eq 0 ]; then
    FAILED+=("$name")
  elif [ ! -d "expected/$name" ]; then
    echo "verify.sh: expected/$name is missing" >&2; FAILED+=("$name")
  elif ! "$PYTHON" scripts/expected.py compare "expected/$name" "$out" --tol "$TOL" --tol-db "$TOL_DB"; then
    FAILED+=("$name")
  fi
done

if [ $RECORD -eq 1 ] && [ ${#FAILED[@]} -eq 0 ]; then
  recorded=()
  for name in "${NAMES[@]}"; do [ "$name" = e3 ] || recorded+=("$name"); done
  [ ${#recorded[@]} -eq 0 ] || "$PYTHON" scripts/expected.py make --from "$BASE" --to expected "${recorded[@]}" \
    || FAILED+=(make)
fi
echo
if [ ${#FAILED[@]} -eq 0 ]; then
  echo "verify.sh: PASS (${NAMES[*]})"
else
  echo "verify.sh: FAIL (${FAILED[*]})"
  exit 1
fi
