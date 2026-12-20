#!/usr/bin/env bash
# =====================================================================
# Run the paper's full experiment suite on a compute server, end to end:
# environment check -> tests -> smoke suite -> full suite (with retries)
# -> collect.py -> summarize.py -> analyze.py -> one archive to copy back.
#
# Usage (from anywhere; the script finds the repository root):
#
#   bash experiments/run/run_full.sh                      # everything, default settings
#   WORKERS=30 bash experiments/run/run_full.sh           # set the parallelism
#   EXPERIMENTS="rq3_scaling rq5_policies" bash experiments/run/run_full.sh   # a subset
#   SETUP=1 bash experiments/run/run_full.sh              # also create the conda env first
#
# Another matrix, e.g. the trait matrix (README.md): first its check suite, which finds
# failures and measures the time, then, once you have read its report, a longer suite:
#
#   MATRIX=experiments/matrix_traits.yaml SUITE=check bash experiments/run/run_full.sh
#   MATRIX=experiments/matrix_traits.yaml SUITE=traits bash experiments/run/run_full.sh
#
# Run it detached so a dropped SSH session does not stop it:
#
#   nohup bash experiments/run/run_full.sh > run_full.out 2>&1 &
#   tail -f run_full.out
#
# or inside tmux/screen. Every run is kept in one store, shared by all suites and
# matrices. It is safe to re-run: run_experiments.py skips runs already SUCCESS in
# the store and retries FAILED ones, so an interrupted run resumes where it stopped.
#
# Settings (environment variables):
#   WORKERS        parallel runs (default: physical cores - 2, or one per 2 GiB of available
#                  RAM if that is fewer; at least 1)
#   MATRIX         experiment matrix (default: experiments/matrix.yaml)
#   CONDA_ENV      conda environment (default: scquan)
#   SUITE          suite of the matrix (default: full)
#   STORE          run store (default: experiments/results/store); one per server and
#                  WORKERS setting if you compare wall-clock timings
#   OTHER_COMMITS  stored runs computed by another commit: refuse (default), rerun or reuse
#   OUT            where the suite's tables go (default: experiments/results/<SUITE>, or
#                  experiments/results/<matrix name>/<SUITE> for another matrix)
#   EXPERIMENTS    space-separated experiment names (default: all of the suite)
#   TIMEOUT        seconds per run (default: matrix.yaml's defaults.timeout)
#   RETRIES        extra passes over FAILED runs (default: 1)
#   HEARTBEAT      seconds between progress reports of run_experiments.py (default: 60;
#                  0 = off): done/total, throughput, ETA, longest runs in progress, load, RAM
#   THREADS        threads per run for OpenMP/BLAS/Rayon (default: 1; empty = library
#                  defaults). One thread keeps 30 parallel runs from oversubscribing the
#                  CPU and makes schedule_latency comparable across runs; the simulated
#                  results are identical either way (seeded).
#   SETUP=1        create the conda env and install requirements before running
#   SKIP_TESTS=1   skip pytest
#   SKIP_SMOKE=1   skip the smoke suite (another matrix never runs it: its check suite does that job)
#   FORCE=1        run a longer suite although the matrix's check suite is not clean
#   MIN_DISK_GB    free disk space required (default: 20 for another matrix, 0 = no check otherwise)
#   ALLOW_DIRTY=1  run with uncommitted source changes (rows get git_commit "-dirty")
#   PACK_JSON=1    include json/ (per-batch records, needed for Gantt redraws) in the archive
# =====================================================================

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

CONDA_ENV="${CONDA_ENV:-scquan}"
SUITE="${SUITE:-full}"
DEFAULT_MATRIX="experiments/matrix.yaml"
MATRIX="${MATRIX:-$DEFAULT_MATRIX}"
[[ -f "$MATRIX" ]] || { echo "ERROR: no matrix $MATRIX (path from the repository root)"; exit 1; }
if [[ "$MATRIX" -ef "$DEFAULT_MATRIX" ]]; then
    RESULTS="experiments/results"
    MIN_DISK_GB="${MIN_DISK_GB:-0}"
else
    RESULTS="experiments/results/$(basename "$MATRIX" .yaml)"
    MIN_DISK_GB="${MIN_DISK_GB:-20}"
fi
OUT="${OUT:-$RESULTS/$SUITE}"
STORE="${STORE:-experiments/results/store}"
OTHER_COMMITS="${OTHER_COMMITS:-refuse}"
# A matrix with a check suite runs its other suites only after a clean check
HAS_CHECK=0; grep -q '^  check:' "$MATRIX" && HAS_CHECK=1
EXPERIMENTS="${EXPERIMENTS:-}"
TIMEOUT="${TIMEOUT:-}"
RETRIES="${RETRIES:-1}"
HEARTBEAT="${HEARTBEAT:-60}"
THREADS="${THREADS-1}"
STAMP="$(date +%Y%m%d_%H%M%S)"

physical_cores() {
    local n
    n=$(lscpu -p=Core,Socket 2>/dev/null | grep -v '^#' | sort -u | wc -l)
    [[ "$n" -gt 0 ]] 2>/dev/null || n=$(nproc 2>/dev/null || echo 2)
    echo "$n"
}
available_gb() { awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo 2>/dev/null; }
if [[ -z "${WORKERS:-}" ]]; then
    WORKERS=$(( $(physical_cores) - 2 ))
    BY_MEMORY="$(available_gb)"
    [[ -n "$BY_MEMORY" ]] && (( BY_MEMORY / 2 < WORKERS )) && WORKERS=$(( BY_MEMORY / 2 ))
    (( WORKERS < 1 )) && WORKERS=1
fi

mkdir -p "$OUT" "$STORE"
LOG="$OUT/run_full_$STAMP.log"
exec > >(tee -a "$LOG") 2>&1

step() { printf '\n==== [%s] %s ====\n' "$(date '+%F %T')" "$*"; }
die()  { printf '\nERROR: %s\n' "$*"; exit 1; }

# ---------------------------------------------------------------------
step "Conda environment: $CONDA_ENV"
CONDA_BASE="$(conda info --base 2>/dev/null || true)"
for candidate in "$CONDA_BASE" "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" "/opt/conda"; do
    if [[ -n "$candidate" && -f "$candidate/etc/profile.d/conda.sh" ]]; then
        # shellcheck disable=SC1091
        source "$candidate/etc/profile.d/conda.sh"
        break
    fi
done
command -v conda >/dev/null || die "conda not found; install Miniconda or put conda on PATH"
set +u    # conda's activate/deactivate hooks reference unset variables

if [[ "${SETUP:-0}" == "1" ]]; then
    if ! conda env list | awk '{print $1}' | grep -qx "$CONDA_ENV"; then
        conda create -n "$CONDA_ENV" python=3.12 -y || die "conda create failed"
    fi
    conda activate "$CONDA_ENV" || die "cannot activate $CONDA_ENV"
    pip install -r requirements.txt && pip install -e . || die "pip install failed"
else
    conda activate "$CONDA_ENV" || die "cannot activate $CONDA_ENV (run with SETUP=1 to create it)"
fi
set -u

python - <<'EOF' || die "Python environment check failed"
import sys
assert sys.version_info[:2] == (3, 12), f"Python 3.12 required, found {sys.version.split()[0]}"
import qiskit, qiskit_aer, qiskit_addon_cutting, mqt.bench, numpy, scipy
print("python", sys.version.split()[0], "| qiskit", qiskit.__version__, "| aer", qiskit_aer.__version__,
      "| cutting", qiskit_addon_cutting.__version__, "| numpy", numpy.__version__, "| scipy", scipy.__version__)
import torch, stable_baselines3, torch_geometric
print("torch", torch.__version__, "| sb3", stable_baselines3.__version__, "| pyg", torch_geometric.__version__)
EOF

if [[ -n "$THREADS" ]]; then
    export OMP_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" \
           NUMEXPR_NUM_THREADS="$THREADS" RAYON_NUM_THREADS="$THREADS"
fi

# ---------------------------------------------------------------------
step "Repository state"
COMMIT="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
echo "commit $COMMIT"
if [[ -n "$(git status --porcelain -- src experiments/{run,analysis,dataset,tools}/*.py "$MATRIX" checkpoints configs requirements.txt 2>/dev/null)" ]]; then
    git status --short -- src experiments/{run,analysis,dataset,tools}/*.py "$MATRIX" checkpoints configs requirements.txt
    [[ "${ALLOW_DIRTY:-0}" == "1" ]] || die "uncommitted changes in code, matrix or models: commit them (or ALLOW_DIRTY=1)"
    echo "WARNING: running with uncommitted changes (ALLOW_DIRTY=1)"
fi
for model in checkpoints/FidelityGNN/model.pt checkpoints/SCIM_MILQ_RL/model.zip checkpoints/QFOR/model.zip; do
    [[ -f "$model" ]] || die "missing trained model $model (see experiments/train/README.md)"
done
ls -d checkpoints/DRLQ/machines_*/ >/dev/null 2>&1 || die "missing DRLQ models in checkpoints/DRLQ/machines_<N>/"

FREE_GB=$(df -Pk "$STORE" | awk 'NR == 2 {print int($4 / 1048576)}')
(( FREE_GB >= MIN_DISK_GB )) || die "${FREE_GB} GiB free in $STORE, ${MIN_DISK_GB} needed (MIN_DISK_GB to change)"

if [[ "$HAS_CHECK" == "1" && "$SUITE" != "check" ]]; then
    step "Check suite of $MATRIX"
    if python experiments/run/estimate_time.py --store "$STORE" --matrix "$MATRIX" \
        --gate "$(python -c 'from qsched.utils.provenance import git_commit; print(git_commit())')"; then
        echo "clean"
    elif [[ "${FORCE:-0}" == "1" ]]; then
        echo "WARNING: running $SUITE although the check suite is not clean (FORCE=1)"
    else
        die "run SUITE=check first and fix its failures (or FORCE=1)"
    fi
fi

# The hardware the paper's Section 6 must report
{
    echo "date: $(date -Is)"
    echo "host: $(hostname)"
    echo "commit: $COMMIT"
    echo "os: $(. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME") / kernel $(uname -r)"
    echo "cpu: $(lscpu 2>/dev/null | sed -n 's/^Model name:[[:space:]]*//p' | head -1)"
    echo "sockets: $(lscpu 2>/dev/null | sed -n 's/^Socket(s):[[:space:]]*//p') | physical cores: $(physical_cores) | logical CPUs: $(nproc)"
    echo "memory: $(free -g 2>/dev/null | awk '/^Mem:/ {print $2 " GiB"}')"
    echo "matrix: $MATRIX | suite: $SUITE"
    echo "workers: $WORKERS | threads per run: ${THREADS:-library default} | timeout: ${TIMEOUT:-matrix default}"
    python -c "import sys; print('python:', sys.version.split()[0])"
    pip freeze 2>/dev/null | grep -iE '^(qiskit|qiskit-aer|qiskit-ibm-runtime|qiskit-addon-cutting|mqt.bench|numpy|scipy|torch|torch.geometric|torch_geometric|stable.baselines3|gymnasium|highspy|pymoo)=='
} > "$OUT/environment.txt"
cat "$OUT/environment.txt"

# Memory sizing (README: budget 2 GB per worker; the learned algorithms load torch)
MEM_GB=$(free -g 2>/dev/null | awk '/^Mem:/ {print $2}')
if [[ -n "$MEM_GB" ]] && (( MEM_GB < WORKERS * 2 )); then
    echo "WARNING: ${MEM_GB} GiB RAM for $WORKERS workers (< 2 GiB each); consider WORKERS=$(( MEM_GB / 2 ))"
fi

# ---------------------------------------------------------------------
if [[ "${SKIP_TESTS:-0}" != "1" ]]; then
    step "Test suite"
    python -m pytest tests -q -x || die "tests failed; fix them before a long run"
fi

if [[ "${SKIP_SMOKE:-0}" != "1" && "$SUITE" != "smoke" && "$MATRIX" -ef "$DEFAULT_MATRIX" ]]; then
    step "Smoke suite (pipeline check)"
    python experiments/run/run_experiments.py --suite smoke --workers "$WORKERS" --store "$STORE" \
        --other-commits "$OTHER_COMMITS" || die "smoke suite failed; see above and $STORE/logs/"
fi

# ---------------------------------------------------------------------
SELECTION=(--matrix "$MATRIX" --suite "$SUITE" --store "$STORE")
for experiment in $EXPERIMENTS; do SELECTION+=(--experiment "$experiment"); done
ARGS=("${SELECTION[@]}" --workers "$WORKERS" --heartbeat "$HEARTBEAT" --other-commits "$OTHER_COMMITS")
[[ -n "$TIMEOUT" ]] && ARGS+=(--timeout "$TIMEOUT")

step "Plan"
python experiments/run/run_experiments.py "${ARGS[@]}" --dry-run || die "cannot plan suite $SUITE"

STATUS=1
for (( attempt = 0; attempt <= RETRIES; attempt++ )); do
    if (( attempt == 0 )); then step "Running suite $SUITE"; else step "Retry pass $attempt over FAILED runs"; fi
    python experiments/run/run_experiments.py "${ARGS[@]}"
    STATUS=$?
    (( STATUS == 0 )) && break
    (( STATUS == 1 )) || die "run_experiments.py stopped (exit code $STATUS)"
done

# ---------------------------------------------------------------------
step "Collect, summarize and analyze"
COLLECT=("${SELECTION[@]}" --out "$OUT")
[[ "$OTHER_COMMITS" == "reuse" ]] && COLLECT+=(--mixed-commits)
python experiments/run/collect.py "${COLLECT[@]}" || die "collect.py failed"
python experiments/analysis/summarize.py "$OUT/runs.csv" > "$OUT/summarize_stdout.txt" || die "summarize.py failed"
head -5 "$OUT/summarize_stdout.txt"
if [[ "$HAS_CHECK" == "1" && "$SUITE" == "check" ]]; then
    python experiments/run/estimate_time.py --store "$STORE" --matrix "$MATRIX" --workers "$WORKERS" \
        | tee "$OUT/estimate.txt"
    [[ "${PIPESTATUS[0]}" == "0" ]] || die "estimate_time.py failed"
elif grep -q '^  cases:' "$MATRIX"; then
    python experiments/analysis/strengths.py "$OUT/runs.csv" || die "strengths.py failed"
else
    python experiments/analysis/analyze.py "$OUT/runs.csv" --store "$STORE" || die "analyze.py failed"
fi

python - "$OUT/runs.csv" <<'EOF'
import csv, sys
from collections import Counter
with open(sys.argv[1], newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
status = Counter(r["process_status"] for r in rows)
print(f"runs: {len(rows)}  " + "  ".join(f"{k}: {v}" for k, v in sorted(status.items())))
failed = [r for r in rows if r["process_status"] != "SUCCESS"]
reasons = Counter((r["algorithm"], (r["error_message"] or "")[:40]) for r in failed)
for (algorithm, reason), count in reasons.most_common(15):
    print(f"  FAILED {count:5d}  {algorithm:15s} {reason}")
EOF

# ---------------------------------------------------------------------
step "Archive"
ARCHIVE="$(dirname "$OUT")/$(basename "$OUT")_${STAMP}.tar.gz"
CONTENT=(runs.csv summary.csv ranks.csv group_ranks.csv matrix.yaml environment.txt analysis strengths estimate.txt
         summarize_stdout.txt "$(basename "$LOG")")
EXISTING=()
for item in "${CONTENT[@]}"; do [[ -e "$OUT/$item" ]] && EXISTING+=("$item"); done
if [[ "${PACK_JSON:-0}" == "1" ]]; then    # only this suite's runs, from the shared store
    python - "$OUT/runs.csv" "$STORE" > "$OUT/json_files.txt" <<'EOF' || die "cannot list the JSON results"
import csv, sys
from pathlib import Path
with open(sys.argv[1], newline="", encoding="utf-8") as f:
    names = sorted({f"json/{row['run_key']}.json" for row in csv.DictReader(f)})
print("\n".join(name for name in names if (Path(sys.argv[2]) / name).is_file()))
EOF
    EXISTING+=(-C "$(realpath "$STORE")" -T "$(realpath "$OUT/json_files.txt")")
fi
tar -czf "$ARCHIVE" -C "$OUT" "${EXISTING[@]}" && echo "wrote $ARCHIVE ($(du -h "$ARCHIVE" | cut -f1))"
echo "copy back with: scp $(hostname):$(realpath "$ARCHIVE") ."

if (( STATUS != 0 )); then
    echo "Finished with FAILED runs (listed above); re-run this script to retry them."
    exit 1
fi
echo "Finished: all runs succeeded."
