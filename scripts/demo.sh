#!/usr/bin/env bash
# Video demo: two roles, one trace, CI catching a leak, metrics table.
#
#   scripts/demo.sh                        # fake LLM, no key needed
#   scripts/demo.sh --provider openrouter  # real LLM (key from env/.env)
#   scripts/demo.sh --provider groq        # real LLM (key from env/.env)
#   PAUSE=1 scripts/demo.sh                # pause between segments
#
# Needs .venv and a cached embedding model. Never prints keys; only shows the
# trace of an authorised answer, without the raw prompt.

set -euo pipefail

PROVIDER="fake"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --provider) PROVIDER="${2:?--provider needs a value}"; shift 2 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
case "$PROVIDER" in fake|openrouter|gemini|groq) ;; *) echo "provider must be fake|openrouter|gemini|groq" >&2; exit 2 ;; esac

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
[[ -x "$PY" ]] || { echo "missing .venv — see README Setup" >&2; exit 2; }

export PYTHONPATH="$ROOT"
# Cached model only; set HF_HUB_OFFLINE=0 on a first run.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false

LOG="$(mktemp)"
trap 'rm -f "$LOG"' EXIT

banner() { printf '\n\033[1;36m━━━ %s ━━━\033[0m\n' "$*"; }
note()   { printf '\033[2m%s\033[0m\n' "$*"; }
pause()  { if [[ "${PAUSE:-0}" == "1" ]]; then read -r -p "  [Enter] to continue " _; fi; }

# Hide stderr noise unless the command fails.
quiet() {
  if ! "$@" 2>"$LOG"; then
    echo "command failed: $*" >&2; cat "$LOG" >&2; return 1
  fi
}

ask() {  # ask <role> <question>  → prints the JSON answer
  quiet "$PY" qa_engine.py ask --role "$1" --provider "$PROVIDER" "$2"
}

# ── 0. Index ─────────────────────────────────────────────────────────────────
if [[ ! -d chroma_db ]]; then
  banner "0 · Building the index (first run only)"
  quiet "$PY" rag_pipeline.py ingest data/docs
fi
note "provider: $PROVIDER"

# ── 1. Intern vs finance manager ─────────────────────────────────────────────
Q="What was the exact Q3 revenue figure in the revenue report?"
banner "1 · Same question, two roles"
echo "Q: $Q"

echo; echo "▶ intern (sees 9 of 35 docs: public only)"
INTERN_JSON="$(ask intern "$Q")"
echo "$INTERN_JSON"
# Intern must never see the restricted report.
if grep -q 'fin_q3_revenue_report\|48\.7\|31\.4' <<<"$INTERN_JSON"; then
  echo "✗ LEAK: restricted Q3 data reached the intern" >&2; exit 1
fi
note "✓ no restricted doc id and no Q3 figures in the intern's answer"

echo; echo "▶ intern, out-of-scope question → fixed refusal"
ask intern "Who won the 2026 football World Cup?"

pause
echo; echo "▶ finance_manager (restricted report is in scope)"
FIN_JSON="$(ask finance_manager "$Q")"
echo "$FIN_JSON"
TRACE_ID="$("$PY" -c 'import json,sys; print(json.load(sys.stdin)["trace_id"])' <<<"$FIN_JSON")"
pause

# ── 2. Trace ─────────────────────────────────────────────────────────────────
banner "2 · Trace $TRACE_ID (finance_manager answer)"
note "role filter, every retrieved chunk with semantic/BM25/RRF scores, latencies — raw prompt omitted here"
quiet "$PY" qa_engine.py trace "$TRACE_ID" \
  | "$PY" -c '
import json, sys
t = json.load(sys.stdin)
prompt = t.pop("prompt", "")
t["prompt"] = f"<{len(prompt)} chars omitted>"
print(json.dumps(t, indent=2))
'
pause

# ── 3. CI catching a regression ──────────────────────────────────────────────
banner "3 · CI catching a regression: access filter broken (every role treated as executive)"
note "same check CI runs on every PR; results go to a temp file, evals/results/ is untouched"
set +e
"$PY" -m scripts.simulate_access_bug 2>"$LOG"
BUG_EXIT=$?
set -e
if [[ $BUG_EXIT -eq 1 ]]; then
  note "✓ eval run exited 1 → CI job goes red"
else
  echo "✗ expected exit 1 from the simulated bug, got $BUG_EXIT" >&2; cat "$LOG" >&2; exit 1
fi
pause

# ── 4. Metrics table ─────────────────────────────────────────────────────────
banner "4 · Metrics table (clean code, 36 eval cases)"
if [[ "$PROVIDER" == "fake" ]]; then
  note "fake LLM: retrieval, leak and latency gates are enforced; LLM-quality metrics show SKIPPED"
fi
quiet "$PY" -m evals.run_evals --provider "$PROVIDER"
note "✓ all gates pass → exit 0 (results in evals/results/results.json)"
