#!/usr/bin/env bash
# Pack all run logs (configs, jsonl/csv metrics, summaries, stdout) -- no model weights are written,
# so the archive is small (~1-5 MB per run). Send the resulting .tar.gz back to the analysis team.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-runs}
name="stalebank_logs_$(hostname -s)_$(date +%Y%m%d_%H%M).tar.gz"
tar -czf "$name" "$OUT"
python -c "import sys; sys.path.insert(0,'.'); from stalebank.metrics import iter_runs; print(sum(1 for _ in iter_runs('$OUT')), 'finished runs')"
echo "wrote $name ($(du -h "$name" | cut -f1))"
