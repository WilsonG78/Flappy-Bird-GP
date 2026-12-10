"""Summarize measured C7 runs; accepts summary.json paths."""
import json
from pathlib import Path
import statistics
import sys

runs = {}
for name in sys.argv[1:]:
    row = json.loads(Path(name).read_text())
    runs.setdefault(row['mode'], []).append(row)
if not runs:
    raise SystemExit('Usage: python compare.py results/*/summary.json')
for mode, rows in sorted(runs.items()):
    values = [r['test_mean'] for r in rows]
    q = statistics.quantiles(values, n=4, method='inclusive') if len(values) > 1 else [values[0]] * 3
    print(f'{mode}: n={len(rows)}, median={statistics.median(values):.3f}, IQR=[{q[0]:.3f}, {q[2]:.3f}], '
          f"mean_success_rate={statistics.mean(r['test_success_rate'] for r in rows):.1%}")
