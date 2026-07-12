#!/usr/bin/env bash
# tools/probe_api.sh
#
# Measure end-to-end HTTP latency from the caller (PC or 310B itself) to
# the running Flask backend. Use this together with benchmark.py:
#   - benchmark.py tells you the per-frame inference cost on the 310B
#   - probe_api.sh tells you what the *frontend* actually feels (network +
#     server-side queueing + json serialise on top of inference)
#
# Usage:
#     # from PC (the typical path):
#     bash tools/probe_api.sh http://192.168.137.100:5000/api/action 100
#
#     # from 310B itself (loopback, isolates network cost):
#     bash tools/probe_api.sh http://127.0.0.1:5000/api/action 100
#
# Args:
#     $1 = full URL  (default http://127.0.0.1:5000/api/action)
#     $2 = sample count (default 100)
#
# Output:
#     mean / p50 / p95 / p99 / max round-trip in milliseconds, plus the size
#     of the last response payload so you can spot regressions if /api/action
#     starts returning a much bigger blob.

set -e

URL=${1:-http://127.0.0.1:5000/api/action}
N=${2:-100}

echo "probing $URL  ($N samples)"
echo "warm-up 5 requests..."
for _ in 1 2 3 4 5; do
  curl -s -o /dev/null "$URL" || true
done

echo
TIMES=()
for i in $(seq 1 "$N"); do
  T=$(curl -s -o /tmp/probe_last.json -w "%{time_total}" "$URL" || echo "0")
  TIMES+=("$T")
done

LAST_BYTES=$(wc -c < /tmp/probe_last.json)

python3 - <<PY
import statistics, sys
times_s = [${TIMES[*]/%/,}]
ms = [t * 1000.0 for t in times_s if t > 0]
ms.sort()
n = len(ms)
def pct(q):
    if not ms: return 0.0
    return ms[min(n - 1, int(n * q / 100))]
print("samples : %d" % n)
print("mean ms : %.2f" % (statistics.mean(ms) if ms else 0))
print("p50  ms : %.2f" % pct(50))
print("p95  ms : %.2f" % pct(95))
print("p99  ms : %.2f" % pct(99))
print("max  ms : %.2f" % (max(ms) if ms else 0))
print("min  ms : %.2f" % (min(ms) if ms else 0))
print("response payload bytes (last sample): $LAST_BYTES")
PY
