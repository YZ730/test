#!/usr/bin/env bash
# tools/run_msprof.sh
#
# Wrap the benchmark with msprof so you get an Ascend profile that shows
# NPU task time, AI-Core utilisation, and host-side Python time on the
# same timeline. Open the result in Mind Studio or export with msprof.
#
# Usage (on 310B):
#     cd backend_310b1.1
#     bash tools/run_msprof.sh                      # default args
#     bash tools/run_msprof.sh --frames 300         # extra args go to benchmark.py
#     OUT=outputs/pose_msprof bash tools/run_msprof.sh \
#       --frames 100 --warmup 10 --camera 0 \
#       --no-heart --no-expression --no-overlay --pose-detail
#     AIC_METRICS='Custom:PipeUtilization,L2Cache,MemoryUB' \
#       OUT=outputs/pose_msprof bash tools/run_msprof.sh --frames 100
#     OUT=/data/myprof bash tools/run_msprof.sh
#
# After the run:
#     # Convert binary trace to text reports under $OUT/PROF_*/mindstudio_profiler_output/
#     msprof --export=on --output="$OUT"
#
# What you'll learn:
#     - NPU task duration per op (look at op_summary.csv)
#     - Pipeline utilisation (PipeUtilization metric)
#     - Whether memcpy host<->device is a hot spot (host-to-device timing)
#     - Whether AI Core is starved (PipeUtilization low = NPU waiting on CPU)

set -e
cd "$(dirname "$0")/.."

OUT=${OUT:-./prof_out}
AIC_METRICS=${AIC_METRICS:-PipeUtilization}
mkdir -p "$OUT"

# msprof location: usually shipped with CANN toolkit
MSPROF=${MSPROF:-$(command -v msprof || echo /usr/local/Ascend/ascend-toolkit/latest/tools/profiler/bin/msprof)}
if [ ! -x "$MSPROF" ]; then
  echo "msprof not found. Set MSPROF=/path/to/msprof or add to PATH."
  echo "Typical install path: /usr/local/Ascend/ascend-toolkit/latest/tools/profiler/bin/msprof"
  exit 1
fi

EXTRA=("$@")
if [ ${#EXTRA[@]} -eq 0 ]; then
  EXTRA=(--frames 100 --warmup 10)
fi

# Build the application command. python3 -u disables buffering so msprof
# actually sees the script start/stop on the same timeline.
APP="python3 -u tools/benchmark.py ${EXTRA[*]}"

echo "msprof: $MSPROF"
echo "output: $OUT"
echo "aic metrics: $AIC_METRICS"
echo "app   : $APP"
echo

"$MSPROF" \
  --application="$APP" \
  --output="$OUT" \
  --aicpu=on \
  --task-time=on \
  --aic-metrics="$AIC_METRICS"

echo
echo "=================================================================="
echo "Profile written to $OUT/PROF_*"
echo
echo "Quick reads (no Mind Studio needed):"
echo "  ls $OUT/PROF_*/mindstudio_profiler_output/"
echo "  cat $OUT/PROF_*/mindstudio_profiler_output/op_summary_*.csv | head"
echo "  cat $OUT/PROF_*/mindstudio_profiler_output/task_time_*.csv | head"
echo
echo "If you only see binary files, run:"
echo "  $MSPROF --export=on --output=$OUT"
echo "=================================================================="
