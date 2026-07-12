#!/usr/bin/env bash
# tools/check_aipp.sh
#
# Check whether each .om model has AIPP (Ascend Image PreProcessor) configured.
# AIPP is set at model-conversion time via ATC and lets the NPU do
# normalization / colour conversion / resize internally, saving CPU work
# in Python before InferSession.infer() is called.
#
# Usage (on 310B with CANN/ATC installed):
#     cd backend_310b1.1
#     bash tools/check_aipp.sh
#
# Output:
#     For each .om, prints "AIPP FOUND" or "no AIPP" plus the relevant JSON
#     section so you can see input_format / mean_chn / var_reci_chn / etc.

set -e
cd "$(dirname "$0")/.."

ATC=${ATC:-atc}
MODELS=(
  "models/yolo26s-pose.om"
  "models/hand_pose.om"
  "models/lethe_sec_fer2013_resnet18.om"
  "models/face_detect_ultraface.om"
)

echo "=== ATC binary: $(command -v "$ATC" || echo NOT FOUND) ==="
$ATC --version 2>&1 | head -3 || true
echo

for M in "${MODELS[@]}"; do
  echo "=================================================================="
  echo "model: $M"
  echo "=================================================================="
  if [ ! -f "$M" ]; then
    echo "  skip: file does not exist"
    continue
  fi

  TMP=$(mktemp -d)
  JSON="$TMP/$(basename "$M").json"

  # ATC --mode=1 dumps an .om back to a textual JSON description.
  # Flag names vary slightly between CANN versions; if this fails on yours,
  # try `atc --mode=1 --om=$M --output=$TMP/dump` or check `atc --help`.
  if $ATC --mode=1 --om="$M" --json="$JSON" >/dev/null 2>&1; then
    echo "  dumped to $JSON"
  else
    echo "  atc --mode=1 failed; trying alternative form"
    if $ATC --mode=1 --om="$M" --output="$JSON" >/dev/null 2>&1; then
      echo "  dumped to $JSON (alt form)"
    else
      echo "  ! atc dump failed for $M; check atc --help on this CANN version"
      rm -rf "$TMP"
      continue
    fi
  fi

  # AIPP markers in dumped JSON:
  #   "aipp_op"   - per-input AIPP description
  #   "input_format" with values like YUV420SP_U8 / RGB888_U8 etc. inside aipp
  #   "mean_chn_0", "var_reci_chn_0" - normalization params
  if grep -qiE 'aipp_op|aipp_mode|input_format.*YUV|input_format.*RGB888|mean_chn_0|var_reci_chn' "$JSON"; then
    echo "  >>> AIPP FOUND <<<"
    echo "  --- relevant lines ---"
    grep -niE 'aipp_op|aipp_mode|input_format|mean_chn_0|var_reci_chn|src_image_size_w|src_image_size_h|crop' "$JSON" \
        | head -30 || true
  else
    echo "  no AIPP — preprocessing must be done on CPU in Python"
    echo "  (look at preprocess_image() in camera.py: letterbox + /255 + BGR->RGB)"
  fi

  rm -rf "$TMP"
  echo
done

cat <<'NOTE'
=================================================================
What to do next
=================================================================
If AIPP is NOT present and the benchmark shows CPU stages dominate:

  1) Re-export the model with AIPP. Example (yolo pose 640x640 BGR input):

     atc --model=yolo26s-pose.onnx \
         --framework=5 \
         --output=models/yolo26s-pose_aipp \
         --soc_version=Ascend310B1 \
         --insert_op_conf=tools/aipp_yolo.cfg

     where aipp_yolo.cfg contains something like:
       aipp_op {
           aipp_mode: static
           input_format: YUV420SP_U8
           src_image_size_w: 640
           src_image_size_h: 640
           crop: false
           csc_switch: true
           rbuv_swap_switch: false
           matrix_r0c0: 256
           matrix_r0c1: 0
           matrix_r0c2: 359
           # ... full BT.601 matrix ...
           mean_chn_0: 0
           mean_chn_1: 0
           mean_chn_2: 0
           var_reci_chn_0: 0.0039215686  # 1/255
           var_reci_chn_1: 0.0039215686
           var_reci_chn_2: 0.0039215686
       }

  2) Skip the Python /255 + transpose + BGR2RGB once AIPP handles it.

DVPP (image decode / resize hardware) is a separate runtime API. It only
helps if you currently decode JPEG bytes. This pipeline reads frames
straight from cv2.VideoCapture, so DVPP on the input side is not relevant.
DVPP CAN help on the OUTPUT side (JPEG encode for MJPEG streaming) if
you have many simultaneous viewers, but that's a bigger refactor.
NOTE
