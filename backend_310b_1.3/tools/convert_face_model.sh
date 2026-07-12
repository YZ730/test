#!/usr/bin/env bash
# tools/convert_face_model.sh
#
# Convert UltraFace ONNX -> OM with AIPP for the 310B.
#
# Run on the 310B (where ATC is installed):
#     cd backend_310b1.1
#     bash tools/convert_face_model.sh
#
# Or override paths:
#     ONNX_PATH=/tmp/version-RFB-320.onnx \
#     OM_OUTPUT=models/face_detect_ultraface \
#     SOC=Ascend310B1 \
#     bash tools/convert_face_model.sh
#
# Prerequisite: download the ONNX model first. Either of:
#   wget -O models/version-RFB-320.onnx \
#     https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB/raw/master/models/onnx/version-RFB-320.onnx
#
# After this script succeeds you'll have models/face_detect_ultraface.om
# and the Python side (face_detector_npu.py) will pick it up automatically.

set -e
cd "$(dirname "$0")/.."

ONNX_PATH=${ONNX_PATH:-models/version-RFB-320.onnx}
OM_OUTPUT=${OM_OUTPUT:-models/face_detect_ultraface}
AIPP_CFG=${AIPP_CFG:-tools/face_aipp.cfg}
SOC=${SOC:-Ascend310B1}
ATC=${ATC:-atc}

if [ ! -f "$ONNX_PATH" ]; then
    cat <<EOF
ONNX file not found: $ONNX_PATH

Download UltraFace RFB-320 (1 MB) first:

    cd $(pwd)
    wget -O $ONNX_PATH \\
        https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB/raw/master/models/onnx/version-RFB-320.onnx

If the 310B doesn't have internet access, download on the PC and scp it over:

    # PC:
    wget https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB/raw/master/models/onnx/version-RFB-320.onnx
    scp version-RFB-320.onnx user@310B-IP:$(pwd)/models/

EOF
    exit 1
fi

if [ ! -f "$AIPP_CFG" ]; then
    echo "AIPP config not found: $AIPP_CFG"
    exit 1
fi

if ! command -v "$ATC" >/dev/null 2>&1; then
    echo "atc not on PATH. Source the CANN environment first:"
    echo "    source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi

echo "=== Converting $ONNX_PATH -> $OM_OUTPUT.om (SoC=$SOC) ==="
"$ATC" \
    --model="$ONNX_PATH" \
    --framework=5 \
    --output="$OM_OUTPUT" \
    --soc_version="$SOC" \
    --input_format=NCHW \
    --input_shape="input:1,3,240,320" \
    --insert_op_conf="$AIPP_CFG" \
    --log=info

echo
echo "Done. Generated: $OM_OUTPUT.om"
ls -la "$OM_OUTPUT.om" 2>/dev/null || echo "  (file not found — check ATC output above for errors)"

cat <<'EOF'

Next steps:
  1. chown root:root models/*.om   (avoid the ais_bench security check)
  2. Restart app_310b.py and look for:
       expression_recognizer: face detector backend = NPU
  3. Run python3 tools/expression_breakdown.py --face-detector npu
     to confirm the new path is used and how fast it is.
EOF
