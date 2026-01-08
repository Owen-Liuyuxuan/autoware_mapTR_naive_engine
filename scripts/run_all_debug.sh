#!/bin/bash
# Run all debugging tools for BEVFormer training diagnosis
#
# Usage: bash run_all_debug.sh [checkpoint_path]

set -e

# Configuration
DATA_PATH="/media/ukenryu/external_ssd/map_extract_learn/extracted_data.json"
SAMPLE_IDX=0
OUTPUT_DIR="debug_output"
CHECKPOINT="${1:-}"

echo "================================================================================"
echo "BEVFormer Training Debug Suite"
echo "================================================================================"
echo ""
echo "Data path: $DATA_PATH"
echo "Sample index: $SAMPLE_IDX"
echo "Output directory: $OUTPUT_DIR"
if [ -n "$CHECKPOINT" ]; then
    echo "Checkpoint: $CHECKPOINT"
else
    echo "Checkpoint: None (using untrained model)"
fi
echo ""

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Change to bevformer_map directory
cd "$(dirname "$0")"

# Set PYTHONPATH
export PYTHONPATH="$(cd .. && pwd):$PYTHONPATH"

echo "================================================================================"
echo "Step 1: Single Sample Sanity Check"
echo "================================================================================"
echo ""
if [ -n "$CHECKPOINT" ]; then
    python3 debug_single_sample.py \
        --data_path "$DATA_PATH" \
        --sample_idx "$SAMPLE_IDX" \
        --output_dir "$OUTPUT_DIR" \
        --checkpoint "$CHECKPOINT"
else
    python3 debug_single_sample.py \
        --data_path "$DATA_PATH" \
        --sample_idx "$SAMPLE_IDX" \
        --output_dir "$OUTPUT_DIR"
fi
echo ""

echo "================================================================================"
echo "Step 2: Coordinate System Verification"
echo "================================================================================"
echo ""
python3 debug_coordinates.py \
    --data_path "$DATA_PATH" \
    --sample_idx "$SAMPLE_IDX" \
    --output_dir "$OUTPUT_DIR"
echo ""

echo "================================================================================"
echo "Step 3: Model Forward Pass Visualization"
echo "================================================================================"
echo ""
if [ -n "$CHECKPOINT" ]; then
    python3 visualize_model_forward.py \
        --data_path "$DATA_PATH" \
        --sample_idx "$SAMPLE_IDX" \
        --output_dir "$OUTPUT_DIR" \
        --checkpoint "$CHECKPOINT"
else
    python3 visualize_model_forward.py \
        --data_path "$DATA_PATH" \
        --sample_idx "$SAMPLE_IDX" \
        --output_dir "$OUTPUT_DIR"
fi
echo ""

echo "================================================================================"
echo "Step 4: Loss Component Analysis"
echo "================================================================================"
echo ""
if [ -n "$CHECKPOINT" ]; then
    python3 analyze_loss_components.py \
        --data_path "$DATA_PATH" \
        --batch_size 4 \
        --num_batches 20 \
        --output_dir "$OUTPUT_DIR" \
        --checkpoint "$CHECKPOINT"
else
    python3 analyze_loss_components.py \
        --data_path "$DATA_PATH" \
        --batch_size 4 \
        --num_batches 20 \
        --output_dir "$OUTPUT_DIR"
fi
echo ""

echo "================================================================================"
echo "Debug Suite Complete!"
echo "================================================================================"
echo ""
echo "Results saved to: $OUTPUT_DIR"
echo ""
echo "Key files to check:"
echo "  1. sample_${SAMPLE_IDX}_bev_comparison.png - GT vs Predictions in BEV"
echo "  2. sample_${SAMPLE_IDX}_camera_*.png - Projected GT on camera images"
echo "  3. coordinate_frames_3d.png - 3D camera frame visualization"
echo "  4. camera_frustums_bev.png - Camera coverage in BEV"
echo "  5. loss_breakdown.png - Individual loss components"
echo "  6. matcher_stats.png - Hungarian matcher statistics"
echo ""
echo "Next steps:"
echo "  1. Check if GT map elements project correctly onto camera images"
echo "  2. Verify camera coordinate frames are positioned correctly"
echo "  3. Identify which loss component dominates"
echo "  4. Check if Hungarian matcher is working (match rate should be >80%)"
echo "  5. Look for coordinate system misalignments"
echo ""
echo "================================================================================"

