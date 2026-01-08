#!/bin/bash
# Quick visualization examples for BEVFormer Map Dataset

# ============================================================
# EXTRACTED DATASET VISUALIZATIONS
# ============================================================

echo "🎨 Extracted Dataset Visualizations"
echo "=================================="

# 1. View a specific frame
echo "1️⃣  Viewing frame 0..."
python bevformer_map/visualize_extracted_dataset.py \
    --data_json path/to/extracted_data.json \
    --frame 0

# 2. Create dataset overview
echo "2️⃣  Creating dataset overview..."
python bevformer_map/visualize_extracted_dataset.py \
    --data_json path/to/extracted_data.json \
    --overview \
    --output_dir viz_output/

# 3. Generate statistics report
echo "3️⃣  Generating statistics..."
python bevformer_map/visualize_extracted_dataset.py \
    --data_json path/to/extracted_data.json \
    --stats \
    --output_dir viz_output/

# 4. Export animation frames
echo "4️⃣  Exporting animation frames..."
python bevformer_map/visualize_extracted_dataset.py \
    --data_json path/to/extracted_data.json \
    --animation \
    --max_frames 50 \
    --output_dir viz_output/animation/

# Create video from frames (requires ffmpeg)
# cd viz_output/animation/animation_frames/
# ffmpeg -framerate 10 -i frame_%04d.png -c:v libx264 -pix_fmt yuv420p dataset_video.mp4


# ============================================================
# INDEXED DATASET VISUALIZATIONS
# ============================================================

echo ""
echo "📊 Indexed Dataset Visualizations"
echo "================================="

# 5. View sample in validation mode (no augmentation)
echo "5️⃣  Viewing sample 0 (validation mode)..."
python bevformer_map/visualize_indexed_dataset.py \
    --data_json path/to/extracted_data.json \
    --sample 0 \
    --output_dir viz_output/

# 6. View sample in training mode (with augmentation)
echo "6️⃣  Viewing sample 0 (training mode with augmentation)..."
python bevformer_map/visualize_indexed_dataset.py \
    --data_json path/to/extracted_data.json \
    --sample 0 \
    --training \
    --output_dir viz_output/

# 7. Visualize training batch
echo "7️⃣  Visualizing training batch..."
python bevformer_map/visualize_indexed_dataset.py \
    --data_json path/to/extracted_data.json \
    --batch \
    --batch_size 4 \
    --training \
    --output_dir viz_output/

# 8. Compare multiple samples
echo "8️⃣  Comparing multiple samples..."
for i in 0 5 10 15 20; do
    python bevformer_map/visualize_indexed_dataset.py \
        --data_json path/to/extracted_data.json \
        --sample $i \
        --training \
        --output_dir viz_output/samples/
done


# ============================================================
# QUICK VERIFICATION
# ============================================================

echo ""
echo "✅ Quick Verification Commands"
echo "=============================="

# Quick check after data extraction
echo "After extraction: Quick check"
python bevformer_map/visualize_extracted_dataset.py \
    --data_json path/to/extracted_data.json \
    --frame 0 \
    --overview

# Quick check before training
echo "Before training: Verify preprocessing"
python bevformer_map/visualize_indexed_dataset.py \
    --data_json path/to/extracted_data.json \
    --sample 0 \
    --batch \
    --training


# ============================================================
# TIPS
# ============================================================

echo ""
echo "💡 Tips:"
echo "  • Use --output_dir to save all visualizations"
echo "  • Add --training flag to see augmentation effects"
echo "  • Check --help for all options"
echo "  • View VISUALIZATION_README.md for detailed documentation"
echo ""
echo "📚 Documentation:"
echo "  • bevformer_map/VISUALIZATION_README.md - Full guide"
echo "  • Use --help flag on any script for options"
echo ""
echo "Done! Check viz_output/ for saved visualizations."

