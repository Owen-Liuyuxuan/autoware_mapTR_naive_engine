# BEVFormer Training Debug Tools

This directory contains comprehensive debugging tools to diagnose training issues, particularly for coordinate system verification and loss analysis.

## Quick Start

Run all debug tools at once:

```bash
cd bevformer_map
bash run_all_debug.sh [checkpoint_path]
```

This will generate visualizations in `debug_output/` directory.

## Individual Tools

### 1. Single Sample Sanity Check (`debug_single_sample.py`)

**Purpose:** Quick visual check of model predictions on a single sample.

**Usage:**
```bash
python debug_single_sample.py \
    --data_path /path/to/extracted_data.json \
    --sample_idx 0 \
    --checkpoint /path/to/checkpoint.pth \
    --output_dir debug_output
```

**Outputs:**
- `sample_0_bev_comparison.png` - GT vs predicted boundaries in BEV
- `sample_0_bev_reference_points.png` - BEV grid with GT overlay
- `sample_0_camera_*.png` - GT boundaries projected on each camera image

**What to check:**
- Do GT boundaries project correctly onto camera images?
- Are predictions in reasonable locations?
- Is the BEV grid covering the correct range?

### 2. Coordinate System Verification (`debug_coordinates.py`)

**Purpose:** Verify coordinate transformations are correct.

**Usage:**
```bash
python debug_coordinates.py \
    --data_path /path/to/extracted_data.json \
    --sample_idx 0 \
    --output_dir debug_output
```

**Outputs:**
- `coordinate_frames_3d.png` - 3D visualization of camera frames
- `camera_frustums_bev.png` - Camera coverage in BEV with GT map

**What to check:**
- Are cameras positioned around ego vehicle correctly?
- Do camera frustums cover the GT map elements?
- Are forward cameras pointing in +X direction?
- Is BEV grid in [-50, 50] x [-50, 50] meters?

### 3. Model Forward Pass Visualization (`visualize_model_forward.py`)

**Purpose:** Visualize intermediate model outputs.

**Usage:**
```bash
python visualize_model_forward.py \
    --data_path /path/to/extracted_data.json \
    --sample_idx 0 \
    --checkpoint /path/to/checkpoint.pth \
    --output_dir debug_output
```

**Outputs:**
- `sample_0_ref_points_3d.png` - Reference points at different heights

**What to check:**
- Are reference points at correct heights (0, 1, 2, 3m)?
- Do reference points cover the BEV range uniformly?

**Note:** For full attention visualization, use model with `debug=True` flag:
```python
predictions = model(images, camera_intrinsics, camera_extrinsics, debug=True)
# Access: model.debug_outputs
```

### 4. Loss Component Analysis (`analyze_loss_components.py`)

**Purpose:** Understand which loss components dominate and if gradients flow correctly.

**Usage:**
```bash
python analyze_loss_components.py \
    --data_path /path/to/extracted_data.json \
    --checkpoint /path/to/checkpoint.pth \
    --batch_size 4 \
    --num_batches 20 \
    --output_dir debug_output
```

**Outputs:**
- `loss_breakdown.png` - Individual loss components over iterations
- `matcher_stats.png` - Hungarian matcher statistics

**What to check:**
- Which loss component dominates? (geometric should be largest due to 5x weight)
- Is match rate > 80%? (Lower means predictions are far from GT)
- Are gradients flowing to all modules?
- Is geometric loss > 100? (May indicate coordinate misalignment)

## Common Issues and Fixes

### Issue 1: Validation Loss Increasing

**Symptoms:**
- Training loss decreases but validation loss increases
- Even when train/val are the same data

**Likely causes:**
1. Coordinate system mismatch
2. Camera extrinsics inverted
3. BEV grid in wrong frame

**Debug steps:**
1. Run `debug_coordinates.py` - check camera positions
2. Run `debug_single_sample.py` - check if GT projects correctly
3. Check if predictions are in reasonable locations

**Potential fix:** Check camera extrinsics convention in your data pipeline:
```python
# Verify camera_to_ego transform convention
# If already inverted, use directly; otherwise invert
camera_extrinsics_inv = camera_extrinsics  # or torch.inverse(camera_extrinsics)
```

### Issue 2: High Geometric Loss (>100)

**Symptoms:**
- Geometric loss stays very high
- Chamfer distance > 10 meters

**Likely causes:**
1. Coordinate frame mismatch
2. Map elements in wrong frame
3. Predictions not learning spatial structure

**Debug steps:**
1. Run `debug_single_sample.py` - visualize predictions
2. Check if GT boundaries are in ego frame correctly
3. Verify BEV grid range matches data

**Potential fix in `data/dataset.py`:**
```python
# Line 145-156 - Verify transformation
# Ensure ego_pose_inv correctly transforms map to ego frame
```

### Issue 3: Low Match Rate (<50%)

**Symptoms:**
- Hungarian matcher matches < 50% of GT elements
- Predictions are scattered randomly

**Likely causes:**
1. Model not learning meaningful features
2. BEV features not capturing spatial structure
3. Attention not focusing on relevant regions

**Debug steps:**
1. Run `analyze_loss_components.py` - check match rate trend
2. Check if backbone gradients are flowing
3. Verify attention weights (requires debug mode)

**Potential fixes:**
- Reduce learning rate (try 1e-4 instead of 2e-4)
- Add gradient clipping
- Check if backbone is frozen accidentally

### Issue 4: Classification Stuck

**Symptoms:**
- Subtype accuracy = 1.0 (predicting single class)
- Turn direction accuracy stuck

**Likely causes:**
1. Class imbalance in data
2. Classification loss too small compared to geometric
3. Gradients not flowing to classification heads

**Debug steps:**
1. Check class distribution in dataset
2. Run `analyze_loss_components.py` - check loss ratios
3. Verify gradient norms for decoder

**Potential fix in `losses/map_loss.py`:**
```python
# Adjust loss weights (line 24-27)
weight_geom=2.0,      # Reduce from 5.0
weight_subtype=3.0,   # Increase from 2.0
weight_turn=2.0,      # Increase from 1.0
```

## Debug Mode in Model

The model supports a `debug=True` flag to capture intermediate outputs:

```python
model.eval()
with torch.no_grad():
    predictions = model(images, camera_intrinsics, camera_extrinsics, debug=True)
    
# Access debug outputs
debug_outputs = model.debug_outputs
# Keys: 'image_features', 'bev_queries', 'bev_coords', 'bev_features', 'predictions'
```

## Expected Behavior After Fixes

When training on 600 identical train/val samples, you should see:

- **Training loss < 10** within 10 epochs
- **Validation loss ≈ Training loss** (±5%)
- **Chamfer distance < 1m**
- **Classification accuracy > 95%**
- **Match rate > 90%**
- **Predictions visually align with GT** in BEV view

## Workflow

1. **Initial diagnosis:**
   ```bash
   bash run_all_debug.sh outputs/best_checkpoint.pth
   ```

2. **Identify issues** from visualizations

3. **Apply fixes** based on findings

4. **Re-run debug** to verify fixes:
   ```bash
   bash run_all_debug.sh outputs/best_checkpoint.pth
   ```

5. **Re-train** and monitor:
   - Loss should decrease smoothly
   - Validation should track training
   - Chamfer distance should improve

## Tips

- Always run coordinate verification first
- Use untrained model to check coordinate systems (no checkpoint needed)
- Compare trained vs untrained predictions to see if model is learning
- Check multiple samples (different locations) for consistency
- Save debug outputs at different training epochs to track progress

## Contact

For issues or questions about these debug tools, refer to the training debug plan:
`.cursor/plans/training_debug_&_visualization_*.plan.md`

