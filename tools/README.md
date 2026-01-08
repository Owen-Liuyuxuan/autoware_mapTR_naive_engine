# BEVFormer Tools Directory

This directory contains various tools for debugging, analysis, and visualization of the BEVFormer map reconstruction system.

## Directory Structure

```
tools/
├── debug/              # Debugging scripts for diagnosing issues
├── analysis/           # Analysis scripts for metrics and statistics  
└── visualization/      # Visualization scripts for data and results
```

## Usage

All scripts can be run from the `bevformer_map` root directory:

```bash
cd /path/to/bevformer_map

# Run a debug script
python tools/debug/debug_single_sample.py --checkpoint outputs/checkpoint.pth --data_path data.json

# Run an analysis script
python tools/analysis/check_model_init.py

# Run a visualization script
python tools/visualization/visualize_model_forward.py --checkpoint outputs/checkpoint.pth
```

## Scripts Overview

### Debug Scripts (`tools/debug/`)

- **`debug_single_sample.py`** - Debug and visualize predictions for a single sample
- **`debug_projection.py`** - Analyze camera projection and validity masks
- **`debug_sca_simple.py`** - Capture and analyze spatial cross-attention internals
- **`debug_sca_deep.py`** - Deep diagnostic of SCA forward pass (advanced)
- **`debug_sca_internals.py`** - Internal tensor analysis for SCA
- **`debug_coordinates.py`** - Debug coordinate transformations

### Analysis Scripts (`tools/analysis/`)

- **`check_model_init.py`** - Check model activations at random initialization
- **`analyze_gradient_flow.py`** - Analyze gradients and activations during training
- **`analyze_bev_features.py`** - Numerical analysis of BEV features (sparsity, distribution)
- **`analyze_loss_components.py`** - Break down loss components over time
- **`analyze_gradient_contributions.py`** - Analyze gradient contributions by component
- **`monitor_optimization.py`** - Monitor optimization progress during training

### Visualization Scripts (`tools/visualization/`)

- **`visualize_extracted_dataset.py`** - Visualize raw extracted data from ROSBags
- **`visualize_indexed_dataset.py`** - Visualize indexed PyTorch dataset samples
- **`visualize_model_forward.py`** - Visualize model's forward pass and intermediate outputs

## Common Workflow Examples

### 1. Debug Training Issues

```bash
# Check if model initialization is healthy
python tools/analysis/check_model_init.py

# Analyze gradient flow
python tools/analysis/analyze_gradient_flow.py \
    --checkpoint outputs/checkpoint.pth \
    --data_path /path/to/data.json

# Check BEV feature quality
python tools/analysis/analyze_bev_features.py \
    --checkpoint outputs/checkpoint.pth \
    --data_path /path/to/data.json
```

### 2. Debug Predictions

```bash
# Visualize single sample prediction
python tools/debug/debug_single_sample.py \
    --checkpoint outputs/checkpoint.pth \
    --data_path /path/to/data.json \
    --sample_idx 0 \
    --output_dir debug_outputs

# Check projection validity
python tools/debug/debug_projection.py \
    --checkpoint outputs/checkpoint.pth \
    --data_path /path/to/data.json
```

### 3. Visualize Data and Model

```bash
# Visualize extracted dataset
python tools/visualization/visualize_extracted_dataset.py \
    --data_json /path/to/extracted_data.json \
    --num_samples 5

# Visualize model forward pass
python tools/visualization/visualize_model_forward.py \
    --checkpoint outputs/checkpoint.pth \
    --data_path /path/to/data.json \
    --sample_idx 0
```

## Key Diagnostic Checks

### After Training First Epoch

1. **Check activations are reasonable:**
   ```bash
   python tools/analysis/check_model_init.py
   # Expect: all activations < 1000
   ```

2. **Check BEV features have diversity:**
   ```bash
   python tools/analysis/analyze_bev_features.py --checkpoint outputs/checkpoint_epoch_1.pth --data_path data.json
   # Expect: spatial std > 0.1, not all identical
   ```

3. **Check projection validity:**
   ```bash
   python tools/debug/debug_sca_simple.py --checkpoint outputs/checkpoint_epoch_1.pth --data_path data.json
   # Expect: percent_valid > 10%
   ```

### When Loss is Not Decreasing

1. **Check gradient flow:**
   ```bash
   python tools/analysis/analyze_gradient_flow.py --checkpoint outputs/checkpoint.pth --data_path data.json
   # Look for: NaN, Inf, exploding gradients, vanishing gradients
   ```

2. **Monitor loss components:**
   ```bash
   python tools/analysis/analyze_loss_components.py --checkpoint outputs/checkpoint.pth --data_path data.json
   # Identify which loss component is problematic
   ```

### When Predictions are Bad

1. **Visualize predictions:**
   ```bash
   python tools/debug/debug_single_sample.py --checkpoint outputs/checkpoint.pth --data_path data.json
   # Visually inspect predictions vs ground truth
   ```

2. **Check model forward pass:**
   ```bash
   python tools/visualization/visualize_model_forward.py --checkpoint outputs/checkpoint.pth --data_path data.json
   # See intermediate features and attention
   ```

## Adding New Tools

When adding a new tool script:

1. Place it in the appropriate subdirectory (`debug/`, `analysis/`, or `visualization/`)
2. Use direct imports (scripts must be run from `bevformer_map/` directory):
   ```python
   #!/usr/bin/env python3
   """
   Your script description
   """
   
   # Direct imports - run from bevformer_map/ directory
   from models.bevformer_map_model import build_bevformer_map_predictor
   from data.dataset import BEVMapDataset
   from losses.map_loss import MapReconstructionLoss
   ```
3. Document it in this README

## Notes

- **All scripts must be run from the `bevformer_map/` root directory**
- Scripts use `argparse` for command-line arguments
- Most scripts support `--help` to see available options
- Output files are typically saved to `debug_outputs/` or specified output directories

