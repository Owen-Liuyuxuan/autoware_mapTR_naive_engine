# BEVFormer Interactive Pygame Visualizer

Interactive visualization tool for exploring BEVFormer datasets and model predictions in real-time.

## Overview

This tool provides an interactive pygame-based interface for:
- Browsing extracted multi-camera datasets
- Running real-time BEVFormer inference
- Comparing ground truth and predictions
- Interactive BEV map exploration with zoom/pan
- Performance monitoring (FPS, inference time)

## Features

### Dataset Exploration
- Load datasets from `extracted_data.json`
- Browse frames with keyboard navigation
- View multi-camera images in grid layout
- Toggle individual camera visibility

### Model Inference
- Load trained model checkpoints (.pth)
- Real-time inference with CUDA acceleration
- Side-by-side ground truth vs prediction comparison
- Color-coded map elements by subtype

### Interactive Controls
- **Navigation**: Arrow keys, page up/down
- **Auto-play**: Space bar for automatic frame advancement
- **View toggles**: G (ground truth), P (predictions), 1-8 (cameras)
- **BEV controls**: Zoom (+/-), pan (mouse drag), reset (R)
- **Utilities**: Screenshot (S), quit (Q/Escape)

### Visualization
- Bird's-eye-view map rendering
- Lane boundaries and centerlines
- Color-coded by lanelet type
- Grid overlay with metric scale
- Ego vehicle indicator

## Installation

### Prerequisites

```bash
pip install pygame torch torchvision numpy opencv-python
```

### Verify Installation

```bash
python3 -c "import pygame; print('Pygame version:', pygame.version.ver)"
```

## Usage

### Basic Usage (Ground Truth Only)

```bash
python bevformer_map/pygame_visualizer.py \
    --data_json /path/to/extracted_data.json
```

### With Model Inference

```bash
python bevformer_map/pygame_visualizer.py \
    --data_json /media/ukenryu/external_ssd/map_extract_learn/extracted_data.json \
    --checkpoint outputs/exp1/checkpoint_epoch_50.pth \
    --bev_range 80.0
```

### Full Options

```bash
python bevformer_map/pygame_visualizer.py \
    --data_json /path/to/extracted_data.json \
    --checkpoint /path/to/model.pth \
    --bev_range 80.0 \
    --window_width 1920 \
    --window_height 1080 \
    --no_cuda  # Use CPU instead of CUDA
```

## Interface Layout

```
┌──────────────────────────────────────────────────────────────┐
│  Camera 0    │  Camera 1    │  Camera 2    │   Controls     │
│  (320×180)   │  (320×180)   │  (320×180)   │   Help Text    │
├──────────────┼──────────────┼──────────────┤                 │
│  Camera 3    │  Camera 4    │  Camera 5    │                 │
│  (320×180)   │  (320×180)   │  (320×180)   │                 │
├──────────────────────────────┬─────────────────────────────┤
│                               │                              │
│   BEV Ground Truth            │   BEV Prediction             │
│   (600×600)                   │   (600×600)                  │
│                               │                              │
│   - Lane boundaries           │   - Predicted lanes          │
│   - Color by subtype          │   - Color by confidence      │
│   - Grid overlay              │   - Same coordinate system   │
│                               │                              │
└───────────────────────────────┴──────────────────────────────┘
│ Status: Frame X/Y | FPS: XX | Inference: XXms | Zoom: X.Xx  │
└──────────────────────────────────────────────────────────────┘
```

## Keyboard Controls

### Navigation
| Key | Action |
|-----|--------|
| ← → | Previous / Next frame |
| PgUp / PgDn | Skip 10 frames backward / forward |
| Space | Toggle auto-play mode |

### View Toggles
| Key | Action |
|-----|--------|
| G | Toggle ground truth visibility |
| P | Toggle predictions visibility |
| 1-8 | Toggle individual camera visibility |

### BEV Controls
| Key | Action |
|-----|--------|
| + / = | Zoom in |
| - | Zoom out |
| Mouse Drag | Pan BEV view |
| Mouse Scroll | Zoom BEV view |
| R | Reset zoom and pan to default |

### Utilities
| Key | Action |
|-----|--------|
| S | Save screenshot to `screenshots/` directory |
| Q / Escape | Quit application |

## Color Scheme

Map elements are color-coded by lanelet subtype:

| Subtype | Color | Description |
|---------|-------|-------------|
| Road | Gray | Standard road |
| Highway | Royal Blue | Highway/expressway |
| Bicycle Lane | Turquoise | Dedicated bicycle path |
| Emergency Lane | Orange | Emergency vehicle lane |
| Bus Lane | Gold | Bus-only lane |
| Crosswalk | Khaki | Pedestrian crossing |
| Exit | Hot Pink | Highway exit |
| Walkway | Light Green | Pedestrian walkway |

## Display Information

### Status Bar

The bottom status bar shows:
- **Frame**: Current frame number and total
- **FPS**: Rendering frame rate
- **Inference**: Model inference time in milliseconds
- **Auto-play indicator**: Shows when auto-play is active
- **Zoom level**: Current BEV zoom factor

### Performance Metrics

- **FPS**: Target 30 FPS for smooth rendering
- **Inference**: Typically 30-50ms with CUDA (varies by GPU)
- **Frame navigation**: Immediate response

## Features in Detail

### Auto-Play Mode

Press **Space** to enable automatic frame advancement:
- Frames advance at display FPS (30 FPS)
- Model inference runs for each frame
- Useful for reviewing dataset sequences
- Press Space again to pause

### Camera Grid

- Displays up to 8 cameras in 3×3 grid
- Each camera shows:
  - Downsampled image (320×180)
  - Camera label (top-left corner)
  - Border highlighting
- Toggle individual cameras with keys 1-8
- Useful for debugging camera-specific issues

### BEV Visualization

**Ground Truth (Left Panel)**:
- Shows annotated map elements from dataset
- Lane boundaries as polylines
- Color-coded by subtype
- Includes all valid map elements

**Prediction (Right Panel)**:
- Shows model predictions
- Filtered by confidence threshold
- Same color scheme as ground truth
- Allows direct comparison

**Common Features**:
- Metric grid (10m spacing)
- Ego vehicle indicator (red rectangle)
- Interactive zoom and pan
- Coordinate system: X-forward, Y-left

### Screenshot Capture

Press **S** to save current view:
- Saved to `screenshots/` directory
- Filename: `bevformer_frame_XXXXXX.png`
- Captures entire window
- Useful for documentation and presentations

## Troubleshooting

### Issue: "Failed to initialize pygame"

**Solution**: Install pygame properly
```bash
pip install --upgrade pygame
```

### Issue: "CUDA out of memory"

**Solutions**:
1. Use CPU mode: `--no_cuda`
2. Close other GPU-intensive applications
3. Reduce BEV range: `--bev_range 50.0`

### Issue: "Model checkpoint not found"

**Solution**: Verify checkpoint path
```bash
ls -lh /path/to/checkpoint.pth
```

### Issue: "Slow rendering"

**Causes & Solutions**:
- **Low FPS**: Reduce window size with `--window_width 1280 --window_height 720`
- **Slow inference**: Enable CUDA or lower BEV range
- **Many cameras**: Toggle off unused cameras (keys 1-8)

### Issue: "BEV map looks wrong"

**Checks**:
- Verify `bev_range` matches model training config
- Check coordinate system orientation
- Ensure ground truth data is valid
- Try zooming in/out (may be scale issue)

### Issue: "No predictions visible"

**Causes**:
- Predictions toggle off (press P)
- Low confidence (all filtered out)
- Model not loaded (missing checkpoint)
- Invalid model output

## Examples

### Example 1: Quick Dataset Review

```bash
# View ground truth only, no model
python pygame_visualizer.py \
    --data_json dataset/extracted_data.json
```

### Example 2: Model Evaluation

```bash
# Compare predictions with ground truth
python pygame_visualizer.py \
    --data_json dataset/extracted_data.json \
    --checkpoint models/best_model.pth
```

### Example 3: Performance Testing

```bash
# Monitor inference speed on different hardware
python pygame_visualizer.py \
    --data_json dataset/extracted_data.json \
    --checkpoint models/optimized_model.pth \
    --no_cuda  # Test CPU performance
```

### Example 4: Presentation Mode

```bash
# Large window for demonstrations
python pygame_visualizer.py \
    --data_json dataset/extracted_data.json \
    --checkpoint models/final_model.pth \
    --window_width 2560 \
    --window_height 1440
```

## Tips & Best Practices

### Dataset Exploration

1. **Start without model** to understand ground truth
2. **Use auto-play** to get overview of sequences
3. **Toggle cameras** to focus on specific views
4. **Zoom in** on BEV to see detail

### Model Debugging

1. **Compare GT and predictions** side-by-side
2. **Look for systematic errors** (e.g., offset, rotation)
3. **Check confidence patterns** (filtered predictions)
4. **Save screenshots** of interesting cases

### Performance Optimization

1. **Enable CUDA** for faster inference
2. **Close unused cameras** to reduce rendering load
3. **Lower window resolution** if FPS drops
4. **Use appropriate BEV range** (don't make it larger than needed)

### Workflow Integration

1. **Quick validation**: After training, visualize predictions
2. **Error analysis**: Find failure cases for further training
3. **Demo preparation**: Save screenshots and note frame numbers
4. **Dataset quality**: Check ground truth annotations

## Advanced Usage

### Custom Modifications

Edit `pygame_visualizer.py` to customize:

**Change colors**:
```python
SUBTYPE_COLORS = {
    0: (255, 0, 0),  # Custom red for roads
    # ...
}
```

**Adjust layout**:
```python
self.camera_grid_size = (640, 360)  # Larger cameras
self.bev_size = 800  # Larger BEV view
```

**Add overlays**:
```python
def _render_custom_overlay(self):
    # Draw custom information
    pass
```

### Integration with Training

Use visualizer in training loop:

```python
from pygame_visualizer import PygameInteractiveBEVViewer

# After each epoch
viewer = PygameInteractiveBEVViewer(
    data_json_path='val_dataset.json',
    checkpoint_path=f'checkpoint_epoch_{epoch}.pth'
)
# Review validation results
```

## Comparison with ROS2 Node

| Feature | Pygame Visualizer | ROS2 Node |
|---------|-------------------|-----------|
| Use case | Offline dataset exploration | Real-time vehicle operation |
| Input | JSON dataset | Live camera topics |
| Inference | On-demand | Continuous |
| Visualization | Interactive GUI | RViz markers |
| Performance | 30 FPS rendering | 10Hz inference |
| Dependencies | Pygame | ROS2 Humble |

## References

- Main BEVFormer README: `../README.md`
- ROS2 Integration: `ros2/README.md`
- Training Guide: `../TRAINING.md`
- Dataset Format: `extract_bags/README.md`

## Support

For issues:
1. Check this troubleshooting section
2. Verify dataset and checkpoint are valid
3. Test with smaller `bev_range` or `--no_cuda`
4. Compare with ROS2 node results

