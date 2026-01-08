# BEVFormer Visualization Tools

This document covers all visualization tools available in the bevformer_map package.

## Overview

The package provides several visualization tools for different use cases:

| Tool | Purpose | Location |
|------|---------|----------|
| `pygame_visualizer.py` | Interactive dataset exploration with model inference | Root directory |
| `ros2/bevformer_ros_node.py` | Real-time inference with RViz markers | `ros2/` |
| `visualize_extracted_dataset.py` | View raw extracted data from ROSBags | `tools/visualization/` |
| `visualize_indexed_dataset.py` | View preprocessed PyTorch datasets | `tools/visualization/` |

---

## Quick Start

### 1. Pygame Interactive Viewer

**Best for**: Dataset exploration, model debugging, presentations

```bash
python pygame_visualizer.py \
    --data_json /path/to/extracted_data.json \
    --checkpoint /path/to/checkpoint.pth
```

**Controls**: Arrow keys to navigate, Space for auto-play, G/P to toggle views

For full documentation, see `PYGAME_VISUALIZER_README.md`.

### 2. ROS2 Real-time Node

**Best for**: Live vehicle operation, Autoware integration, RViz visualization

```bash
ros2 launch bevformer_map bevformer_viz.launch.py \
    model_checkpoint:=/path/to/checkpoint.pth \
    camera_config_dir:=/path/to/autoware/configs
```

**Visualization**: Open RViz2, add MarkerArray display, topic: `/bevformer/map_markers`

For full documentation, see `ros2/README.md`.

### 3. Dataset Visualization Tools

```bash
# View extracted dataset
python tools/visualization/visualize_extracted_dataset.py \
    --data_json path/to/extracted_data.json \
    --frame 0

# View indexed PyTorch dataset
python tools/visualization/visualize_indexed_dataset.py \
    --data_json path/to/extracted_data.json \
    --sample 0
```

---

## Installation

```bash
# Common dependencies
pip install torch torchvision numpy opencv-python scipy pyyaml matplotlib

# For Pygame viewer
pip install pygame

# For ROS2 node (ROS2 Humble required)
sudo apt install ros-humble-cv-bridge ros-humble-message-filters \
                 ros-humble-visualization-msgs ros-humble-diagnostic-msgs
```

---

## Detailed Tool Documentation

### Pygame Visualizer (`pygame_visualizer.py`)

Interactive visualization with model inference support.

**Features:**
- Multi-camera image display
- Real-time model inference
- BEV ground truth vs predictions comparison
- Zoom, pan, toggle controls
- Screenshot capability

**Usage:**
```bash
# Ground truth only (no model needed)
python pygame_visualizer.py \
    --data_json /path/to/extracted_data.json

# With model inference
python pygame_visualizer.py \
    --data_json /path/to/extracted_data.json \
    --checkpoint /path/to/checkpoint.pth
```

### Extracted Dataset Visualizer

View raw extracted data from ROSBags after extraction.

**Shows:**
- Multi-camera images as captured
- Raw map elements in map frame
- Ego vehicle trajectory
- Dataset statistics and distribution

**Usage:**
```bash
# Single frame
python tools/visualization/visualize_extracted_dataset.py \
    --data_json data.json --frame 0

# Dataset overview grid
python tools/visualization/visualize_extracted_dataset.py \
    --data_json data.json --overview

# Statistics report
python tools/visualization/visualize_extracted_dataset.py \
    --data_json data.json --stats

# Export animation frames
python tools/visualization/visualize_extracted_dataset.py \
    --data_json data.json --animation --output_dir frames/
```

### Indexed Dataset Visualizer

View preprocessed PyTorch datasets ready for training.

**Shows:**
- Preprocessed and normalized images
- Map elements transformed to ego frame
- Data augmentation effects (in training mode)
- Tensor shapes and data types

**Usage:**
```bash
# Validation mode (no augmentation)
python tools/visualization/visualize_indexed_dataset.py \
    --data_json data.json --sample 0

# Training mode (with augmentation)
python tools/visualization/visualize_indexed_dataset.py \
    --data_json data.json --sample 0 --training

# Visualize a training batch
python tools/visualization/visualize_indexed_dataset.py \
    --data_json data.json --batch --batch_size 4
```

---

## Color Scheme for Map Elements

| Color | Lanelet Type |
|-------|-------------|
| Gray | Road (standard) |
| Blue | Highway |
| Yellow | Bus lane |
| Cyan | Bicycle lane |
| Orange | Emergency lane |
| Green | Play street |
| Pink | Exit |

---

## Troubleshooting

### "Model checkpoint not found"
Verify path: `ls -lh /path/to/checkpoint.pth`

### "Camera config directory not found"
Check structure: `tree /path/to/camera_config_dir`

### "CUDA out of memory"
Add `--no_cuda` flag or close other GPU applications

### "No synchronized messages" (ROS2)
Check cameras are publishing: `ros2 topic hz /sensing/camera/camera0/image_raw/compressed`

### No map elements visible
Check `map_elements` field in JSON is populated

### Colors all same in BEV
Verify `subtype` field in map elements has correct values

---

## File Paths You Need

1. **Dataset JSON**: Output from `multi_camera_map_extractor.py`
2. **Model Checkpoint**: Trained model from `train.py`
3. **Camera Config** (ROS2 only): Autoware sensor calibration directory

---

## Related Documentation

- `PYGAME_VISUALIZER_README.md` - Full pygame viewer documentation
- `ros2/README.md` - ROS2 integration documentation
- `tools/README.md` - All development tools

