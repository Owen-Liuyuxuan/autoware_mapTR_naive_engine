# BEVFormer Multi-Camera Map Element Prediction System

A complete deep learning system for reconstructing high-definition map elements (lane boundaries and semantic attributes) from multi-camera images.

## Overview

This system implements:
- **Multi-camera feature extraction** using ResNet50 backbone
- **Direct cross-attention decoder** for query-based map element prediction
- **Multi-task learning** for geometry (boundary points) and semantics (subtype, turn direction, speed limit)
- **Hungarian matching** for training with variable number of ground truth elements

## Architecture

```
Multi-Camera Images → Image Backbone (ResNet50) → 2D Features
                                                      ↓
                      Map Element Queries → Direct Cross-Attention
                             ↓                    ↓
                      Reference Points    Camera/Position Embeddings
                             ↓
                   Boundary Points + Semantic Attributes
```

The model uses a **DirectCrossAttentionDecoder** which:
- Uses learnable map element queries (similar to DETR)
- Applies standard multi-head attention to image features
- Adds camera embeddings and 2D positional embeddings
- Iteratively refines reference points through decoder layers

## Installation

### Prerequisites

- Python 3.8+
- PyTorch 1.12+
- CUDA 11.3+ (for GPU training)
- ROS2 Humble (for data extraction)
- Lanelet2 with Python bindings (from parent directory)

### Install Dependencies

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install opencv-python scipy numpy matplotlib tensorboard tqdm
pip install rosbag2-py cv-bridge  # For data extraction
```

## Usage

### 1. Data Extraction

Extract multi-camera images and map ground truth from ROS2 bags:

```bash
python ../extract_bags/multi_camera_map_extractor.py \
    --bag_dir /path/to/rosbag_dir \
    --map_path /path/to/lanelet2_map.osm \
    --sensor_config_dir /path/to/sensor_config \
    --camera_info_dir /path/to/camera_info \
    --output_dir ./data/extracted \
    --bev_range 80.0 \
    --downsample 2
```

This will create:
- `extracted_data.json`: Metadata and frame information
- `images/`: Downsampled camera images

### 2. Training

Train the model:

```bash
python train.py \
    --train_data /path/train/data/extracted/ \
    --val_data /path/val/data/extracted \
    --output_dir ./outputs \
    --epochs 100 \
    --batch_size 4 \
    --lr 1e-4 \
    --num_queries 256 \
    --backbone resnet50 \
    --pretrained
```

Key arguments:
- `--bev_h`, `--bev_w`: BEV grid resolution (default: 200×200)
- `--bev_range`: BEV range in meters (default: 50m)
- `--embed_dim`: Feature dimension (default: 256)
- `--decoder_layers`: Number of decoder layers (default: 6)
- `--weight_geom`: Weight for geometry loss (default: 5.0)

Training outputs:
- `outputs/logs/`: TensorBoard logs
- `outputs/best_checkpoint.pth`: Best model checkpoint
- `outputs/latest_checkpoint.pth`: Latest checkpoint

### 3. Evaluation

Evaluate model and generate visualizations:

```bash
python evaluate.py \
    --data_json /data/test/ \
    --checkpoint ./outputs/best_checkpoint.pth \
    --output_dir ./evaluation_outputs \
    --vis_interval 10 \
    --max_samples 100
```

Metrics computed:
- **Chamfer Distance**: Average distance between predicted and GT boundaries
- **Precision/Recall/F1**: Detection metrics with 2m threshold
- **Semantic Accuracy**: Subtype and turn direction classification accuracy
- **Speed Limit MAE**: Mean absolute error for speed limit prediction

## Project Structure

```
bevformer_map/
├── train.py                 # Training script
├── evaluate.py              # Evaluation script
├── config.py                # Configuration dataclass
├── pygame_visualizer.py     # Interactive visualizer
├── README.md                # This file
├── PYGAME_VISUALIZER_README.md  # Visualizer documentation
│
├── models/
│   ├── image_backbone.py              # ResNet50 feature extractor
│   ├── direct_cross_attention_decoder.py  # Query-based decoder
│   └── bevformer_map_model.py         # Full model
│
├── data/
│   ├── dataset.py           # BEVMapDataset
│   └── transforms.py        # Data augmentation
│
├── losses/
│   ├── hungarian_matcher.py # Bipartite matching
│   └── map_loss.py          # Multi-task loss
│
├── utils/
│   ├── camera_utils.py      # Projection utilities
│   ├── metrics.py           # Evaluation metrics
│   ├── visualization.py     # BEV plotting
│   └── checkpoint_utils.py  # Checkpoint loading utilities
│
├── cuda_ops/                # Custom CUDA kernels (optional)
│   ├── pillar_projection.{py,cu}
│   ├── deformable_sampling.{py,cu}
│   └── README.md
│
├── tools/                   # Development tools
│   ├── debug/               # Debug utilities
│   ├── analysis/            # Analysis scripts
│   ├── visualization/       # Visualization scripts
│   └── README.md            # Tools documentation
│
├── scripts/                 # Shell scripts
│   ├── run_all_debug.sh
│   └── run_tests.sh
│
├── tests/                   # Unit and integration tests
│
├── deployment/              # Export and deployment tools
│   ├── onnx_export.py
│   ├── quantize.py
│   └── tensorrt_engine.py
│
├── profiling/               # Performance profiling
│
├── ros2/                    # ROS2 integration
│   ├── bevformer_ros_node.py
│   └── README.md
│
├── docs/                    # Documentation
│   ├── VISUALIZATION.md
│   ├── DEBUG_TOOLS.md
│   └── QUICK_START.md
│
└── outputs/                 # Training outputs (gitignored)
```

## Key Features

### 1. Flexible Camera Configuration

The system automatically discovers cameras from ROSBag topics:
- Supports variable number of cameras (1-11+)
- Camera dropout augmentation during training for robustness
- Dynamic batching handles varying camera counts

### 2. Direct Cross-Attention Decoder

Uses standard multi-head attention for simplicity and efficiency:
- Learnable camera embeddings distinguish different views
- 2D positional embeddings for spatial awareness
- Reference point refinement through decoder layers
- No dependency on deformable attention CUDA kernels

### 3. Query-Based Prediction

Uses learnable queries (similar to DETR):
- Each query predicts one map element
- Hungarian matching assigns predictions to ground truth
- Handles variable number of map elements naturally

### 4. Multi-Task Learning

Jointly predicts:
- **Geometry**: 40 boundary points (20 left + 20 right)
- **Subtype**: Road type classification (16 classes)
- **Turn Direction**: Straight/left/right (3 classes)
- **Speed Limit**: Continuous value [0, 1]

## Model Performance

Expected performance on validation set (after 100 epochs):
- **Chamfer Distance**: < 2.0m
- **Precision**: > 0.70
- **Recall**: > 0.65
- **Subtype Accuracy**: > 0.80
- **Turn Accuracy**: > 0.85

## Visualization

### Interactive Pygame Viewer

```bash
python pygame_visualizer.py \
    --data_json /path/to/extracted_data.json \
    --checkpoint /path/to/checkpoint.pth
```

Controls: Arrow keys to navigate, Space for auto-play, G/P to toggle views

### Evaluation Visualizations

The evaluation script generates BEV visualizations showing:
- Green: Ground truth boundaries
- Red: Predicted boundaries
- Colored fill: Subtype classification (if enabled)

## Training Tips

1. **Start with pretrained backbone**: Use `--pretrained` for faster convergence
2. **Tune loss weights**: Geometry loss (`--weight_geom=5.0`) is typically most important
3. **Monitor Chamfer distance**: Better indicator than total loss for geometric accuracy
4. **Batch size**: 4-8 works well on 24GB GPU; reduce if OOM

## Common Issues

### Camera Calibration Errors
**Symptom**: Very high Chamfer distance (>10m)  
**Solution**: Verify camera calibration files are correct and camera extrinsics are in the right coordinate frame

### Slow Training
**Symptom**: <1 it/s on GPU  
**Solution**: 
- Reduce image resolution (`--image_h=320 --image_w=640`)
- Reduce BEV grid size (`--bev_h=150 --bev_w=150`)
- Use smaller backbone (`--backbone=resnet50` instead of resnet101)

### No Predictions
**Symptom**: All predictions at (0, 0)  
**Solution**: Check that ground truth data is properly normalized and in ego frame

## Citation

This implementation is inspired by:
- **BEVFormer**: Li et al., "BEVFormer: Learning Bird's-Eye-View Representation from Multi-Camera Images via Spatiotemporal Transformers", ECCV 2022
- **DETR**: Carion et al., "End-to-End Object Detection with Transformers", ECCV 2020

## License

This project follows the same license as the parent Lanelet2 Python API repository.
