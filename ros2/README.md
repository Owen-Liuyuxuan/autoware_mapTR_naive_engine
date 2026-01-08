# BEVFormer ROS2 Visualization

ROS2 integration for real-time BEVFormer map reconstruction and visualization.

## Overview

This package provides a ROS2 node that subscribes to multi-camera image topics, runs BEVFormer inference, and publishes map element markers for visualization in RViz.

## Features

- **Multi-camera synchronization** - Synchronized subscription to multiple camera topics with 100ms tolerance
- **Real-time inference** - CUDA-accelerated BEVFormer inference at 10Hz
- **RViz visualization** - Publishes `MarkerArray` messages for map boundaries
- **Performance monitoring** - Publishes inference timing and diagnostics
- **Configurable** - Extensive parameters for customization

## Architecture

```
Camera Topics (/sensing/camera/*/image_raw/compressed)
    ↓
ApproximateTimeSynchronizer (100ms tolerance)
    ↓
Image Preprocessing & Tensor Conversion
    ↓
BEVFormer Inference (CUDA)
    ↓
Marker Generation
    ↓
MarkerArray Publisher (/bevformer/map_markers)
```

## Installation

### Prerequisites

- ROS2 Humble
- CUDA-capable GPU (optional but recommended)
- PyTorch with CUDA support
- Python 3.10+

### Dependencies

```bash
# ROS2 packages
sudo apt install ros-humble-visualization-msgs ros-humble-diagnostic-msgs \
                 ros-humble-message-filters ros-humble-cv-bridge

# Python packages
pip install torch torchvision pygame pyyaml scipy opencv-python
```

### Build

If using colcon workspace:

```bash
cd ~/your_ros2_ws/src
ln -s /path/to/bevformer_map .
cd ~/your_ros2_ws
colcon build --packages-select bevformer_map
source install/setup.bash
```

Or run directly from the source directory (see Usage below).

## Configuration

### Parameters

Edit `ros2/config/bevformer_viz.yaml` or pass as launch arguments:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model_checkpoint_path` | string | **required** | Path to .pth checkpoint file |
| `camera_config_dir` | string | **required** | Path to Autoware sensor configs |
| `camera_names` | list | 8 cameras | List of active camera names |
| `inference_rate` | float | 10.0 | Target inference rate (Hz) |
| `marker_lifetime` | float | 0.2 | Marker lifetime (seconds) |
| `confidence_threshold` | float | 0.3 | Prediction confidence threshold |
| `bev_range` | float | 80.0 | BEV range in meters |
| `enable_cuda` | bool | true | Use CUDA acceleration |
| `frame_id` | string | "base_link" | TF frame for markers |
| `show_labels` | bool | false | Show text labels on markers |

### Camera Configuration

The node loads camera calibrations from Autoware's sensor configuration directory:

```
camera_config_dir/
├── sensors_calibration.yaml         # Sensor kit transform
├── sensor_kit_calibration.yaml      # Camera extrinsics
└── tier4-c2/
    ├── camera0_info.yaml            # Camera intrinsics
    ├── camera2_info.yaml
    └── ...
```

## Usage

### Method 1: Direct Execution

```bash
# Navigate to bevformer_map directory
cd /path/to/bevformer_map

# Run the node
python3 ros2/bevformer_ros_node.py \
    --ros-args \
    -p model_checkpoint_path:=/path/to/checkpoint.pth \
    -p camera_config_dir:=/path/to/autoware/configs/1/aip_xx1_gen2 \
    -p camera_names:='["camera0", "camera2", "camera3", "camera4", "camera5", "camera6", "camera9", "camera10"]'
```

### Method 2: Launch File

```bash
ros2 launch bevformer_map bevformer_viz.launch.py \
    model_checkpoint:=/path/to/checkpoint.pth \
    camera_config_dir:=/path/to/autoware/configs/1/aip_xx1_gen2
```

### Method 3: With ROSBag Replay

```bash
# Terminal 1: Start the node
ros2 launch bevformer_map bevformer_viz.launch.py \
    model_checkpoint:=checkpoints/best_model.pth \
    camera_config_dir:=/home/user/autoware/configs

# Terminal 2: Play rosbag
ros2 bag play /path/to/rosbag.db3

# Terminal 3: Visualize in RViz
rviz2 -d bevformer_viz.rviz
```

## Visualization in RViz

### Setup

1. Add **MarkerArray** display
2. Set topic to `/bevformer/map_markers`
3. Set fixed frame to `base_link` (or your configured `frame_id`)

### RViz Configuration

Example `.rviz` config:

```yaml
Displays:
  - Class: rviz_default_plugins/MarkerArray
    Name: BEVFormer Map
    Topic:
      Depth: 5
      History Policy: Keep Last
      Reliability Policy: Best Effort
      Value: /bevformer/map_markers
    Value: true
```

### Marker Types

- **Namespace: `map_boundaries`** - Left and right lane boundaries (LINE_STRIP)
- **Namespace: `map_centerlines`** - Center lines (LINE_STRIP, thinner)
- **Namespace: `map_labels`** - Text labels (TEXT_VIEW_FACING, if enabled)

### Color Coding

Markers are color-coded by lanelet subtype:

| Subtype | Color |
|---------|-------|
| Road | Gray |
| Highway | Royal Blue |
| Bicycle Lane | Turquoise |
| Emergency Lane | Orange |
| Bus Lane | Gold |
| Crosswalk | Khaki |
| Exit | Hot Pink |

## Topics

### Subscribed

- `/sensing/camera/{camera0..N}/image_raw/compressed` (sensor_msgs/CompressedImage)
  - Multi-camera synchronized input

### Published

- `/bevformer/map_markers` (visualization_msgs/MarkerArray)
  - Map element visualization markers

- `/bevformer/inference_time` (std_msgs/Float32)
  - Inference time in milliseconds

- `/bevformer/diagnostics` (diagnostic_msgs/DiagnosticArray)
  - System diagnostics (FPS, timing, status)

## Performance

### Expected Performance

- **Inference time**: 30-50ms per frame (NVIDIA RTX 3080)
- **Throughput**: 10-20 FPS
- **Latency**: ~150ms end-to-end (camera → markers)

### Optimization Tips

1. **Enable CUDA**: Set `enable_cuda: true`
2. **Adjust inference rate**: Lower `inference_rate` for slower hardware
3. **Disable labels**: Set `show_labels: false` to reduce overhead
4. **Increase marker lifetime**: Larger `marker_lifetime` reduces updates
5. **Filter predictions**: Higher `confidence_threshold` shows fewer markers

### Monitoring

Check diagnostics:

```bash
ros2 topic echo /bevformer/diagnostics
```

Monitor inference time:

```bash
ros2 topic echo /bevformer/inference_time
```

## Troubleshooting

### Issue: "Model checkpoint not found"

**Solution**: Verify the checkpoint path exists:
```bash
ls -lh /path/to/checkpoint.pth
```

### Issue: "Camera calibration files not found"

**Solution**: Ensure sensor config directory structure:
```bash
tree /path/to/camera_config_dir
```

### Issue: "No synchronized camera messages"

**Causes**:
- Cameras not publishing
- Time synchronization issues
- Topic name mismatch

**Debug**:
```bash
# Check camera topics
ros2 topic list | grep camera

# Monitor message rate
ros2 topic hz /sensing/camera/camera0/image_raw/compressed

# Check synchronization
ros2 topic echo --once /sensing/camera/camera0/image_raw/compressed
```

### Issue: "Inference too slow"

**Solutions**:
1. Check CUDA is enabled: `nvidia-smi`
2. Reduce image resolution in preprocessing
3. Use TensorRT (deploy optimized model)
4. Lower inference rate parameter

### Issue: "Markers not visible in RViz"

**Checklist**:
- [ ] Correct topic: `/bevformer/map_markers`
- [ ] Correct frame_id: matches RViz fixed frame
- [ ] Marker lifetime not expired
- [ ] Predictions above confidence threshold
- [ ] Transform available: `base_link` → `map`

## Integration with Autoware

### Camera Topics

The node expects Autoware-standard camera topics:
```
/sensing/camera/{camera_name}/image_raw/compressed
```

### Coordinate Frames

- **Input**: Camera images in their respective optical frames
- **Processing**: Transforms to `base_link` (ego vehicle frame)
- **Output**: Markers in `base_link` or `map` frame

### Calibration Compatibility

Uses Autoware's sensor calibration format:
- `sensors_calibration.yaml` - Sensor kit transform
- `sensor_kit_calibration.yaml` - Camera extrinsics
- `{camera}_info.yaml` - Camera intrinsics (K, D, P matrices)

## Examples

### Example 1: Basic Usage

```bash
ros2 launch bevformer_map bevformer_viz.launch.py \
    model_checkpoint:=outputs/exp1/best_model.pth \
    camera_config_dir:=/opt/autoware/configs
```

### Example 2: Custom Camera Selection

```bash
ros2 launch bevformer_map bevformer_viz.launch.py \
    model_checkpoint:=model.pth \
    camera_config_dir:=/configs \
    camera_names:='["camera0", "camera1", "camera2"]' \
    confidence_threshold:=0.5
```

### Example 3: High Performance Mode

```bash
ros2 launch bevformer_map bevformer_viz.launch.py \
    model_checkpoint:=model.pth \
    camera_config_dir:=/configs \
    enable_cuda:=true \
    inference_rate:=20.0 \
    show_labels:=false
```

### Example 4: Debugging Mode

```bash
ros2 launch bevformer_map bevformer_viz.launch.py \
    model_checkpoint:=model.pth \
    camera_config_dir:=/configs \
    inference_rate:=2.0 \
    marker_lifetime:=5.0 \
    show_labels:=true
```

## Development

### Testing

Test with static images:
```bash
python3 test/test_ros_node.py
```

Test synchronization:
```bash
ros2 run bevformer_map test_camera_sync.py
```

### Extending

Add custom marker types in `ros_utils.py`:

```python
def create_custom_marker(data):
    marker = Marker()
    # Your custom visualization
    return marker
```

Modify inference pipeline in `bevformer_ros_node.py`:

```python
def camera_callback(self, *msgs):
    # Add preprocessing
    # Run custom inference
    # Create custom markers
```

## References

- [BEVFormer Paper](https://arxiv.org/abs/2203.17270)
- [Autoware Documentation](https://autowarefoundation.github.io/autoware-documentation/)
- [ROS2 Humble Documentation](https://docs.ros.org/en/humble/)
- [RViz User Guide](https://github.com/ros2/rviz/tree/ros2)

## License

Same as parent BEVFormer project.

## Support

For issues and questions:
1. Check this README's troubleshooting section
2. Review ROS2 logs: `ros2 log`
3. Test with pygame visualizer first to isolate model issues
4. Open an issue with logs and configuration

