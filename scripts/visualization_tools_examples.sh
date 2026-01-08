#!/bin/bash
# Example usage scripts for BEVFormer visualization tools

echo "BEVFormer Visualization Examples"
echo "================================="
echo ""

# Set paths (modify these for your system)
DATA_JSON="/media/ukenryu/external_ssd/map_extract_learn/extracted_data.json"
CHECKPOINT="outputs/best_model.pth"
CAMERA_CONFIG="/home/ukenryu/pilot-auto.xx1/src/autoware/individual_params/individual_params/config/1/aip_xx1_gen2"

# Example 1: Pygame Visualizer - Ground Truth Only
echo "Example 1: View dataset ground truth only"
echo "Command:"
echo "  python bevformer_map/pygame_visualizer.py \\"
echo "    --data_json $DATA_JSON"
echo ""

# Example 2: Pygame Visualizer - With Model
echo "Example 2: View dataset with model predictions"
echo "Command:"
echo "  python bevformer_map/pygame_visualizer.py \\"
echo "    --data_json $DATA_JSON \\"
echo "    --checkpoint $CHECKPOINT \\"
echo "    --bev_range 80.0"
echo ""

# Example 3: Pygame Visualizer - CPU Mode
echo "Example 3: View with CPU inference (no CUDA)"
echo "Command:"
echo "  python bevformer_map/pygame_visualizer.py \\"
echo "    --data_json $DATA_JSON \\"
echo "    --checkpoint $CHECKPOINT \\"
echo "    --no_cuda"
echo ""

# Example 4: ROS2 Node - Direct Execution
echo "Example 4: Run ROS2 node directly"
echo "Command:"
echo "  cd bevformer_map && python3 ros2/bevformer_ros_node.py \\"
echo "    --ros-args \\"
echo "    -p model_checkpoint_path:=$CHECKPOINT \\"
echo "    -p camera_config_dir:=$CAMERA_CONFIG"
echo ""

# Example 5: ROS2 Node - Launch File
echo "Example 5: Run ROS2 node with launch file"
echo "Command:"
echo "  ros2 launch bevformer_map bevformer_viz.launch.py \\"
echo "    model_checkpoint:=$CHECKPOINT \\"
echo "    camera_config_dir:=$CAMERA_CONFIG"
echo ""

# Example 6: ROS2 Node with Bag Replay
echo "Example 6: Run ROS2 node with bag replay"
echo "Commands:"
echo "  # Terminal 1:"
echo "  ros2 launch bevformer_map bevformer_viz.launch.py \\"
echo "    model_checkpoint:=$CHECKPOINT \\"
echo "    camera_config_dir:=$CAMERA_CONFIG"
echo ""
echo "  # Terminal 2:"
echo "  ros2 bag play /path/to/rosbag.db3"
echo ""
echo "  # Terminal 3:"
echo "  rviz2"
echo ""

# Example 7: Monitor Performance
echo "Example 7: Monitor ROS2 node performance"
echo "Commands:"
echo "  # Inference time"
echo "  ros2 topic echo /bevformer/inference_time"
echo ""
echo "  # Diagnostics"
echo "  ros2 topic echo /bevformer/diagnostics"
echo ""
echo "  # Marker count"
echo "  ros2 topic hz /bevformer/map_markers"
echo ""

# Example 8: Test Camera Synchronization
echo "Example 8: Test camera synchronization"
echo "Commands:"
echo "  # Check active cameras"
echo "  ros2 topic list | grep camera"
echo ""
echo "  # Monitor camera rate"
echo "  ros2 topic hz /sensing/camera/camera0/image_raw/compressed"
echo ""

echo "================================="
echo "To run any example, copy the command and modify paths as needed."
echo ""
echo "Quick start:"
echo "  1. Pygame: python bevformer_map/pygame_visualizer.py --data_json <path>"
echo "  2. ROS2: ros2 launch bevformer_map bevformer_viz.launch.py model_checkpoint:=<path> camera_config_dir:=<path>"

