#!/usr/bin/env python3
"""
BEVFormer ROS2 Visualization Node

This node subscribes to multiple camera topics, runs BEVFormer inference,
and publishes map markers for visualization in RViz.

Features:
- Synchronized multi-camera subscription
- Real-time BEVFormer inference with CUDA
- MarkerArray publishing for RViz
- Performance monitoring and diagnostics
- Configurable via ROS2 parameters

Topics:
    Subscribe:
        /sensing/camera/{camera_name}/image_raw/compressed (sensor_msgs/CompressedImage)
    Publish:
        /bevformer/map_markers (visualization_msgs/MarkerArray)
        /bevformer/inference_time (std_msgs/Float32)
        /bevformer/diagnostics (diagnostic_msgs/DiagnosticArray)

Usage:
    ros2 run bevformer_map bevformer_ros_node.py
    or
    ros2 launch bevformer_map bevformer_viz.launch.py
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import message_filters
from sensor_msgs.msg import CompressedImage
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import Float32, ColorRGBA
from geometry_msgs.msg import Point
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue

import torch
import torch.nn as nn
import numpy as np
import cv2
from cv_bridge import CvBridge
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import yaml
import os

from models.bevformer_map_model import build_bevformer_map_predictor
from ros2.ros_utils import (
    compressed_image_to_tensor,
    load_camera_calibrations,
    numpy_to_ros_points,
    get_color_by_subtype,
)


class BEVFormerVisualizationNode(Node):
    """ROS2 node for BEVFormer map visualization"""
    
    def __init__(self):
        super().__init__('bevformer_visualization')
        
        # Declare parameters
        self.declare_parameter('model_checkpoint_path', '')
        self.declare_parameter('camera_config_dir', '')
        self.declare_parameter('camera_names', ['camera0', 'camera2', 'camera3', 'camera4',
                                                'camera5', 'camera6', 'camera9', 'camera10'])
        self.declare_parameter('inference_rate', 10.0)
        self.declare_parameter('marker_lifetime', 0.2)
        self.declare_parameter('confidence_threshold', 0.3)
        self.declare_parameter('bev_range', 80.0)
        self.declare_parameter('enable_cuda', True)
        self.declare_parameter('frame_id', 'base_link')
        self.declare_parameter('show_labels', False)
        
        # Get parameters
        self.model_checkpoint_path = self.get_parameter('model_checkpoint_path').value
        self.camera_config_dir = self.get_parameter('camera_config_dir').value
        self.camera_names = self.get_parameter('camera_names').value
        self.inference_rate = self.get_parameter('inference_rate').value
        self.marker_lifetime = self.get_parameter('marker_lifetime').value
        self.confidence_threshold = self.get_parameter('confidence_threshold').value
        self.bev_range = self.get_parameter('bev_range').value
        self.enable_cuda = self.get_parameter('enable_cuda').value
        self.frame_id = self.get_parameter('frame_id').value
        self.show_labels = self.get_parameter('show_labels').value
        
        # Validate parameters
        if not self.model_checkpoint_path:
            self.get_logger().error('model_checkpoint_path parameter is required!')
            raise ValueError('model_checkpoint_path not set')
        
        if not os.path.exists(self.model_checkpoint_path):
            self.get_logger().error(f'Model checkpoint not found: {self.model_checkpoint_path}')
            raise FileNotFoundError(self.model_checkpoint_path)
        
        # Device setup
        self.device = torch.device('cuda' if self.enable_cuda and torch.cuda.is_available() else 'cpu')
        self.get_logger().info(f'Using device: {self.device}')
        
        # Load camera calibrations
        self.get_logger().info('Loading camera calibrations...')
        self.camera_calibrations = load_camera_calibrations(
            self.camera_config_dir,
            self.camera_names
        )
        self.get_logger().info(f'Loaded calibrations for {len(self.camera_calibrations)} cameras')
        
        # Load model
        self.get_logger().info(f'Loading model from {self.model_checkpoint_path}...')
        self.model = self._load_model()
        self.get_logger().info('Model loaded successfully')
        
        # CV Bridge
        self.cv_bridge = CvBridge()
        
        # Setup subscribers (synchronized)
        self._setup_subscribers()
        
        # Setup publishers
        self.marker_pub = self.create_publisher(
            MarkerArray,
            '/bevformer/map_markers',
            10
        )
        
        self.inference_time_pub = self.create_publisher(
            Float32,
            '/bevformer/inference_time',
            10
        )
        
        self.diagnostics_pub = self.create_publisher(
            DiagnosticArray,
            '/bevformer/diagnostics',
            10
        )
        
        # Performance tracking
        self.inference_times = []
        self.message_count = 0
        self.last_diagnostics_time = time.time()
        
        # Diagnostics timer
        self.create_timer(1.0, self._publish_diagnostics)
        
        self.get_logger().info('BEVFormer visualization node started')
        self.get_logger().info(f'Listening to {len(self.camera_names)} camera topics')
        self.get_logger().info(f'Publishing markers to /bevformer/map_markers')
    
    def _load_model(self) -> nn.Module:
        """Load BEVFormer model from checkpoint"""
        # Build model
        model = build_bevformer_map_predictor({
            'backbone': 'resnet50',
            'pretrained_backbone': False,
            'bev_h': 200,
            'bev_w': 200,
            'bev_range': (-self.bev_range, self.bev_range),
            'embed_dim': 256,
            'num_map_queries': 100,
            'decoder_num_layers': 6,
        })
        
        # Load checkpoint
        checkpoint = torch.load(self.model_checkpoint_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            # Filter out deprecated spatial_cross_attention keys
            state_dict = {k: v for k, v in checkpoint['model_state_dict'].items() 
                          if 'spatial_cross_attention' not in k}
            model.load_state_dict(state_dict, strict=False)
            if 'epoch' in checkpoint:
                self.get_logger().info(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
        else:
            # Filter out deprecated spatial_cross_attention keys
            state_dict = {k: v for k, v in checkpoint.items() 
                          if 'spatial_cross_attention' not in k}
            model.load_state_dict(state_dict, strict=False)
        
        model = model.to(self.device)
        model.eval()
        
        return model
    
    def _setup_subscribers(self):
        """Setup synchronized camera subscribers"""
        # QoS profile for camera topics
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        
        # Create subscribers for each camera
        self.camera_subs = []
        for camera_name in self.camera_names:
            topic = f'/sensing/camera/{camera_name}/image_raw/compressed'
            sub = message_filters.Subscriber(
                self,
                CompressedImage,
                topic,
                qos_profile=qos
            )
            self.camera_subs.append(sub)
            self.get_logger().info(f'Subscribed to {topic}')
        
        # Synchronize with 100ms tolerance (matching extraction)
        self.sync = message_filters.ApproximateTimeSynchronizer(
            self.camera_subs,
            queue_size=10,
            slop=0.1  # 100ms tolerance
        )
        self.sync.registerCallback(self.camera_callback)
        
        self.get_logger().info(f'Synchronized {len(self.camera_subs)} camera topics (100ms tolerance)')
    
    def camera_callback(self, *msgs):
        """Callback for synchronized camera messages"""
        start_time = time.time()
        
        try:
            # Convert ROS images to tensors
            images_list = []
            for msg in msgs:
                img_tensor = compressed_image_to_tensor(msg, self.cv_bridge)
                images_list.append(img_tensor)
            
            # Stack into batch
            images = torch.stack(images_list, dim=0).unsqueeze(0).to(self.device)  # [1, N_cam, 3, H, W]
            
            # Get camera parameters
            camera_intrinsics, camera_extrinsics = self._get_camera_parameters()
            
            # Run inference
            with torch.no_grad():
                outputs = self.model(
                    images,
                    camera_intrinsics.unsqueeze(0).to(self.device),
                    camera_extrinsics.unsqueeze(0).to(self.device)
                )
            
            # Extract predictions
            predictions = {
                'boundary_points': outputs['boundary_points'][0].cpu().numpy(),
                'subtypes_logits': outputs['subtypes_logits'][0].cpu().numpy(),
                'turn_directions_logits': outputs['turn_directions_logits'][0].cpu().numpy(),
                'speed_limits': outputs['speed_limits'][0].cpu().numpy(),
            }
            
            # Get predicted classes
            predictions['subtypes'] = np.argmax(predictions['subtypes_logits'], axis=-1)
            predictions['turn_directions'] = np.argmax(predictions['turn_directions_logits'], axis=-1)
            
            # Create and publish markers
            markers = self._create_marker_array(predictions, msgs[0].header.stamp)
            self.marker_pub.publish(markers)
            
            # Calculate and publish inference time
            inference_time = (time.time() - start_time) * 1000  # ms
            self.inference_times.append(inference_time)
            if len(self.inference_times) > 30:
                self.inference_times.pop(0)
            
            time_msg = Float32()
            time_msg.data = inference_time
            self.inference_time_pub.publish(time_msg)
            
            # Update counters
            self.message_count += 1
            
            if self.message_count % 10 == 0:
                avg_time = sum(self.inference_times) / len(self.inference_times)
                self.get_logger().info(
                    f'Processed {self.message_count} frames | '
                    f'Avg inference: {avg_time:.1f}ms | '
                    f'Rate: {1000/avg_time:.1f} Hz'
                )
        
        except Exception as e:
            self.get_logger().error(f'Error in camera callback: {str(e)}')
            import traceback
            self.get_logger().error(traceback.format_exc())
    
    def _get_camera_parameters(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get camera intrinsics and extrinsics as tensors"""
        intrinsics_list = []
        extrinsics_list = []
        
        for camera_name in self.camera_names:
            calib = self.camera_calibrations[camera_name]
            
            # Intrinsics [3, 3]
            K = torch.tensor(calib['intrinsics']['K'], dtype=torch.float32)
            intrinsics_list.append(K)
            
            # Extrinsics [4, 4]
            T = torch.tensor(calib['extrinsics']['camera_to_base_link'], dtype=torch.float32)
            extrinsics_list.append(T)
        
        intrinsics = torch.stack(intrinsics_list, dim=0)  # [N_cam, 3, 3]
        extrinsics = torch.stack(extrinsics_list, dim=0)  # [N_cam, 4, 4]
        
        return intrinsics, extrinsics
    
    def _create_marker_array(self, predictions: Dict[str, np.ndarray], timestamp) -> MarkerArray:
        """Create MarkerArray from predictions"""
        markers = MarkerArray()
        marker_id = 0
        
        boundary_points = predictions['boundary_points']  # [N, 40, 2]
        subtypes = predictions['subtypes']                # [N]
        speed_limits = predictions['speed_limits']        # [N]
        
        # Filter by confidence
        confidence = np.abs(speed_limits)
        
        for i in range(len(subtypes)):
            if confidence[i] < self.confidence_threshold:
                continue
            
            points = boundary_points[i]  # [40, 2]
            subtype = int(subtypes[i])
            
            # Check if points are valid
            if np.abs(points).max() < 0.1:
                continue
            
            # Split into left and right boundaries
            left_boundary = points[:20]
            right_boundary = points[20:]
            
            # Get color
            color = get_color_by_subtype(subtype)
            
            # Create left boundary marker
            left_marker = self._create_line_marker(
                marker_id,
                left_boundary,
                color,
                timestamp
            )
            markers.markers.append(left_marker)
            marker_id += 1
            
            # Create right boundary marker
            right_marker = self._create_line_marker(
                marker_id,
                right_boundary,
                color,
                timestamp
            )
            markers.markers.append(right_marker)
            marker_id += 1
            
            # Create center line connecting boundaries (optional)
            center_marker = self._create_center_line_marker(
                marker_id,
                left_boundary,
                right_boundary,
                color,
                timestamp
            )
            if center_marker:
                markers.markers.append(center_marker)
                marker_id += 1
            
            # Add text label if enabled
            if self.show_labels:
                label_marker = self._create_text_marker(
                    marker_id,
                    left_boundary,
                    subtype,
                    timestamp
                )
                markers.markers.append(label_marker)
                marker_id += 1
        
        return markers
    
    def _create_line_marker(
        self,
        marker_id: int,
        points: np.ndarray,
        color: ColorRGBA,
        timestamp
    ) -> Marker:
        """Create a LINE_STRIP marker"""
        marker = Marker()
        marker.header.frame_id = self.frame_id
        marker.header.stamp = timestamp
        marker.ns = "map_boundaries"
        marker.id = marker_id
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        
        # Scale
        marker.scale.x = 0.2  # Line width
        
        # Color
        marker.color = color
        
        # Lifetime
        marker.lifetime.sec = 0
        marker.lifetime.nanosec = int(self.marker_lifetime * 1e9)
        
        # Points
        marker.points = numpy_to_ros_points(points)
        
        return marker
    
    def _create_center_line_marker(
        self,
        marker_id: int,
        left_boundary: np.ndarray,
        right_boundary: np.ndarray,
        color: ColorRGBA,
        timestamp
    ) -> Optional[Marker]:
        """Create center line marker"""
        # Calculate center points
        min_len = min(len(left_boundary), len(right_boundary))
        if min_len < 2:
            return None
        
        center_points = (left_boundary[:min_len] + right_boundary[:min_len]) / 2.0
        
        marker = Marker()
        marker.header.frame_id = self.frame_id
        marker.header.stamp = timestamp
        marker.ns = "map_centerlines"
        marker.id = marker_id
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        
        # Scale (thinner than boundaries)
        marker.scale.x = 0.1
        
        # Color (slightly darker)
        marker.color = ColorRGBA()
        marker.color.r = color.r * 0.7
        marker.color.g = color.g * 0.7
        marker.color.b = color.b * 0.7
        marker.color.a = 0.6
        
        # Lifetime
        marker.lifetime.sec = 0
        marker.lifetime.nanosec = int(self.marker_lifetime * 1e9)
        
        # Points
        marker.points = numpy_to_ros_points(center_points)
        
        return marker
    
    def _create_text_marker(
        self,
        marker_id: int,
        boundary: np.ndarray,
        subtype: int,
        timestamp
    ) -> Marker:
        """Create text label marker"""
        # Get subtype name
        subtype_names = {
            0: 'road', 1: 'private', 2: 'highway', 3: 'play_street',
            4: 'emergency', 5: 'bus', 6: 'bicycle', 7: 'exit',
            8: 'walkway', 9: 'shared', 10: 'crosswalk', 11: 'stairs',
            12: 'shoulder', 13: 'pedestrian', 14: 'bicycle', 15: 'none'
        }
        
        marker = Marker()
        marker.header.frame_id = self.frame_id
        marker.header.stamp = timestamp
        marker.ns = "map_labels"
        marker.id = marker_id
        marker.type = Marker.TEXT_VIEW_FACING
        marker.action = Marker.ADD
        
        # Position at midpoint of boundary
        mid_idx = len(boundary) // 2
        marker.pose.position.x = float(boundary[mid_idx, 0])
        marker.pose.position.y = float(boundary[mid_idx, 1])
        marker.pose.position.z = 2.0  # Height above ground
        
        # Scale
        marker.scale.z = 1.0  # Text height
        
        # Color (white)
        marker.color.r = 1.0
        marker.color.g = 1.0
        marker.color.b = 1.0
        marker.color.a = 1.0
        
        # Text
        marker.text = subtype_names.get(subtype, 'unknown')
        
        # Lifetime
        marker.lifetime.sec = 0
        marker.lifetime.nanosec = int(self.marker_lifetime * 1e9)
        
        return marker
    
    def _publish_diagnostics(self):
        """Publish diagnostics information"""
        if time.time() - self.last_diagnostics_time < 1.0:
            return
        
        diag_array = DiagnosticArray()
        diag_array.header.stamp = self.get_clock().now().to_msg()
        
        status = DiagnosticStatus()
        status.name = "BEVFormer Inference"
        status.hardware_id = str(self.device)
        
        if len(self.inference_times) > 0:
            avg_time = sum(self.inference_times) / len(self.inference_times)
            max_time = max(self.inference_times)
            min_time = min(self.inference_times)
            
            # Determine status level
            if avg_time < 50:
                status.level = DiagnosticStatus.OK
                status.message = "Operating normally"
            elif avg_time < 100:
                status.level = DiagnosticStatus.WARN
                status.message = "Inference time elevated"
            else:
                status.level = DiagnosticStatus.ERROR
                status.message = "Inference time too high"
            
            # Add key-value pairs
            status.values.append(KeyValue(key="avg_inference_ms", value=f"{avg_time:.1f}"))
            status.values.append(KeyValue(key="max_inference_ms", value=f"{max_time:.1f}"))
            status.values.append(KeyValue(key="min_inference_ms", value=f"{min_time:.1f}"))
            status.values.append(KeyValue(key="message_count", value=str(self.message_count)))
            status.values.append(KeyValue(key="fps", value=f"{1000/avg_time:.1f}"))
        else:
            status.level = DiagnosticStatus.STALE
            status.message = "No data received"
        
        diag_array.status.append(status)
        self.diagnostics_pub.publish(diag_array)
        
        self.last_diagnostics_time = time.time()


def main(args=None):
    rclpy.init(args=args)
    
    try:
        node = BEVFormerVisualizationNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

