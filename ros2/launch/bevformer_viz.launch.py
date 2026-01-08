#!/usr/bin/env python3
"""
Launch file for BEVFormer Visualization Node

This launch file starts the BEVFormer visualization node with configurable parameters.

Usage:
    ros2 launch bevformer_map bevformer_viz.launch.py \
        model_checkpoint:=/path/to/checkpoint.pth \
        camera_config_dir:=/path/to/autoware/configs
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
import os


def generate_launch_description():
    """Generate launch description for BEVFormer visualization"""
    
    # Declare launch arguments
    model_checkpoint_arg = DeclareLaunchArgument(
        'model_checkpoint',
        default_value='',
        description='Path to BEVFormer model checkpoint (.pth file)'
    )
    
    camera_config_dir_arg = DeclareLaunchArgument(
        'camera_config_dir',
        default_value='',
        description='Directory containing Autoware sensor calibration files'
    )
    
    camera_names_arg = DeclareLaunchArgument(
        'camera_names',
        default_value='["camera0", "camera2", "camera3", "camera4", "camera5", "camera6", "camera9", "camera10"]',
        description='List of camera names (JSON array)'
    )
    
    inference_rate_arg = DeclareLaunchArgument(
        'inference_rate',
        default_value='10.0',
        description='Target inference rate in Hz'
    )
    
    marker_lifetime_arg = DeclareLaunchArgument(
        'marker_lifetime',
        default_value='0.2',
        description='Marker lifetime in seconds'
    )
    
    confidence_threshold_arg = DeclareLaunchArgument(
        'confidence_threshold',
        default_value='0.3',
        description='Confidence threshold for filtering predictions'
    )
    
    bev_range_arg = DeclareLaunchArgument(
        'bev_range',
        default_value='80.0',
        description='BEV range in meters'
    )
    
    enable_cuda_arg = DeclareLaunchArgument(
        'enable_cuda',
        default_value='true',
        description='Enable CUDA acceleration'
    )
    
    frame_id_arg = DeclareLaunchArgument(
        'frame_id',
        default_value='base_link',
        description='Frame ID for marker visualization'
    )
    
    show_labels_arg = DeclareLaunchArgument(
        'show_labels',
        default_value='false',
        description='Show text labels on markers'
    )
    
    use_sim_time_arg = DeclareLaunchArgument(
        'use_sim_time',
        default_value='false',
        description='Use simulation time'
    )
    
    # Get config file path
    config_file = PathJoinSubstitution([
        FindPackageShare('bevformer_map'),
        'ros2',
        'config',
        'bevformer_viz.yaml'
    ])
    
    # BEVFormer visualization node
    bevformer_node = Node(
        package='bevformer_map',
        executable='bevformer_ros_node.py',
        name='bevformer_visualization',
        output='screen',
        parameters=[
            config_file,
            {
                'model_checkpoint_path': LaunchConfiguration('model_checkpoint'),
                'camera_config_dir': LaunchConfiguration('camera_config_dir'),
                'camera_names': LaunchConfiguration('camera_names'),
                'inference_rate': LaunchConfiguration('inference_rate'),
                'marker_lifetime': LaunchConfiguration('marker_lifetime'),
                'confidence_threshold': LaunchConfiguration('confidence_threshold'),
                'bev_range': LaunchConfiguration('bev_range'),
                'enable_cuda': LaunchConfiguration('enable_cuda'),
                'frame_id': LaunchConfiguration('frame_id'),
                'show_labels': LaunchConfiguration('show_labels'),
                'use_sim_time': LaunchConfiguration('use_sim_time'),
            }
        ],
        remappings=[
            # Add remappings here if needed
            # ('/input_topic', '/remapped_topic'),
        ]
    )
    
    return LaunchDescription([
        # Declare arguments
        model_checkpoint_arg,
        camera_config_dir_arg,
        camera_names_arg,
        inference_rate_arg,
        marker_lifetime_arg,
        confidence_threshold_arg,
        bev_range_arg,
        enable_cuda_arg,
        frame_id_arg,
        show_labels_arg,
        use_sim_time_arg,
        
        # Nodes
        bevformer_node,
    ])

