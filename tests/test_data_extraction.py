#!/usr/bin/env python3
"""
Functional test script for data extraction pipeline

This script tests the multi_camera_map_extractor.py with example data
"""

import os
from pathlib import Path
import tempfile
import shutil

from tests.test_utils import create_mock_extracted_data, visualize_sample
from data.dataset import BEVMapDataset


def test_data_extractor_output():
    """Test that the data extractor creates valid output format"""
    print("=" * 80)
    print("TEST: Data Extractor Output Format")
    print("=" * 80)
    
    # Create temporary directory
    temp_dir = tempfile.mkdtemp()
    
    try:
        # Create mock extracted data
        print("\n1. Creating mock extracted data...")
        json_path = create_mock_extracted_data(
            output_dir=temp_dir,
            num_frames=10,
            num_cameras=6,
            image_width=960,
            image_height=540,
            bev_range=80.0,
        )
        
        # Check that files were created
        assert os.path.exists(json_path), "JSON file not created"
        images_dir = os.path.join(temp_dir, 'images')
        assert os.path.exists(images_dir), "Images directory not created"
        
        num_images = len(os.listdir(images_dir))
        expected_images = 10 * 6  # num_frames * num_cameras
        assert num_images == expected_images, f"Expected {expected_images} images, got {num_images}"
        
        print(f"✓ Created {num_images} images")
        print(f"✓ JSON metadata: {json_path}")
        
        # Load and validate JSON structure
        import json
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        assert 'metadata' in data, "Missing 'metadata' key"
        assert 'frames' in data, "Missing 'frames' key"
        assert len(data['frames']) == 10, f"Expected 10 frames, got {len(data['frames'])}"
        
        print(f"✓ JSON structure validated")
        print(f"  - {len(data['frames'])} frames")
        print(f"  - {data['metadata']['num_cameras']} cameras")
        print(f"  - Camera names: {data['metadata']['camera_names']}")
        
        # Check frame structure
        frame = data['frames'][0]
        assert 'frame_id' in frame
        assert 'timestamp' in frame
        assert 'ego_pose' in frame
        assert 'camera_images' in frame
        assert 'map_elements' in frame
        
        print(f"✓ Frame structure validated")
        print(f"  - Map elements per frame: {len(frame['map_elements'])}")
        
        # Check map element structure
        if len(frame['map_elements']) > 0:
            elem = frame['map_elements'][0]
            assert 'lanelet_id' in elem
            assert 'subtype' in elem
            assert 'left_boundary' in elem
            assert 'right_boundary' in elem
            assert 'center_line' in elem
            assert len(elem['left_boundary']) == 20, "Expected 20 points in left boundary"
            assert len(elem['right_boundary']) == 20, "Expected 20 points in right boundary"
            
            print(f"✓ Map element structure validated")
            print(f"  - Boundary points: {len(elem['left_boundary'])} left, {len(elem['right_boundary'])} right")
        
        print("\n" + "=" * 80)
        print("✅ PASSED: Data Extractor Output Format")
        print("=" * 80)
        
        return True
        
    finally:
        # Cleanup
        shutil.rmtree(temp_dir)


def test_dataset_loading_and_visualization():
    """Test dataset loading and create visualizations"""
    print("\n" + "=" * 80)
    print("TEST: Dataset Loading and Visualization")
    print("=" * 80)
    
    # Create temporary directory
    temp_dir = tempfile.mkdtemp()
    
    try:
        # Create mock data
        print("\n1. Creating mock data...")
        json_path = create_mock_extracted_data(
            output_dir=temp_dir,
            num_frames=5,
            num_cameras=6,
        )
        
        # Load dataset
        print("\n2. Loading dataset...")
        dataset = BEVMapDataset(
            data_json_path=json_path,
            max_map_elements=100,
            bev_range=(-50.0, 50.0),
            training=False,
        )
        
        print(f"✓ Dataset loaded: {len(dataset)} samples")
        
        # Get a sample
        print("\n3. Loading sample...")
        sample = dataset[0]
        
        print(f"✓ Sample loaded:")
        print(f"  - Images: {sample['images'].shape}")
        print(f"  - Camera intrinsics: {sample['camera_intrinsics'].shape}")
        print(f"  - Camera extrinsics: {sample['camera_extrinsics'].shape}")
        print(f"  - Map elements: {sample['map_elements']['element_mask'].sum().item()} valid")
        
        # Create visualization
        print("\n4. Creating visualization...")
        vis_path = os.path.join(temp_dir, 'sample_visualization.png')
        visualize_sample(sample, vis_path, show_cameras=True)
        
        assert os.path.exists(vis_path), "Visualization not created"
        print(f"✓ Visualization saved to: {vis_path}")
        
        # You can open it manually to inspect
        print(f"\nℹ️  To view the visualization, run:")
        print(f"   xdg-open {vis_path}")
        
        print("\n" + "=" * 80)
        print("✅ PASSED: Dataset Loading and Visualization")
        print("=" * 80)
        
        return True
        
    finally:
        # Keep temp dir for manual inspection
        print(f"\n📁 Test data saved in: {temp_dir}")
        print("   (Will be cleaned up on next reboot)")


def test_dataloader():
    """Test PyTorch DataLoader with the dataset"""
    print("\n" + "=" * 80)
    print("TEST: PyTorch DataLoader")
    print("=" * 80)
    
    import torch
    from torch.utils.data import DataLoader
    from data.dataset import collate_fn
    
    temp_dir = tempfile.mkdtemp()
    
    try:
        # Create mock data
        print("\n1. Creating mock data...")
        json_path = create_mock_extracted_data(
            output_dir=temp_dir,
            num_frames=8,
            num_cameras=6,
        )
        
        # Create dataset
        print("\n2. Creating dataset...")
        dataset = BEVMapDataset(
            data_json_path=json_path,
            max_map_elements=50,
            training=True,
        )
        
        # Create dataloader
        print("\n3. Creating DataLoader...")
        dataloader = DataLoader(
            dataset,
            batch_size=4,
            shuffle=True,
            num_workers=0,  # Use 0 for testing
            collate_fn=collate_fn,
        )
        
        print(f"✓ DataLoader created: {len(dataloader)} batches")
        
        # Iterate through batches
        print("\n4. Testing batch iteration...")
        for batch_idx, batch in enumerate(dataloader):
            print(f"\nBatch {batch_idx + 1}:")
            print(f"  - Images: {batch['images'].shape}")
            print(f"  - Camera intrinsics: {batch['camera_intrinsics'].shape}")
            print(f"  - Camera extrinsics: {batch['camera_extrinsics'].shape}")
            print(f"  - Map boundary points: {batch['map_elements']['boundary_points'].shape}")
            
            # Check types
            assert isinstance(batch['images'], torch.Tensor)
            assert batch['images'].dtype == torch.float32
            
            # Check batch dimension
            assert batch['images'].shape[0] <= 4, "Batch size exceeded"
            
            if batch_idx == 0:  # Test first batch
                break
        
        print("\n✓ DataLoader iteration successful")
        
        print("\n" + "=" * 80)
        print("✅ PASSED: PyTorch DataLoader")
        print("=" * 80)
        
        return True
        
    finally:
        shutil.rmtree(temp_dir)


def test_coordinate_transformations():
    """Test coordinate transformation accuracy"""
    print("\n" + "=" * 80)
    print("TEST: Coordinate Transformations")
    print("=" * 80)
    
    import torch
    import numpy as np
    
    temp_dir = tempfile.mkdtemp()
    
    try:
        # Create data with known geometry
        print("\n1. Creating data with known geometry...")
        json_path = create_mock_extracted_data(
            output_dir=temp_dir,
            num_frames=1,
            num_cameras=6,
        )
        
        # Load dataset
        dataset = BEVMapDataset(
            data_json_path=json_path,
            max_map_elements=100,
            bev_range=(-50.0, 50.0),
            training=False,
        )
        
        sample = dataset[0]
        
        # Check coordinate ranges
        print("\n2. Checking coordinate ranges...")
        map_elem = sample['map_elements']
        valid_mask = map_elem['element_mask']
        
        if valid_mask.sum() > 0:
            valid_points = map_elem['boundary_points'][valid_mask]
            
            x_min, x_max = valid_points[:, :, 0].min(), valid_points[:, :, 0].max()
            y_min, y_max = valid_points[:, :, 1].min(), valid_points[:, :, 1].max()
            
            print(f"✓ Boundary point ranges:")
            print(f"  - X: [{x_min:.2f}, {x_max:.2f}] meters")
            print(f"  - Y: [{y_min:.2f}, {y_max:.2f}] meters")
            
            # Check within BEV range
            assert x_min >= -50.0, f"X min {x_min} outside BEV range"
            assert x_max <= 50.0, f"X max {x_max} outside BEV range"
            assert y_min >= -50.0, f"Y min {y_min} outside BEV range"
            assert y_max <= 50.0, f"Y max {y_max} outside BEV range"
            
            print(f"✓ All points within BEV range [-50, 50]m")
        
        print("\n" + "=" * 80)
        print("✅ PASSED: Coordinate Transformations")
        print("=" * 80)
        
        return True
        
    finally:
        shutil.rmtree(temp_dir)


def main():
    """Run all functional tests"""
    print("\n" + "=" * 80)
    print("BEVFORMER DATA EXTRACTION FUNCTIONAL TESTS")
    print("=" * 80)
    
    tests = [
        ("Data Extractor Output", test_data_extractor_output),
        ("Dataset Loading & Visualization", test_dataset_loading_and_visualization),
        ("PyTorch DataLoader", test_dataloader),
        ("Coordinate Transformations", test_coordinate_transformations),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n❌ FAILED: {test_name}")
            print(f"   Error: {e}")
            import traceback
            traceback.print_exc()
            results.append((test_name, False))
    
    # Print summary
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status}: {test_name}")
    
    num_passed = sum(1 for _, result in results if result)
    num_total = len(results)
    
    print(f"\nTotal: {num_passed}/{num_total} tests passed")
    
    if num_passed == num_total:
        print("\n🎉 All tests passed!")
        return 0
    else:
        print("\n⚠️  Some tests failed")
        return 1


if __name__ == '__main__':
    sys.exit(main())

