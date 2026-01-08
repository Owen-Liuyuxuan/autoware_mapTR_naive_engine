"""Unit tests for BEVMapDataset"""

import unittest
import torch
import os
import tempfile
from pathlib import Path

from data.dataset import BEVMapDataset, collate_fn
from data.transforms import BEVMapTransforms
from tests.test_utils import create_mock_extracted_data, print_tensor_shapes


class TestBEVMapDataset(unittest.TestCase):
    """Test cases for BEVMapDataset"""
    
    @classmethod
    def setUpClass(cls):
        """Create mock data once for all tests"""
        cls.temp_dir = tempfile.mkdtemp()
        cls.json_path = create_mock_extracted_data(
            output_dir=cls.temp_dir,
            num_frames=5,
            num_cameras=6,
            image_width=960,
            image_height=540,
        )
    
    def test_dataset_loading(self):
        """Test that dataset can be loaded"""
        dataset = BEVMapDataset(
            data_json_path=self.json_path,
            max_map_elements=100,
            bev_range=(-50.0, 50.0),
            training=True,
        )
        
        self.assertEqual(len(dataset), 5)
        print(f"\n✓ Dataset loaded with {len(dataset)} frames")
    
    def test_getitem(self):
        """Test __getitem__ returns correct shapes"""
        dataset = BEVMapDataset(
            data_json_path=self.json_path,
            max_map_elements=100,
            bev_range=(-50.0, 50.0),
            training=False,
        )
        
        sample = dataset[0]
        
        # Check keys
        expected_keys = {'images', 'camera_intrinsics', 'camera_extrinsics', 'map_elements', 'frame_id'}
        self.assertEqual(set(sample.keys()), expected_keys)
        
        # Check shapes
        N_cam = 6
        H, W = 360, 640  # After resize
        max_elem = 100
        
        self.assertEqual(sample['images'].shape, (N_cam, 3, H, W))
        self.assertEqual(sample['camera_intrinsics'].shape, (N_cam, 3, 3))
        self.assertEqual(sample['camera_extrinsics'].shape, (N_cam, 4, 4))
        
        map_elem = sample['map_elements']
        self.assertEqual(map_elem['boundary_points'].shape, (max_elem, 40, 2))
        self.assertEqual(map_elem['boundary_mask'].shape, (max_elem, 40))
        self.assertEqual(map_elem['element_mask'].shape, (max_elem,))
        self.assertEqual(map_elem['subtypes'].shape, (max_elem,))
        self.assertEqual(map_elem['turn_directions'].shape, (max_elem,))
        self.assertEqual(map_elem['speed_limits'].shape, (max_elem,))
        
        print("\n✓ Sample shapes:")
        print_tensor_shapes(sample)
    
    def test_coordinate_transformation(self):
        """Test that map elements are correctly transformed to ego frame"""
        dataset = BEVMapDataset(
            data_json_path=self.json_path,
            max_map_elements=100,
            bev_range=(-50.0, 50.0),
            training=False,
        )
        
        sample = dataset[0]
        map_elem = sample['map_elements']
        
        # Check that valid elements have reasonable coordinates
        valid_mask = map_elem['element_mask']
        valid_points = map_elem['boundary_points'][valid_mask]
        
        if valid_points.numel() > 0:
            # Points should be within BEV range
            self.assertTrue(torch.all(valid_points[:, :, 0] >= -50.0))
            self.assertTrue(torch.all(valid_points[:, :, 0] <= 50.0))
            self.assertTrue(torch.all(valid_points[:, :, 1] >= -50.0))
            self.assertTrue(torch.all(valid_points[:, :, 1] <= 50.0))
            
            print(f"\n✓ Valid elements: {valid_mask.sum().item()}")
            print(f"  Point range X: [{valid_points[:, :, 0].min():.2f}, {valid_points[:, :, 0].max():.2f}]")
            print(f"  Point range Y: [{valid_points[:, :, 1].min():.2f}, {valid_points[:, :, 1].max():.2f}]")
    
    def test_collate_fn(self):
        """Test custom collate function"""
        dataset = BEVMapDataset(
            data_json_path=self.json_path,
            max_map_elements=50,
            training=False,
        )
        
        # Create a batch
        batch = [dataset[i] for i in range(3)]
        collated = collate_fn(batch)
        
        # Check batch dimensions
        B = 3
        N_cam = 6
        self.assertEqual(collated['images'].shape[0], B)
        self.assertEqual(collated['images'].shape[1], N_cam)
        self.assertEqual(collated['camera_intrinsics'].shape, (B, N_cam, 3, 3))
        self.assertEqual(collated['map_elements']['boundary_points'].shape[0], B)
        
        print(f"\n✓ Batch collated successfully")
        print(f"  Batch size: {B}")
        print(f"  Images shape: {collated['images'].shape}")
    
    def test_data_augmentation(self):
        """Test that data augmentation works"""
        transform = BEVMapTransforms(training=True)
        
        dataset = BEVMapDataset(
            data_json_path=self.json_path,
            transform=transform,
            training=True,
        )
        
        # Get same sample twice (should be different due to augmentation)
        sample1 = dataset[0]
        sample2 = dataset[0]
        
        # Images should be different (color jitter)
        images_different = not torch.allclose(sample1['images'], sample2['images'])
        
        print(f"\n✓ Data augmentation applied: {images_different}")


def run_dataset_tests():
    """Run all dataset tests"""
    suite = unittest.TestLoader().loadTestsFromTestCase(TestBEVMapDataset)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_dataset_tests()
    sys.exit(0 if success else 1)

