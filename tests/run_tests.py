#!/usr/bin/env python3
"""
Master test runner for BEVFormer map reconstruction

Runs all tests: unit tests, functional tests, and integration tests

Usage (from bevformer_map/ directory):
    python tests/run_tests.py --mode all
"""

import sys
import os
from pathlib import Path
import argparse

# Add working directory (bevformer_map/) to path when running as script
sys.path.insert(0, os.getcwd())


def run_unit_tests():
    """Run unit tests (fast, no visualization)"""
    print("\n" + "=" * 80)
    print("RUNNING UNIT TESTS")
    print("=" * 80)
    
    from tests.test_dataset import run_dataset_tests
    from tests.test_models import run_model_tests
    from tests.test_complete_system import run_complete_tests
    
    results = []
    
    print("\n--- Dataset Unit Tests ---")
    try:
        result = run_dataset_tests()
        results.append(("Dataset Unit Tests", result))
    except Exception as e:
        print(f"❌ Dataset unit tests failed: {e}")
        results.append(("Dataset Unit Tests", False))
    
    print("\n--- Model Unit Tests ---")
    try:
        result = run_model_tests()
        results.append(("Model Unit Tests", result))
    except Exception as e:
        print(f"❌ Model unit tests failed: {e}")
        results.append(("Model Unit Tests", False))
    
    print("\n--- Complete System Tests ---")
    try:
        result = run_complete_tests()
        results.append(("Complete System Tests", result))
    except Exception as e:
        print(f"❌ Complete system tests failed: {e}")
        import traceback
        traceback.print_exc()
        results.append(("Complete System Tests", False))
    
    return results


def run_functional_tests():
    """Run functional tests (slower, includes I/O)"""
    print("\n" + "=" * 80)
    print("RUNNING FUNCTIONAL TESTS")
    print("=" * 80)
    
    results = []
    
    # Data extraction tests
    print("\n--- Data Extraction Functional Tests ---")
    try:
        from tests.test_data_extraction import (
            test_data_extractor_output,
            test_dataset_loading_and_visualization,
            test_dataloader,
            test_coordinate_transformations,
        )
        
        test_funcs = [
            ("Data Extractor Output", test_data_extractor_output),
            ("Dataset Loading & Visualization", test_dataset_loading_and_visualization),
            ("PyTorch DataLoader", test_dataloader),
            ("Coordinate Transformations", test_coordinate_transformations),
        ]
        
        for name, func in test_funcs:
            try:
                result = func()
                results.append((name, result))
            except Exception as e:
                print(f"❌ {name} failed: {e}")
                import traceback
                traceback.print_exc()
                results.append((name, False))
    except Exception as e:
        print(f"❌ Could not run data extraction tests: {e}")
    
    # Model functional tests
    print("\n--- Model Functional Tests ---")
    try:
        from tests.test_model_functional import (
            test_image_backbone,
            test_full_pipeline,
            test_memory_usage,
        )
        
        test_funcs = [
            ("Image Backbone", test_image_backbone),
            ("Full Pipeline", test_full_pipeline),
            ("Memory Usage", test_memory_usage),
        ]
        
        for name, func in test_funcs:
            try:
                result = func()
                results.append((name, result))
            except Exception as e:
                print(f"❌ {name} failed: {e}")
                import traceback
                traceback.print_exc()
                results.append((name, False))
    except Exception as e:
        print(f"❌ Could not run model functional tests: {e}")
    
    return results


def run_quick_smoke_test():
    """Run quick smoke test to verify basic functionality"""
    print("\n" + "=" * 80)
    print("RUNNING QUICK SMOKE TEST")
    print("=" * 80)
    
    import torch
    from tests.test_utils import create_mock_batch
    from models.image_backbone import MultiCameraBackbone
    from models.direct_cross_attention_decoder import DirectCrossAttentionDecoder
    
    try:
        print("\n1. Creating models...")
        backbone = MultiCameraBackbone(backbone='resnet50', pretrained=False, out_channels=256)
        decoder = DirectCrossAttentionDecoder(
            num_queries=50,
            embed_dim=256,
            num_layers=2,
            num_cameras=6,
        )
        print("✓ Models created")
        
        print("\n2. Creating mock data...")
        batch = create_mock_batch(batch_size=1, num_cameras=6, image_size=(360, 640))
        print("✓ Mock data created")
        
        print("\n3. Running forward pass...")
        with torch.no_grad():
            image_features = backbone(batch['images'])
            predictions = decoder(
                image_features,
                batch['camera_intrinsics'],
                batch['camera_extrinsics']
            )
        print("✓ Forward pass successful")
        print(f"  Output keys: {list(predictions.keys())}")
        print(f"  Boundary points shape: {predictions['boundary_points'].shape}")
        
        print("\n✅ SMOKE TEST PASSED")
        return True
        
    except Exception as e:
        print(f"\n❌ SMOKE TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def print_summary(results):
    """Print test summary"""
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status}: {test_name}")
    
    num_passed = sum(1 for _, result in results if result)
    num_total = len(results)
    
    print(f"\nTotal: {num_passed}/{num_total} tests passed")
    print(f"Pass rate: {100.0 * num_passed / num_total:.1f}%")
    
    return num_passed == num_total


def main():
    parser = argparse.ArgumentParser(description='Run BEVFormer tests')
    parser.add_argument('--mode', choices=['all', 'unit', 'functional', 'smoke'], 
                       default='all', help='Test mode to run')
    parser.add_argument('--verbose', action='store_true', help='Verbose output')
    
    args = parser.parse_args()
    
    print("\n" + "=" * 80)
    print("BEVFORMER MAP RECONSTRUCTION - TEST SUITE")
    print("=" * 80)
    print(f"Mode: {args.mode}")
    
    results = []
    
    if args.mode == 'smoke':
        smoke_result = run_quick_smoke_test()
        results.append(("Smoke Test", smoke_result))
    
    elif args.mode == 'unit':
        results.extend(run_unit_tests())
    
    elif args.mode == 'functional':
        results.extend(run_functional_tests())
    
    elif args.mode == 'all':
        # Run smoke test first
        smoke_result = run_quick_smoke_test()
        results.append(("Smoke Test", smoke_result))
        
        if not smoke_result:
            print("\n⚠️  Smoke test failed, skipping remaining tests")
        else:
            # Run unit tests
            results.extend(run_unit_tests())
            
            # Run functional tests
            results.extend(run_functional_tests())
    
    # Print summary
    success = print_summary(results)
    
    if success:
        print("\n🎉 All tests passed!")
        return 0
    else:
        print("\n⚠️  Some tests failed")
        return 1


if __name__ == '__main__':
    sys.exit(main())
