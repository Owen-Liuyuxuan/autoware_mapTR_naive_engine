"""Visualization and evaluation script for BEVFormer map reconstruction"""

import torch
import argparse
from pathlib import Path
import json
from tqdm import tqdm

from models.bevformer_map_model import build_bevformer_map_predictor
from data.dataset import BEVMapDataset, collate_fn
from data.transforms import BEVMapTransforms
from utils.visualization import visualize_bev_prediction, create_bev_overlay
from utils.metrics import (
    compute_chamfer_distance,
    compute_boundary_accuracy,
    compute_boundary_iou,
    compute_semantic_accuracy,
    compute_speed_limit_mae,
)
from config import ModelConfig


def evaluate(args):
    """Run evaluation and generate visualizations"""
    
    # Load model configuration
    print("Loading model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Default model config
    model_config = ModelConfig()
    
    # If checkpoint provided, try to load config from it
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location=device)
        
        # Try to load model config from checkpoint
        if 'model_config' in checkpoint:
            # If config was saved as dict, reconstruct ModelConfig
            config_dict = checkpoint['model_config']
            if isinstance(config_dict, dict):
                # Remove deprecated config keys if present
                config_dict.pop('decoder_type', None)
                config_dict.pop('sca_aggregation_mode', None)
                config_dict.pop('sca_input_img_h', None)
                config_dict.pop('sca_input_img_w', None)
                config_dict.pop('sca_num_heads', None)
                config_dict.pop('sca_num_points', None)
                config_dict.pop('sca_num_ref_heights', None)
                model_config = ModelConfig(**config_dict)
            else:
                model_config = config_dict
            print("Loaded model configuration from checkpoint")
        else:
            print("Warning: Checkpoint does not contain model config, using defaults")
        
        # Build model with loaded config
        model = build_bevformer_map_predictor(model_config)
        
        # Check if checkpoint contains deprecated spatial_cross_attention weights
        state_dict = checkpoint['model_state_dict']
        sca_keys = [k for k in state_dict.keys() if 'spatial_cross_attention' in k]
        
        if sca_keys:
            print(f"\nNote: Checkpoint contains {len(sca_keys)} deprecated 'spatial_cross_attention' weights.")
            print("These will be ignored. The model was trained with DirectCrossAttentionDecoder.")
            # Filter out deprecated keys
            state_dict = {k: v for k, v in state_dict.items() if 'spatial_cross_attention' not in k}
        
        # Load state dict (strict=False to handle any minor mismatches)
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        if missing_keys:
            print(f"Warning: Missing keys in checkpoint: {missing_keys}")
        if unexpected_keys:
            print(f"Warning: Unexpected keys in checkpoint: {unexpected_keys}")
        print(f"Loaded model weights from {args.checkpoint}")
    else:
        # Use default config
        print("Warning: No checkpoint provided, using default model configuration")
        model = build_bevformer_map_predictor(model_config)
    
    model = model.to(device)
    model.eval()
    
    # Load dataset
    print("Loading dataset...")
    transform = BEVMapTransforms(training=False, image_size=(360, 640))
    dataset = BEVMapDataset(
        data_json_path=args.data_json,
        transform=transform,
        training=False,
    )
    
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        collate_fn=collate_fn,
    )
    
    # Evaluation metrics
    metrics = {
        'chamfer_distance': [],
        'boundary_iou': [],
        'precision': [],
        'recall': [],
        'f1': [],
        'subtype_acc': [],
        'turn_acc': [],
        'speed_mae': [],
    }
    
    # Create output directory
    vis_dir = Path(args.output_dir)
    vis_dir.mkdir(parents=True, exist_ok=True)
    
    print("Evaluating...")
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader)):
            if args.max_samples and batch_idx >= args.max_samples:
                break
            
            # Move to device
            images = batch['images'].to(device)
            camera_intrinsics = batch['camera_intrinsics'].to(device)
            camera_extrinsics = batch['camera_extrinsics'].to(device)
            map_elements = {k: v.to(device) for k, v in batch['map_elements'].items()}
            
            # Forward pass
            predictions = model(images, camera_intrinsics, camera_extrinsics)
            
            # Compute metrics
            # 1. Chamfer distance
            chamfer = compute_chamfer_distance(
                predictions['boundary_points'],
                map_elements['boundary_points']
            )
            metrics['chamfer_distance'].append(chamfer.mean().item())
            
            # 2. Boundary IoU (rasterization-based)
            if args.compute_iou:
                boundary_iou = compute_boundary_iou(
                    predictions['boundary_points'],
                    map_elements['boundary_points'],
                    grid_size=200,
                    bev_range=100.0
                )
                metrics['boundary_iou'].append(boundary_iou.mean().item())
            
            # 3. Precision, Recall, F1
            precision, recall, f1 = compute_boundary_accuracy(
                predictions['boundary_points'],
                map_elements['boundary_points'],
                threshold=2.0
            )
            metrics['precision'].append(precision.mean().item())
            metrics['recall'].append(recall.mean().item())
            metrics['f1'].append(f1.mean().item())
            
            # 4. Semantic accuracy
            semantic_acc = compute_semantic_accuracy(
                predictions['subtypes_logits'],
                map_elements['subtypes'],
                predictions['turn_directions_logits'],
                map_elements['turn_directions'],
                map_elements['element_mask'],
            )
            metrics['subtype_acc'].append(semantic_acc['subtype_acc'])
            metrics['turn_acc'].append(semantic_acc['turn_acc'])
            
            # 5. Speed limit MAE
            speed_mae = compute_speed_limit_mae(
                predictions['speed_limits'],
                map_elements['speed_limits'],
                map_elements['element_mask'],
            )
            metrics['speed_mae'].append(speed_mae)
            
            # Visualize every N samples
            if batch_idx % args.vis_interval == 0:
                save_path = vis_dir / f'prediction_{batch_idx:04d}.png'
                create_bev_overlay(
                    predictions,
                    map_elements,
                    batch_idx=0,
                    save_path=str(save_path),
                    bev_range=50.0,
                )
    
    # Compute average metrics
    avg_metrics = {k: sum(v) / len(v) if v else 0.0 for k, v in metrics.items()}
    
    # Print results
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(f"Chamfer Distance:    {avg_metrics['chamfer_distance']:.3f} m")
    if 'boundary_iou' in avg_metrics and avg_metrics['boundary_iou'] > 0:
        print(f"Boundary IoU:        {avg_metrics['boundary_iou']:.3f}")
    print(f"Precision:           {avg_metrics['precision']:.3f}")
    print(f"Recall:              {avg_metrics['recall']:.3f}")
    print(f"F1 Score:            {avg_metrics['f1']:.3f}")
    print(f"Subtype Accuracy:    {avg_metrics['subtype_acc']:.3f}")
    print(f"Turn Accuracy:       {avg_metrics['turn_acc']:.3f}")
    print(f"Speed Limit MAE:     {avg_metrics['speed_mae']:.3f}")
    print("=" * 60)
    
    # Save metrics
    metrics_file = vis_dir / 'metrics.json'
    with open(metrics_file, 'w') as f:
        json.dump(avg_metrics, f, indent=2)
    
    print(f"\nMetrics saved to {metrics_file}")
    print(f"Visualizations saved to {vis_dir}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate BEVFormer Map Predictor')
    parser.add_argument('--data_json', type=str, required=True,
                        help='Path to extracted_data.json')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint')
    parser.add_argument('--output_dir', type=str, default='evaluation_outputs',
                        help='Output directory for visualizations')
    parser.add_argument('--vis_interval', type=int, default=10,
                        help='Visualize every N samples')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Maximum number of samples to evaluate')
    parser.add_argument('--compute_iou', action='store_true',
                        help='Compute boundary IoU (slower but more accurate)')
    
    args = parser.parse_args()
    evaluate(args)


if __name__ == '__main__':
    main()

