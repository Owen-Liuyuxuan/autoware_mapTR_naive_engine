"""Checkpoint loading utilities for BEVFormer map model"""

import torch
from typing import Dict, Any, Tuple, Optional


# Deprecated config keys from old architecture
DEPRECATED_CONFIG_KEYS = [
    'decoder_type',
    'sca_aggregation_mode', 
    'sca_input_img_h',
    'sca_input_img_w',
    'sca_num_heads',
    'sca_num_points',
    'sca_num_ref_heights',
]

# Deprecated state dict key patterns from old architecture
DEPRECATED_STATE_PATTERNS = [
    'spatial_cross_attention',
]


def clean_model_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Remove deprecated config keys from model configuration.
    
    Args:
        config: Model configuration dictionary
    
    Returns:
        Cleaned configuration dictionary
    """
    cleaned = config.copy()
    for key in DEPRECATED_CONFIG_KEYS:
        cleaned.pop(key, None)
    return cleaned


def filter_state_dict(state_dict: Dict[str, torch.Tensor], verbose: bool = True) -> Dict[str, torch.Tensor]:
    """
    Filter out deprecated keys from state dictionary.
    
    Args:
        state_dict: Model state dictionary
        verbose: Whether to print info about filtered keys
    
    Returns:
        Filtered state dictionary
    """
    deprecated_keys = []
    for key in state_dict.keys():
        for pattern in DEPRECATED_STATE_PATTERNS:
            if pattern in key:
                deprecated_keys.append(key)
                break
    
    if deprecated_keys and verbose:
        print(f"Note: Filtering out {len(deprecated_keys)} deprecated keys from checkpoint.")
        print(f"  (These are from old 'spatial_cross_attention' module, no longer used)")
    
    filtered = {k: v for k, v in state_dict.items() if k not in deprecated_keys}
    return filtered


def load_checkpoint(
    checkpoint_path: str,
    device: Optional[torch.device] = None,
    verbose: bool = True
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    """
    Load checkpoint with proper handling of deprecated keys.
    
    Args:
        checkpoint_path: Path to checkpoint file
        device: Device to load checkpoint to
        verbose: Whether to print loading info
    
    Returns:
        Tuple of (cleaned_config, filtered_state_dict)
    """
    if device is None:
        device = torch.device('cpu')
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Extract and clean config
    if 'model_config' in checkpoint:
        config = clean_model_config(checkpoint['model_config'])
    else:
        # Fallback to defaults if no config in checkpoint
        args = checkpoint.get('args', {})
        config = {
            'backbone': args.get('backbone', 'resnet50'),
            'pretrained_backbone': args.get('pretrained', True),
            'bev_h': args.get('bev_h', 200),
            'bev_w': args.get('bev_w', 200),
            'bev_range': (-args.get('bev_range', 50.0), args.get('bev_range', 50.0)),
            'embed_dim': args.get('embed_dim', 256),
            'num_map_queries': args.get('num_queries', 100),
            'decoder_num_layers': args.get('decoder_layers', 6),
            'num_cameras': args.get('num_cameras', 11),
        }
    
    # Extract and filter state dict
    state_dict = checkpoint['model_state_dict']
    state_dict = filter_state_dict(state_dict, verbose=verbose)
    
    return config, state_dict, checkpoint


def load_model_from_checkpoint(
    checkpoint_path: str,
    model_class,
    device: Optional[torch.device] = None,
    verbose: bool = True
):
    """
    Load model from checkpoint with proper handling of deprecated keys.
    
    Args:
        checkpoint_path: Path to checkpoint file
        model_class: Model class or builder function
        device: Device to load model to
        verbose: Whether to print loading info
    
    Returns:
        Tuple of (model, config, full_checkpoint)
    """
    config, state_dict, checkpoint = load_checkpoint(checkpoint_path, device, verbose)
    
    # Build model
    model = model_class(**config) if isinstance(model_class, type) else model_class(config)
    
    # Load state dict
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    
    if verbose:
        if missing_keys:
            print(f"Warning: Missing keys in checkpoint: {missing_keys}")
        if unexpected_keys:
            print(f"Warning: Unexpected keys in checkpoint: {unexpected_keys}")
    
    return model, config, checkpoint


