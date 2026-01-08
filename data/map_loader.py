"""Map Loading Utilities for BEVFormer Dataset

This module handles loading preprocessed map data for training:
- Loading lanelet2 maps with correct projector settings
- Loading pre-resampled boundary data from pickle files
- Creating projector instances from serialized settings

The preprocessing is done by extract_bags/map_preprocessor/ during data extraction.
This module only handles loading the preprocessed data.

Data Format:
    /data_root/
    ├── maps/{hash}/
    │   ├── map_info.json      # Projector settings, original path
    │   └── resampled_lanelets.pkl  # Pre-resampled boundaries
    └── index.json
"""

import os
import json
import pickle
from typing import Dict, Any, Tuple

import lanelet2
from lanelet2.projection import UtmProjector


# ============================================================================
# Lanelet Attribute Mappings (shared with extract_bags/map_preprocessor)
# ============================================================================

LANELET_TYPE_MAPPING = {
    "road": 0,
    "private": 1,
    "highway": 2,
    "play_street": 3,
    "emergency_lane": 4,
    "bus_lane": 5,
    "bicycle_lane": 6,
    "exit": 7,
    "walkway": 8,
    "shared_walkway": 9,
    "crosswalk": 10,
    "stairs": 11,
    "road_shoulder": 12,
    "pedestrian_lane": 13,
    "bicycle_lane": 14,
    "none": 15,
}

LANELET_LOCATION_MAPPING = {
    "urban": 0, 
    "nonurban": 1, 
    "private": 2, 
    "none": 3
}

LANELET_TURN_DIRECTION_MAPPING = {
    "straight": 0, 
    "left": 1, 
    "right": 2
}


# ============================================================================
# Projector Utilities
# ============================================================================

def _get_projector_from_dict(projector_info_dict: Dict) -> Any:
    """
    Create a lanelet2 projector from serialized projector info.
    
    Supports the following projector types:
    - LOCAL_CARTESIAN_UTM: UTM projection with lat/lon origin
    - MGRS: Military Grid Reference System projection
    - TRANSVERSE_MERCATOR: Transverse Mercator projection  
    - LOCAL_CARTESIAN: Local Cartesian projection
    
    Args:
        projector_info_dict: Dictionary with projector settings from map_info.json
        
    Returns:
        lanelet2 projector instance
        
    Note:
        MGRS and TRANSVERSE_MERCATOR require autoware_lanelet2_extension_python.
        If not available, falls back to UTM projector.
    """
    projector_type = projector_info_dict.get("projector_type")
    origin_data = projector_info_dict.get("map_origin", {})
    
    if projector_type == "LOCAL_CARTESIAN_UTM":
        position = lanelet2.GPSPoint(
            origin_data.get("latitude", 0.0),
            origin_data.get("longitude", 0.0),
            origin_data.get("altitude", 0.0),
        )
        origin = lanelet2.io.Origin(position)
        return UtmProjector(origin)
    
    elif projector_type == "MGRS":
        try:
            from autoware_lanelet2_extension_python.projection import MGRSProjector
            projector = MGRSProjector(lanelet2.io.Origin(0, 0))
            projector.setMGRSCode(projector_info_dict.get("mgrs_grid", ""))
            return projector
        except ImportError:
            print("Warning: autoware_lanelet2_extension_python not available, using UTM projector")
            return UtmProjector(lanelet2.io.Origin(0.0, 0.0))
    
    elif projector_type == "TRANSVERSE_MERCATOR":
        try:
            from autoware_lanelet2_extension_python.projection import TransverseMercatorProjector
            position = lanelet2.core.GPSPoint(
                origin_data.get("latitude", 0.0),
                origin_data.get("longitude", 0.0),
                origin_data.get("altitude", 0.0),
            )
            origin = lanelet2.Origin(position)
            return TransverseMercatorProjector(origin)
        except ImportError:
            print("Warning: autoware_lanelet2_extension_python not available, using UTM projector")
            return UtmProjector(lanelet2.io.Origin(0.0, 0.0))
    
    elif projector_type == "LOCAL_CARTESIAN":
        position = lanelet2.core.GPSPoint(
            origin_data.get("latitude", 0.0),
            origin_data.get("longitude", 0.0),
            origin_data.get("altitude", 0.0),
        )
        origin = lanelet2.io.Origin(position)
        return lanelet2.projection.LocalCartesianProjector(origin)
    
    else:
        # Default fallback
        print(f"Warning: Unknown projector type '{projector_type}', using UTM projector")
        return UtmProjector(lanelet2.io.Origin(0.0, 0.0))


# ============================================================================
# Map Loading Functions
# ============================================================================

def load_map_info(map_hash: str, data_root: str) -> Dict:
    """
    Load map info JSON for a given map hash.
    
    Args:
        map_hash: Map content hash (16-character hex string)
        data_root: Root data directory containing maps/ folder
        
    Returns:
        Dictionary containing:
        - original_path: Original .osm file path
        - created: ISO timestamp when map was preprocessed
        - num_lanelets: Number of lanelets in the map
        - lane_point_number: Points per resampled boundary
        - projector_info: Projector settings for loading
        
    Raises:
        FileNotFoundError: If map_info.json doesn't exist
    """
    map_info_path = os.path.join(data_root, 'maps', map_hash, 'map_info.json')
    with open(map_info_path, 'r') as f:
        return json.load(f)


def load_resampled_map(
    map_hash: str,
    data_root: str
) -> Tuple[Any, Dict]:
    """
    Load lanelet2 map (for R-tree queries) and resampled data (for boundaries).
    
    This function loads both:
    1. The original lanelet2 map with correct projector (for spatial queries via R-tree)
    2. The preprocessed resampled data as numpy arrays (for fast boundary access)
    
    The R-tree spatial index enables O(log N) queries for finding lanelets
    near a given position, which is critical for real-time training performance.
    
    Args:
        map_hash: Map content hash (16-character hex string)
        data_root: Root data directory containing maps/ folder
        
    Returns:
        Tuple of:
        - lanelet2.LaneletMap: The loaded map with R-tree spatial index
        - Dict: Resampled lanelet data keyed by lanelet ID
        
        Each resampled lanelet contains:
        - left_bound: np.ndarray (N, 3) left boundary points
        - right_bound: np.ndarray (N, 3) right boundary points
        - center_line: np.ndarray (N, 3) center line points
        - subtype: int (encoded lanelet type)
        - location: int (encoded location type)
        - turn_direction: int (0=straight, 1=left, 2=right)
        - speed_limit: float (normalized to [0, 1])
        
    Raises:
        FileNotFoundError: If map files don't exist
        
    Example:
        >>> lanelet_map, resampled = load_resampled_map("abc123def456", "/data/extracted")
        >>> # Query nearby lanelets using R-tree
        >>> nearby = lanelet_map.laneletLayer.search(bounding_box)
        >>> # Get pre-resampled boundaries for a lanelet
        >>> boundaries = resampled[lanelet.id]
    """
    map_dir = os.path.join(data_root, 'maps', map_hash)
    
    # Load map info
    map_info = load_map_info(map_hash, data_root)
    
    # Load lanelet2 map with correct projector
    projector = _get_projector_from_dict(map_info['projector_info'])
    lanelet_map = lanelet2.io.load(map_info['original_path'], projector)
    
    # Load resampled data
    pickle_path = os.path.join(map_dir, 'resampled_lanelets.pkl')
    with open(pickle_path, 'rb') as f:
        resampled = pickle.load(f)
    
    return lanelet_map, resampled


def get_map_statistics(map_hash: str, data_root: str) -> Dict[str, Any]:
    """
    Get statistics about a preprocessed map.
    
    Useful for debugging and validation.
    
    Args:
        map_hash: Map content hash
        data_root: Root data directory
        
    Returns:
        Dictionary with map statistics:
        - num_lanelets: Total number of lanelets
        - subtype_counts: Count of each lanelet subtype
        - avg_points_per_boundary: Average points per boundary
    """
    map_info = load_map_info(map_hash, data_root)
    
    pickle_path = os.path.join(data_root, 'maps', map_hash, 'resampled_lanelets.pkl')
    with open(pickle_path, 'rb') as f:
        resampled = pickle.load(f)
    
    # Count subtypes
    subtype_counts = {}
    total_points = 0
    
    for lanelet_id, data in resampled.items():
        subtype = data['subtype']
        subtype_counts[subtype] = subtype_counts.get(subtype, 0) + 1
        total_points += len(data['left_bound']) + len(data['right_bound'])
    
    return {
        'num_lanelets': len(resampled),
        'subtype_counts': subtype_counts,
        'avg_points_per_boundary': total_points / (2 * len(resampled)) if resampled else 0,
        'original_path': map_info.get('original_path'),
        'created': map_info.get('created'),
    }

