# BEVFormer Map Data Format

This document describes the data format used for training the BEVFormer map reconstruction model.

## Overview

The dataset consists of multi-camera driving sequences paired with HD map ground truth from Lanelet2 maps. Data is organized to enable efficient loading during training:

- **Maps** are preprocessed once and shared across multiple trajectories
- **Trajectories** contain camera images and ego poses from ROS2 bags
- **Spatial queries** use lanelet2's R-tree index for O(log N) performance

## Directory Structure

```
/data_root/
├── index.json                          # Master index linking trajectories to maps
├── maps/
│   └── {map_hash}/                     # 16-char hex hash of .osm content
│       ├── map_info.json               # Projector settings, original path
│       └── resampled_lanelets.pkl      # Pre-resampled boundary data
└── trajectories/
    └── {trajectory_name}/              # Sanitized bag name
        ├── trajectory.json             # Poses, camera configs, frame list
        └── images/
            ├── frame_000000_camera_front.jpg
            ├── frame_000000_camera_left.jpg
            └── ...
```

## File Formats

### index.json

Master index tracking all maps and trajectories in the dataset.

```json
{
  "maps": {
    "abc123def456ghij": {
      "original_path": "/path/to/lanelet2_map.osm",
      "created": "2025-01-08T12:00:00",
      "num_lanelets": 1234
    }
  },
  "trajectories": {
    "bag_2025-01-08_drive01": {
      "map_hash": "abc123def456ghij",
      "num_frames": 500,
      "path": "trajectories/bag_2025-01-08_drive01"
    }
  }
}
```

### maps/{hash}/map_info.json

Stores projector settings needed to reload the original lanelet2 map with correct coordinates.

```json
{
  "original_path": "/path/to/lanelet2_map.osm",
  "created": "2025-01-08T12:00:00",
  "num_lanelets": 1234,
  "lane_point_number": 20,
  "projector_info": {
    "projector_type": "MGRS",
    "mgrs_grid": "54SUE"
  }
}
```

**Supported Projector Types:**
- `MGRS`: Military Grid Reference System (common in Autoware)
- `LOCAL_CARTESIAN_UTM`: UTM with lat/lon origin
- `TRANSVERSE_MERCATOR`: Transverse Mercator projection
- `LOCAL_CARTESIAN`: Local Cartesian projection

### maps/{hash}/resampled_lanelets.pkl

Pre-resampled lanelet boundaries stored as a pickle dictionary.

```python
{
    lanelet_id: {
        'left_bound': np.ndarray,      # (N, 3) float32 - left boundary points [x, y, z]
        'right_bound': np.ndarray,     # (N, 3) float32 - right boundary points [x, y, z]
        'center_line': np.ndarray,     # (N, 3) float32 - center line points [x, y, z]
        'subtype': int,                # Encoded lanelet type (see below)
        'location': int,               # Encoded location (urban/nonurban/private)
        'turn_direction': int,         # 0=straight, 1=left, 2=right
        'speed_limit': float,          # Normalized to [0, 1] (divide by 100 km/h)
    },
    ...
}
```

**Lanelet Type Encoding:**
| Code | Type |
|------|------|
| 0 | road |
| 1 | private |
| 2 | highway |
| 3 | play_street |
| 4 | emergency_lane |
| 5 | bus_lane |
| 6 | bicycle_lane |
| 7 | exit |
| 8 | walkway |
| 9 | shared_walkway |
| 10 | crosswalk |
| 11 | stairs |
| 12 | road_shoulder |
| 13 | pedestrian_lane |
| 14 | bicycle_lane |
| 15 | none/unknown |

### trajectories/{name}/trajectory.json

Contains all metadata for a driving sequence.

```json
{
  "metadata": {
    "bag_path": "/original/path/to/bag.db3",
    "map_path": "/original/path/to/lanelet2_map.osm",
    "map_hash": "abc123def456ghij",
    "created": "2025-01-08T12:00:00",
    "camera_names": [
      "camera_front",
      "camera_front_left",
      "camera_front_right",
      "camera_left",
      "camera_right",
      "camera_back"
    ],
    "camera_configs": {
      "camera_front": {
        "intrinsics": {
          "K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
          "D": [k1, k2, p1, p2, k3],
          "width": 1920,
          "height": 1080
        },
        "extrinsics": {
          "camera_to_base_link": [
            [r11, r12, r13, tx],
            [r21, r22, r23, ty],
            [r31, r32, r33, tz],
            [0, 0, 0, 1]
          ]
        }
      },
      ...
    }
  },
  "frames": [
    {
      "frame_id": 0,
      "timestamp": 1704672000.123456,
      "ego_pose": {
        "transform": [
          [r11, r12, r13, tx],
          [r21, r22, r23, ty],
          [r31, r32, r33, tz],
          [0, 0, 0, 1]
        ],
        "position": {"x": 123.45, "y": 678.90, "z": 0.5},
        "orientation": {"x": 0, "y": 0, "z": 0.707, "w": 0.707}
      },
      "camera_images": {
        "camera_front": "frame_000000_camera_front.jpg",
        "camera_front_left": "frame_000000_camera_front_left.jpg",
        ...
      }
    },
    ...
  ]
}
```

## Coordinate Systems

### Map Frame
- Origin: Defined by the map projector (MGRS grid origin, UTM zone origin, etc.)
- Units: Meters
- All lanelet boundaries are stored in this frame

### Ego Frame (Vehicle Frame)
- Origin: Vehicle base_link (typically rear axle center)
- X: Forward
- Y: Left  
- Z: Up
- The dataset transforms map elements to ego frame at training time

### Camera Frame
- Origin: Camera optical center
- Z: Forward (optical axis)
- X: Right
- Y: Down
- Extrinsics define camera-to-base_link transformation

## Usage

### Loading the Dataset

```python
from data.dataset import BEVMapDataset, collate_fn
from data.transforms import BEVMapTransforms
from torch.utils.data import DataLoader

# Create dataset
dataset = BEVMapDataset(
    data_path='/path/to/data_root',
    transform=BEVMapTransforms(image_size=(360, 640), training=True),
    max_map_elements=100,
    bev_range=(-50.0, 50.0),  # meters
)

# Create dataloader
dataloader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    num_workers=4,
    collate_fn=collate_fn,
)

# Iterate
for batch in dataloader:
    images = batch['images']              # (B, num_cameras, 3, H, W)
    intrinsics = batch['camera_intrinsics']  # (B, num_cameras, 3, 3)
    extrinsics = batch['camera_extrinsics']  # (B, num_cameras, 4, 4)
    map_elements = batch['map_elements']   # Dict with ground truth
```

### Loading Map Data Directly

```python
from data.map_loader import load_resampled_map, get_map_statistics

# Load map with R-tree for spatial queries
lanelet_map, resampled = load_resampled_map(
    map_hash='abc123def456ghij',
    data_root='/path/to/data_root'
)

# Query lanelets in a bounding box (O(log N))
import lanelet2
bbox = lanelet2.core.BoundingBox2d(
    lanelet2.core.BasicPoint2d(-50, -50),
    lanelet2.core.BasicPoint2d(50, 50)
)
nearby = lanelet_map.laneletLayer.search(bbox)

# Access pre-resampled boundaries
for ll in nearby:
    if ll.id in resampled:
        left_bound = resampled[ll.id]['left_bound']  # (N, 3) numpy array
        right_bound = resampled[ll.id]['right_bound']
        
# Get map statistics
stats = get_map_statistics('abc123def456ghij', '/path/to/data_root')
print(f"Map has {stats['num_lanelets']} lanelets")
```

## Ground Truth Format

Each training sample includes map elements in ego frame:

```python
map_elements = {
    'boundary_points': torch.Tensor,    # (max_elements, 40, 3) - concatenated [left; right]
    'boundary_mask': torch.Tensor,      # (max_elements, 40) - valid point mask
    'element_mask': torch.Tensor,       # (max_elements,) - valid element mask
    'subtypes': torch.Tensor,           # (max_elements,) - lanelet type codes
    'turn_directions': torch.Tensor,    # (max_elements,) - turn direction codes
    'speed_limits': torch.Tensor,       # (max_elements,) - normalized speed limits
}
```

The boundary points are concatenated: first 20 points are left boundary, next 20 are right boundary (configurable via `lane_point_number` during preprocessing).

## Data Extraction

Data is extracted from ROS2 bags using `extract_bags/multi_camera_map_extractor.py`:

```bash
python multi_camera_map_extractor.py \
    --bag_path /path/to/bag.db3 \
    --map_path /path/to/lanelet2_map.osm \
    --sensor_config_dir /path/to/sensor_kit/config \
    --camera_info_dir /path/to/camera_info \
    --output_dir /path/to/output \
    --downsample 2  # Extract every 2nd frame
```

The extractor:
1. Computes map content hash for deduplication
2. Preprocesses and stores resampled lanelet data (once per map)
3. Extracts synchronized camera images and ego poses
4. Updates the master index.json

## Performance Notes

- **Map Caching**: Maps are preloaded during `BEVMapDataset.__init__()` so worker processes inherit them via fork
- **R-tree Queries**: Spatial queries are O(log N) using lanelet2's built-in index
- **Pre-resampled Data**: Boundary points are pre-computed, avoiding runtime resampling
- **Pickle Format**: Used for resampled data as it's ~10x faster than JSON for numpy arrays

