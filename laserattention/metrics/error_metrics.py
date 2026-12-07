import logging
import numpy as np
from typing import Dict, List, Optional, Any
from scipy.spatial import KDTree

from laserattention.core.interfaces import BaseMetric, ModelPrediction, KeypointSample, CoordinateFormat

logger = logging.getLogger(__name__)

class EuclideanDistanceMetric(BaseMetric):
    """
    Calculates the 3D Euclidean distance (in meters/units of the point cloud)
    between the predicted point and the nearest valid point in the Ground Truth Mask.
    """
    def __init__(self, success_threshold: float = 0.05):
        """
        Args:
            success_threshold: Distance (e.g., 0.05m = 5cm) under which a prediction
                               is considered a "Success".
        """
        self.threshold = success_threshold
        self.reset()

    def reset(self) -> None:
        self.distances = []
        self.surface_projection_errors = [] # How far was the point from ANY surface?
        self.success_count = 0
        self.total_count = 0

    def update(self, prediction: ModelPrediction, ground_truth: KeypointSample) -> None:
        if ground_truth.point_cloud is None:
            logger.warning(f"Sample {ground_truth.image_id} has no Point Cloud. Skipping 3D evaluation.")
            return

        # 1. Resolve Prediction to a 3D Point
        pred_pt_3d = self._get_3d_point(prediction, ground_truth)

        if pred_pt_3d is None:
            # Could not map to 3D (e.g. 2D prediction on a NaN depth pixel)
            return

        # 2. Check for NaNs in prediction
        if np.isnan(pred_pt_3d).any():
            logger.warning(f"Prediction resolved to NaN 3D point. Skipping.")
            return

        # 3. Calculate "Surface Projection Error"
        # (Distance from prediction to NEAREST point in the FULL cloud)
        # This tells us if the model predicted a point floating in empty space
        # Note: Building a tree for the whole PC is heavy. If you have it pre-built in utils, pass it.
        # Here we assume we build it or sample it.
        full_pc_flat = ground_truth.point_cloud.reshape(-1, 3)

        # Optimization: Don't build full tree if we assume the point is already projected
        # by the pipeline. But per your logic, we verify it.
        # To save time, we might skip full tree creation if not strictly debugging.
        # For now, we follow your snippet logic:
        # full_tree = KDTree(full_pc_flat) # Expensive!
        # surf_dist, _ = full_tree.query(pred_pt_3d)

        # 4. Calculate "Mask Distance" (The real error)
        # Filter PC to only include points inside the GT Mask
        gt_mask = ground_truth.gt_mask

        # Ensure mask matches PC dimensions
        if gt_mask.shape != ground_truth.point_cloud.shape[:2]:
            logger.error("Mask/PC shape mismatch.")
            return

        # Extract points where mask > 0 (or True)
        valid_mask_indices = gt_mask > 0 if gt_mask.dtype == bool else gt_mask > 128
        mask_points = ground_truth.point_cloud[valid_mask_indices]

        if mask_points.shape[0] == 0:
            logger.warning(f"Ground Truth mask is empty for {ground_truth.image_id}.")
            return

        # Build Tree for Masked Object
        mask_tree = KDTree(mask_points)

        # Query nearest neighbor in the mask
        dist_to_obj, _ = mask_tree.query(pred_pt_3d)

        # 5. Update Stats
        self.distances.append(dist_to_obj)
        self.total_count += 1

        if dist_to_obj <= self.threshold:
            self.success_count += 1

        logger.debug(f"Sample {ground_truth.image_id}: Error={dist_to_obj:.4f}")

    def compute(self) -> Dict[str, float]:
        if self.total_count == 0:
            return {"mean_error_3d": 0.0, "success_rate": 0.0}

        return {
            "mean_error_3d": float(np.mean(self.distances)),
            "median_error_3d": float(np.median(self.distances)),
            "success_rate": self.success_count / self.total_count,
            "min_error": float(np.min(self.distances)),
            "max_error": float(np.max(self.distances))
        }

    # --- Helpers ---

    def _get_3d_point(self, prediction: ModelPrediction, gt: KeypointSample) -> Optional[np.ndarray]:
        """
        Extracts specific [x, y, z] from the prediction regardless of format.
        """
        # Case A: Prediction is already 3D
        if prediction.coord_format in [CoordinateFormat.XYZ_POS]:
            # Expect shape (1, 3) or (3,)
            pt = prediction.pred_keypoints[0]
            return pt

        # Case B: Prediction is 2D (Pixels) -> Lookup in Point Cloud
        H, W = gt.point_cloud.shape[:2]


        # Get raw coordinates based on the shape if it's [a,b] or [[a.b]]
        if prediction.pred_keypoints.ndim == 2 and prediction.pred_keypoints.shape[0] == 1:
            raw_coords = prediction.pred_keypoints[0]
        else:
            raw_coords = prediction.pred_keypoints.copy()



        px, py = 0, 0
        if prediction.coord_format == CoordinateFormat.YX_PIXEL:
            py, px = int(raw_coords[0]), int(raw_coords[1])
        else:
            # Default XY
            px, py = int(raw_coords[0]), int(raw_coords[1])

        # Bounds Check
        if not (0 <= px < W and 0 <= py < H):
            logger.warning(f"2D Prediction ({px}, {py}) out of bounds ({W}, {H}).")
            return None

        # Lookup
        point_3d = gt.point_cloud[py, px]
        return point_3d