import logging
import numpy as np
from typing import Optional, Tuple

# LaserAttention imports
from laserattention.models.robopoint_model import RoboPointModel
from laserattention.core.interfaces import ModelPrediction, CoordinateFormat

logger = logging.getLogger(__name__)

class RoboPointPipeline:
    def __init__(
        self,
        model_path: str = "wentao-yuan/robopoint-v1-vicuna-v1.5-13b",
        device: str = "cuda",
        debug: bool = False,
        **kwargs
    ):
        self.debug = debug
        self.model = RoboPointModel(model_path=model_path, device=device, **kwargs)

    def predict(
        self,
        prompt: str,
        img_cv: np.ndarray,
        is_random_sampling: bool = False
    ) -> Optional[ModelPrediction]:

        # A. Get 2D Candidates (List of Points)
        # RoboPoint returns (N, 2) array of pixels [x, y]
        candidates_2d = self.model.predict(query=prompt, image=img_cv)

        if len(candidates_2d) == 0:
            logger.warning("RoboPoint failed to detect any points.")
            return None

        # B. Apply Selection Strategy (Random vs Median)
        if is_random_sampling:
            idx = np.random.randint(0, candidates_2d.shape[0])
            target_2d = candidates_2d[idx]
            logger.info(f"[RANDOM] Selected point index {idx}: {target_2d}")
        else:
            median_pt, target_2d = self._nearest_median_point(candidates_2d)
            logger.info(f"[MEDIAN] Computed Median: {median_pt}")
            logger.info(f"[MEDIAN] Selected Nearest: {target_2d}")


        point_2d = np.array([target_2d[0], target_2d[1]])  # Convert to [y, x]

        return ModelPrediction(
            sample_id="robopoint_run",
            pred_keypoints=np.array(point_2d),
            coord_format=CoordinateFormat.YX_PIXEL,
            raw_text_output=str(candidates_2d)
        )

    def _nearest_median_point(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculates the geometric median of the points and selects the specific
        candidate point that is closest to that median.
        """
        # Step 1: Coordinate-wise median
        median_point = np.median(pts, axis=0)

        # Step 2: Compute Euclidean distance of every point to the median
        dists = np.linalg.norm(pts - median_point, axis=1)

        # Step 3: Pick the nearest point
        nearest_point = pts[np.argmin(dists)]

        return median_point, nearest_point