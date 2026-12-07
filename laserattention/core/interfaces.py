import abc
from enum import Enum
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Union, Tuple, Any
import numpy as np
from PIL import Image


Coordinates = np.ndarray
BinaryMask = np.ndarray
PointCloud = np.ndarray # Shape (H, W, 3) or (N, 3)


class CoordinateFormat(Enum):
    # Absolute Pixel Values
    YX_PIXEL = "YX_pixel"        # e.g., [250.0, 400.0]
    XYZ_POS = "XYZ_POS"          # e.g., [250.0, 400.0, 1200.5]


@dataclass
class KeypointSample:
    image_id: str
    image: Union[np.ndarray, Image.Image]
    gt_mask: BinaryMask  # Shape (H, W)

    # Optional 3D Context
    point_cloud: Optional[PointCloud] = None

    text_prompt: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class ModelPrediction:
    sample_id: str
    pred_keypoints: np.ndarray   # The raw output
    coord_format: CoordinateFormat
    raw_text_output: str
    confidence_scores: Optional[np.ndarray] = None
    inference_time: Optional[float] = 0.0
    response_to_human: Optional[str] = None

    def get_coords_for_metric(self, image_size: Tuple[int, int]) -> np.ndarray:
        """
        Prepares coordinates.
        If 2D, scales to pixels.
        If 3D, returns RAW 3D coordinates (Metric must handle mapping via Point Cloud).
        """
        w, h = image_size
        coords = self.pred_keypoints.copy()

        # If it is 3D, we CANNOT convert to pixels here.
        # We must return it raw so the Metric can use the KDTree.
        if self.coord_format in [CoordinateFormat.XYZ_POS, CoordinateFormat.XYZ_NORM]:
            return coords

        # 2D Scaling Logic (Only if we are already in 2D)
        scale_x, scale_y = 1.0, 1.0

        if self.coord_format == CoordinateFormat.XY_NORM:
            scale_x, scale_y = w, h
        elif self.coord_format == CoordinateFormat.XY_100:
            scale_x, scale_y = w / 100.0, h / 100.0
        elif self.coord_format == CoordinateFormat.XY_1000:
            scale_x, scale_y = w / 1000.0, h / 1000.0

        # Apply Scaling
        coords[:, 0] *= scale_x
        coords[:, 1] *= scale_y

        return coords

    def __str__(self) -> str:
        return (f"ModelPrediction(sample_id={self.sample_id}, "
                f"pred_keypoints={self.pred_keypoints}, "
                f"coord_format={self.coord_format}, "
                f"response_to_human='{self.response_to_human}', "
                f"num_keypoints={len(self.pred_keypoints)})")
class BaseVLM(abc.ABC):
    @abc.abstractmethod
    def generate(self, messages: List[Dict], img_np: Optional[np.ndarray] = None) -> str:
        """
        Args:
            messages: OpenAI-style list of dicts [{'role': 'user', 'content': '...'}, ...]
            img_np: Image as numpy array (H, W, C)
        Returns:
            str: The generated text response.
        """
        pass

class BaseParser(abc.ABC):
    @abc.abstractmethod
    def parse(self, raw_text: str) -> Tuple[Coordinates, CoordinateFormat]:
        pass

class BaseMetric(abc.ABC):
    @abc.abstractmethod
    def update(self, prediction: ModelPrediction, ground_truth: KeypointSample) -> None:
        pass

    @abc.abstractmethod
    def compute(self) -> Dict[str, float]:
        pass

    @abc.abstractmethod
    def reset(self) -> None:
        pass