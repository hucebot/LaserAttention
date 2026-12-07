from .geom_utils import Point
from transformers import (
    AutoProcessor,
    CLIPSegForImageSegmentation
)
from torchvision.transforms import  InterpolationMode

import numpy as np
import torch
import cv2
from PIL import Image

BICUBIC = InterpolationMode.BICUBIC

def get_max(heatmap):
    """
    Retrieve the point with the maximum value from a heatmap.
    """
    point = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    return Point(point[1], point[0])


class Saygment:
    """
    A class to handle open-vocabulary segmentation using various vision-language models (VLMs).
    """

    def __init__(self, vlm: str = "CLIPSeg", debug: bool = True, device: str = "cuda:0", cache_dir: str = "./models/VLMs/"):
        """
        Initialize the Saygment class with the specified VLM.

        Args:
            vlm (str): The vision-language model to use. Options: "CLIPSeg", "CLIP_Surgery", "GroupViT", "Florence-2".
            debug (bool): Whether to enable debug prints.
            device (str): The device to use for computation.
            cache_dir (str): The directory to cache the models.
        """
        assert vlm in ["CLIPSeg"], "Invalid VLM specified."
        self.device = device
        self.vlm = vlm
        self.debug = debug
        self.cache_dir = cache_dir

        # Load the appropriate model
        self._load_model()

    def _load_model(self):
        """
        Load the model and processor based on the specified VLM.
        """
        loaders = {
            "CLIPSeg": self._load_clipseg,
        }
        loaders[self.vlm]()
        self.model.to(self.device)

    def _load_clipseg(self):
        if self.debug:
            print("Loading CLIPSeg model...")
        self.processor = AutoProcessor.from_pretrained(
            "CIDAS/clipseg-rd64-refined", cache_dir=self.cache_dir
        )
        self.model = CLIPSegForImageSegmentation.from_pretrained(
            "CIDAS/clipseg-rd64-refined", cache_dir=self.cache_dir
        ).to(self.device)
        if self.debug:
            print("CLIPSeg model loaded successfully.")

    def predict_clipseg(self, img: np.array, objects) -> Point:
        """
        Perform segmentation using the CLIPSeg model.
        """
        img_pil = Image.fromarray(img)
        num_objects = len(objects)
        inputs = self.processor(
            text=objects, images=[img_pil] * num_objects, padding=True, return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        predictions = outputs.logits.detach()
        predictions = predictions.unsqueeze(1) if predictions.dim() == 3 else predictions.unsqueeze(0)

        for i in range(num_objects):
            seg_heatmap = torch.sigmoid(predictions[i][0])
            seg_heatmap_resized = cv2.resize(seg_heatmap.cpu().numpy(), img_pil.size)
            self.heatmap = seg_heatmap_resized
            return get_max(self.heatmap), self.heatmap

    def predict(self, img: np.array, objects) -> Point:
        """
        Perform segmentation using the specified VLM.
        """
        methods = {
            "CLIPSeg": self.predict_clipseg,
        }
        return methods[self.vlm](img, objects)
