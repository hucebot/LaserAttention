import os
import logging
import warnings
from typing import List, Union, Tuple, Optional

import cv2
import torch
import numpy as np
from PIL import Image

# Transformers
from transformers import (
    AutoProcessor,
    CLIPSegForImageSegmentation,
    AutoModelForCausalLM,
    Owlv2ForObjectDetection,
    AutoModelForZeroShotObjectDetection
)

# Internal Imports
from laserattention.utils.geom import BoundingBox

logger = logging.getLogger(__name__)

class Yello:
    """
    Wrapper for Open Vocabulary Object Detection (GroundingDINO, Owlv2, Florence-2, CLIPSeg).
    """

    def __init__(self,
                 vlm: str = "GroundingDINO",
                 device: str = "cuda",
                 cache_dir: str = "./models_cache"):

        supported = ["CLIPSeg", "GroundingDINO", "Owlv2", "Florence-2"]
        if vlm not in supported:
            raise ValueError(f"Invalid VLM: {vlm}. Supported: {supported}")

        self.vlm = vlm
        self.device = device if torch.cuda.is_available() else "cpu"
        self.cache_dir = cache_dir

        # Load the specific model
        loader_map = {
            "GroundingDINO": self.load_groundingdino,
            "CLIPSeg": self.load_clipseg,
            "Owlv2": self.load_owlv2
        }
        loader_map[vlm]()

    def load_clipseg(self):
        logger.info("Loading CLIPSeg...")
        model_id = "CIDAS/clipseg-rd64-refined"
        self.processor = AutoProcessor.from_pretrained(model_id, cache_dir=self.cache_dir)
        self.model = CLIPSegForImageSegmentation.from_pretrained(model_id, cache_dir=self.cache_dir).to(self.device)

    def load_groundingdino(self):
        logger.info("Loading GroundingDINO...")
        model_id = "IDEA-Research/grounding-dino-base"
        self.processor = AutoProcessor.from_pretrained(model_id, cache_dir=self.cache_dir)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id, cache_dir=self.cache_dir).to(self.device)

    def load_owlv2(self):
        logger.info("Loading Owlv2...")
        model_id = "google/owlv2-base-patch16"
        self.processor = AutoProcessor.from_pretrained(model_id, cache_dir=self.cache_dir)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id, cache_dir=self.cache_dir).to(self.device)


    def predict(self, img: np.ndarray, objects: List[str]) -> List[BoundingBox]:
        """
        Main entry point for detection.
        """
        if self.vlm == "CLIPSeg":
            return self.predict_clipseg(img, objects)
        elif self.vlm == "GroundingDINO":
            return self.predict_groundingdino(img, objects)
        elif self.vlm == "Owlv2":
            return self.predict_owlv2(img, objects)
        return []

    # --- Prediction Implementations ---

    def predict_clipseg(self, img: np.ndarray, objects: List[str]) -> List[BoundingBox]:
        img_pil = Image.fromarray(img)
        inputs = self.processor(
            text=objects, images=[img_pil] * len(objects), padding=True, return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        # Handle output dimensions (binary vs multiclass shape nuances)
        preds = outputs.logits.detach()
        if preds.dim() == 2:
            preds = preds.unsqueeze(0) # Handle single object case
        if preds.dim() == 3:
             # (Batch, Height, Width) -> Add channel dim if needed, or index directly
             pass

        bbs = []
        for i, obj in enumerate(objects):
            # Sigmoid to get probability map
            prob_map = torch.sigmoid(preds[i])

            # Resize heatmap to match original image
            # Note: CLIPSeg outputs are small (e.g. 352x352), need resizing
            heatmap_resized = self._resize_heatmap(prob_map, img_pil.size)

            # Extract BB
            bbs.append(self._extract_bb_from_heatmap(heatmap_resized, obj))

        return bbs

    def predict_groundingdino(self, img: np.ndarray, objects: List[str]) -> List[BoundingBox]:
        img_pil = Image.fromarray(img)
        # GroundingDINO expects lowercase usually, dot separated
        text_prompt = ". ".join(objects) + "."

        inputs = self.processor(images=img_pil, text=text_prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        # Use target_sizes to get Pixel Coordinates directly
        target_sizes = torch.tensor([img_pil.size[::-1]], device=self.device) # (H, W)
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=0.3,
            target_sizes=target_sizes
        )[0]

        bbs = []
        for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
            if score > 0.25:
                # box is [xmin, ymin, xmax, ymax]
                box = box.cpu().numpy()
                bbs.append(BoundingBox(
                    x=box[0],
                    y=box[1],
                    width=box[2] - box[0],
                    height=box[3] - box[1],
                    class_name=label
                ))
        return bbs

    def predict_owlv2(self, img: np.ndarray, objects: List[str]) -> List[BoundingBox]:
        img_pil = Image.fromarray(img)
        # Owlv2 expects text queries as a list of lists if batching, or simple list
        inputs = self.processor(text=objects, images=img_pil, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        target_sizes = torch.tensor([img_pil.size[::-1]], device=self.device)
        results = self.processor.post_process_object_detection(
            outputs=outputs, threshold=0.1, target_sizes=target_sizes
        )[0]

        bbs = []
        # Owlv2 outputs are often redundant, we might need NMS, but simple threshold here
        for box, score, label_idx in zip(results["boxes"], results["scores"], results["labels"]):
            box = box.cpu().numpy()
            bbs.append(BoundingBox(
                x=box[0],
                y=box[1],
                width=box[2] - box[0],
                height=box[3] - box[1],
                class_name=objects[label_idx]
            ))
        return bbs

    # --- Helpers ---

    def _resize_heatmap(self, heatmap: torch.Tensor, original_size: Tuple[int, int]) -> np.ndarray:
        """
        Resizes heatmap (tensor) to original size (W, H).
        """
        heatmap_np = heatmap.cpu().numpy()
        # cv2.resize expects (W, H)
        return cv2.resize(heatmap_np, original_size)

    def _extract_bb_from_heatmap(self, heatmap: np.ndarray, class_name: str) -> BoundingBox:
        """
        Extracts largest contour from a probability heatmap.
        """
        # Thresholding
        heatmap_uint8 = (heatmap * 255).astype(np.uint8)
        _, thresh = cv2.threshold(heatmap_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            # Fallback if nothing detected
            return BoundingBox(0, 0, 0, 0, class_name)

        largest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)
        return BoundingBox(x, y, w, h, class_name=class_name)