import logging
from typing import List, Tuple, Union, Optional

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import (
    AutoProcessor,
    CLIPSegForImageSegmentation,
    GroupViTModel,
    AutoModelForCausalLM,
    SamModel,
    SamProcessor
)

# Internal imports
from laserattention.utils.geom import BoundingBox
from laserattention.models.yello import Yello

logger = logging.getLogger(__name__)

class Saygment:
    """
    A class to handle open-vocabulary segmentation using various vision-language models (VLMs).
    Outputs purely segmentation masks (numpy arrays).
    """

    def __init__(self,
                 vlm: str = "CLIPSeg",
                 debug: bool = True,
                 device: str = "cuda:0",
                 cache_dir: str = "./models_cache"):

        supported_vlms = ["CLIPSeg", "GroupViT", "Florence-2", "GroundedSAM"]
        if vlm not in supported_vlms:
            raise ValueError(f"Invalid VLM: {vlm}. Supported: {supported_vlms}")

        self.device = device if torch.cuda.is_available() else "cpu"
        self.vlm = vlm
        self.debug = debug
        self.cache_dir = cache_dir

        self._load_model()

    def _load_model(self):
        loader_map = {
            "CLIPSeg": self._load_clipseg,
            "GroupViT": self._load_groupvit,
            "GroundedSAM": self._load_groundedsam,
        }
        loader_map[self.vlm]()

    def _load_groundedsam(self):
        if self.debug: logger.info("Loading GroundedSAM (Yello + SAM)...")
        self.yello = Yello(vlm="GroundingDINO", device=self.device, cache_dir=self.cache_dir)

        model_id = "facebook/sam-vit-huge"
        self.sam_processor = SamProcessor.from_pretrained(model_id, cache_dir=self.cache_dir)
        self.model = SamModel.from_pretrained(model_id, cache_dir=self.cache_dir).to(self.device)

    def _load_clipseg(self):
        if self.debug: logger.info("Loading CLIPSeg...")
        model_id = "CIDAS/clipseg-rd64-refined"
        self.processor = AutoProcessor.from_pretrained(model_id, cache_dir=self.cache_dir)
        self.model = CLIPSegForImageSegmentation.from_pretrained(model_id, cache_dir=self.cache_dir).to(self.device)

    def _load_groupvit(self):
        if self.debug: logger.info("Loading GroupViT...")
        model_id = "nvidia/groupvit-gcc-yfcc"
        self.processor = AutoProcessor.from_pretrained(model_id, cache_dir=self.cache_dir)
        self.model = GroupViTModel.from_pretrained(model_id, cache_dir=self.cache_dir).to(self.device).eval()

    def _predict_SAM_bb(self, img: np.ndarray, bbs: List[BoundingBox]):
        """
        Helper: Runs SAM on a list of bounding boxes.
        """
        img_pil = Image.fromarray(img)
        sam_boxes = [bb.get_sam_representation() for bb in bbs]

        inputs = self.sam_processor(
            images=img_pil,
            input_boxes=[sam_boxes],
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        masks = self.sam_processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu()
        )
        return masks, outputs.iou_scores

    # --- Prediction Methods ---

    def predict(self, img: np.ndarray, objects: List[str]) -> Union[np.ndarray, List[np.ndarray]]:
        """
        Main entry point.
        Returns:
            List[np.ndarray]: A list of masks corresponding to detected objects.
                              Binary masks are usually uint8 (0, 1).
                              Heatmaps are float32 (0.0 to 1.0).
        """
        methods = {
            "CLIPSeg": self.predict_clipseg,
            "GroupViT": self.predict_groupvit,
            "GroundedSAM": self.predict_groundedsam,
        }
        return methods[self.vlm](img, objects)

    def predict_clipseg(self, img: np.ndarray, objects: List[str]) -> List[np.ndarray]:
        """
        Returns a list of probability heatmaps (float32), one per object query.
        """
        img_pil = Image.fromarray(img)
        inputs = self.processor(
            text=objects, images=[img_pil] * len(objects), padding=True, return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        predictions = outputs.logits.detach()
        if predictions.dim() == 2:
            predictions = predictions.unsqueeze(0)

        masks = []
        for i, obj in enumerate(objects):
            seg_heatmap = torch.sigmoid(predictions[i])

            # Resize heatmap to match original image
            heatmap_resized = cv2.resize(
                seg_heatmap.cpu().numpy(),
                img_pil.size,
                interpolation=cv2.INTER_LINEAR
            )
            masks.append(heatmap_resized)

        return masks

    def predict_groupvit(self, img: np.ndarray, objects: List[str]) -> np.ndarray:
        """
        Returns a single segmentation map (indices or heatmap).
        Note: GroupViT implementation here assumes a simplified single-pass return.
        """
        img_pil = Image.fromarray(img)
        inputs = self.processor(text=objects, images=img_pil, padding=True, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs, output_segmentation=True)

        logits = torch.nn.functional.interpolate(
            outputs.segmentation_logits.detach().cpu(),
            size=img_pil.size[::-1],
            mode="bilinear",
            align_corners=False,
        )

        # Taking the argmax to get class indices map
        heatmap = logits.squeeze(0).argmax(dim=0).numpy().astype(np.uint8)
        return heatmap

    def predict_groundedsam(self, img: np.ndarray, objects: List[str]) -> List[np.ndarray]:
        """
        Returns a list of binary masks (uint8), one for each object instance detected.
        """
        # 1. Detect Bounding Boxes
        object_bbs = self.yello.predict(img, objects)

        if not object_bbs:
            return []

        # 2. Segment using SAM
        # masks shape: [1, Num_BBs, 3, H, W] (3 masks per box usually: sub-part, part, whole)
        sam_masks_batch, iou_scores_batch = self._predict_SAM_bb(img, object_bbs)

        sam_masks = sam_masks_batch[0]     # [Num_BBs, 3, H, W]
        iou_scores = iou_scores_batch[0]   # [Num_BBs, 3]

        masks = []
        for i in range(len(object_bbs)):
            # Select the single best mask for this bounding box
            best_mask_idx = torch.argmax(iou_scores[i])

            # Extract mask (H, W)
            best_mask = sam_masks[i, best_mask_idx].cpu().numpy().astype(np.uint8)

            masks.append(best_mask)

        return masks