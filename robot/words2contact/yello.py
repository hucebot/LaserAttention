import os
import warnings
from typing import List
import numpy as np
from .geom_utils import BoundingBox
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from PIL import Image
import torch
# Set matplotlib to interactive and suppress warnings
import matplotlib
matplotlib.rcParams["interactive"] = True
warnings.filterwarnings("ignore")

# Constants
WEIGHTS_NAME = "groundingdino_swint_ogc.pth"
CONFIG_PATH = "words2contact/config/GroundingDINO_SwinT_OGC.py"
WEIGHTS_PATH = os.path.join("/deps/weights", WEIGHTS_NAME)
BOX_THRESHOLD = 0.4
TEXT_THRESHOLD = 0.2


class Yello:
    """
    A class for performing Open Vocabulary Object Detection using different Vision-Language Models (VLMs).
    """

    def __init__(self, vlm: str = "GroundingDINO", debug: bool = False, device: str = "cuda:0"):
        assert vlm in ["CLIPSeg", "GroundingDINO", "Owlv2", "Florence-2"], (
            f"Invalid VLM: {vlm}. Supported VLMs: CLIPSeg, GroundingDINO, Owlv2, Florence-2"
        )
        self.vlm = vlm
        self.debug = debug
        self.device = device
        self.cache_dir = "./models/VLMs/"
        if vlm == "GroundingDINO":
            self.load_groundingdino()

    def load_groundingdino(self):

        if self.debug:
            print("Loading GroundingDINO Model...")
        model_id = "IDEA-Research/grounding-dino-base"
        self.processor = AutoProcessor.from_pretrained(model_id, cache_dir=self.cache_dir)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id, cache_dir=self.cache_dir).to(self.device)
        if self.debug:
            print("GroundingDINO Model loaded successfully.")

    def predict(self, img: np.array, objects: List[str]) -> List[BoundingBox]:
        """
        Perform prediction using the selected VLM.
        Args:
            img (np.array): Input image in NumPy array format.
            objects (List[str]): List of objects to detect.

        Returns:
            List[BoundingBox]: List of detected bounding boxes.
        """
        if self.vlm == "GroundingDINO":
            return self.predict_groundingdino(img, objects)
        else:
            raise NotImplementedError(f"Prediction for {self.vlm} is not implemented yet.")

    def predict_groundingdino(self, img: np.array, objects: List[str]) -> List[BoundingBox]:
        """
        Predict using the GroundingDINO model.
        """

        text = ". ".join(objects) + ". "

        inputs = self.processor(images = Image.fromarray(img), text=text, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)


        results = self.processor.post_process_grounded_object_detection(outputs, threshold=0.3)

        # for result in results:
        #     for score, label_id, box in zip(result["scores"], result["labels"], result["boxes"]):
        #         score, label = score.item(), label_id.item()
        #         box = [round(i, 2) for i in box.tolist()]
        #         print(f"{model.config.id2label[label]}: {score:.2f} {box}")

        bbs = []
        for result in results:
            for score, label_id, box in zip(result["scores"], result["labels"], result["boxes"]):
                score, label = score, label_id
                #
                if score > 0.3:
                    bb = BoundingBox(
                        x=box[0] * img.shape[1],
                        y=box[1] * img.shape[0],
                        width=(box[2] - box[0]) * img.shape[1],
                        height=(box[3] - box[1]) * img.shape[0],
                        class_name=label,
                    )
                    bbs.append(bb)


        return bbs

