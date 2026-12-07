import torch
import matplotlib.pyplot as plt
import numpy as np

from PIL import Image
from transformers import SamModel, SamProcessor
from typing import List

from .geom_utils import BoundingBox
from .yello import Yello


class GroundedSAM:
    def __init__(self, device: str = "cuda:0", cache_dir: str = "models/", debug_path: str = "debug/", debug: bool = False):

        self.debug = debug
        self.debug_path = debug_path
        self.device = device

        # Object Detection VLM
        self.yello = Yello()

        self.sam = SamModel.from_pretrained(
            "facebook/sam-vit-huge", cache_dir=cache_dir).to(self.device)
        self.sam_processor = SamProcessor.from_pretrained(
            "facebook/sam-vit-huge", cache_dir=cache_dir)

    def predict_SAM(self, img: np.array, bbs: List[BoundingBox]) -> tuple:
        """
        Predicts segmentation masks and IoU scores for the given image and bounding boxes using the SAM model.

        Args:
            img (np.array): The input image as a NumPy array.
            bbs (List[BoundingBox]): A list of bounding boxes for which to predict segmentation masks.

        Returns:
            tuple: A tuple containing:
                - masks (List[np.array]): The predicted segmentation masks.
                - iou_scores (torch.Tensor): The Intersection over Union (IoU) scores for the predicted masks.
        """
        # image_to_pil
        img_PIL = Image.fromarray(img)

        # get the bounding box
        bbs = [bb.get_sam_representation() for bb in bbs]

        inputs = self.sam_processor(
            images=img_PIL, input_boxes=[bbs], return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.sam(**inputs)

        masks = self.sam_processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu()
        )

        return masks, outputs.iou_scores

    def grounded_SAM_pc(self, cv_image: np.array, point_cloud_np: np.array, object_name: str) -> np.array:
        """
        For a given image and point cloud data, segments the object corresponding to the given object name using the Grounded SAM model.

        Args:
            cv_image (np.array): The input image in which the object is to be segmented.
            point_cloud_np (np.array): The point cloud data corresponding to the image.
            object_name (str): The name of the object to be segmented in the image.

        Returns:
            np.array: A filtered point cloud array where points corresponding to the segmented object are retained 
                  and points with zero norm are removed.
        """
        object_sam_mask = self.grounded_SAM(cv_image, object_name)
        arr = point_cloud_np[object_sam_mask]

        # remove the points where np.linal.norm is 0
        arr = arr[np.linalg.norm(arr, axis=1) != 0]

        return arr

    def grounded_SAM(self, cv_image: np.array, object_name: str) -> np.array:
        """
        Generates a segmentation mask for a specified object in an image using the Grounded SAM method.

        Args:
            cv_image (np.array): The input image in which the object is to be segmented.
            object_name (str): The name of the object to be segmented.

        Returns:
            np.array: The segmentation mask corresponding to the object with the highest score.

        Notes:
            - This method uses a combination of object detection and segmentation models.
            - The method first predicts the bounding box of the object using the `yello` model.
            - It then uses the `predict_SAM` method to generate segmentation masks and their corresponding scores.
            - The mask with the highest score is selected and returned.
            - If `self.debug` is True, a debug image is saved showing the segmentation mask overlaid on the original image.
        """
        # Grounded SAM
        object_bb = [self.yello.predict(cv_image, [object_name])[0]]
        sam_masks, scores = self.predict_SAM(cv_image, object_bb)
        sam_masks = sam_masks[0]

        if len(sam_masks.shape) == 4:
            sam_masks = sam_masks.squeeze()
        if scores.shape[0] == 1:
            scores = scores.squeeze()

        # get the index od the max score
        max_score_idx = torch.argmax(scores)

        if self.debug:
            fig, ax = plt.subplots()
            fig.suptitle(f"SAM for {object_name}")
            ax.imshow(cv_image)
            ax.imshow(sam_masks[max_score_idx].cpu().numpy(), alpha=0.5)
            object_bb[0].plot_bb(ax)
            fig.tight_layout
            plt.savefig(f"{self.debug_path}/sam_{object_name}.png")

        # return only get the sam_mask from the max_score_idx
        return sam_masks[max_score_idx]
