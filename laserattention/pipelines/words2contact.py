import logging
import json
import numpy as np
import cv2
from typing import List, Dict, Optional, Tuple, Any

# LaserAttention imports
from laserattention.models.vlm_backend import VLMBackend
from laserattention.models.yello import Yello
from laserattention.models.saygment import Saygment
from laserattention.prompts.loader import PromptRegistry, ConversationBuilder, TaskType, PROMPTS_DIR
from laserattention.utils.parsing import extract_first_json, get_pos_from_llm_response
from laserattention.core.interfaces import ModelPrediction, CoordinateFormat
from laserattention.utils.geom import Point, BoundingBox

# Helper for safe evaluation of math strings "500 + 20"
try:
    from simpleeval import simple_eval
except ImportError:
    simple_eval = lambda x: float(eval(x)) # Fallback (be careful)

logger = logging.getLogger(__name__)

class Words2ContactPipeline:
    def __init__(
        self,
        vlm_id: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        yello_vlm: str = "GroundingDINO",
        segmenter_id: str = "CLIPSeg",
        device: str = "cuda",
        cache_dir: str = "./models_cache"
    ):
        self.device = device
        self.yello_vlm = yello_vlm
        self.segmenter_id = segmenter_id
        self.cache_dir = cache_dir
        self.vlm_id = vlm_id
        self._load_models()

        self.registry = PromptRegistry(prompts_path=PROMPTS_DIR / "prompts_words2contact.json")
        self.conv_builder = ConversationBuilder(registry=self.registry)

    def _load_models(self):
        logger.info(f"Loading Yello ({self.yello_vlm})...")
        self.yello = Yello(vlm=self.yello_vlm, device=self.device, cache_dir=self.cache_dir)

        logger.info(f"Loading Saygment ({self.segmenter_id})...")
        self.saygment = Saygment(vlm=self.segmenter_id, device=self.device, cache_dir=self.cache_dir)

        logger.info(f"Loading VLM Backend ({self.vlm_id})...")
        self.backend = VLMBackend(
                    model_id=self.vlm_id,
                    device=self.device,
                    cache_dir=self.cache_dir
                )

    def predict(self, prompt: str, img_cv: np.ndarray) -> Optional[ModelPrediction]:
        """
        Main entry point: Analyzes prompt -> Detects Objects -> Reasons Coordinate.
        """
        H, W = img_cv.shape[:2]

        final_point = Point(0, 0)
        raw_output = ""


        # A. Analyze Request Type (Relative vs Absolute)
        self.conv_builder.task_type = TaskType.REL_OR_ABS
        analysis_prompts = self.conv_builder.build(
            user_text=prompt,
            include_examples=True
        )

        # Text-only query usually sufficient, but image helps for context
        rel_or_abs_txt = self.backend.generate(analysis_prompts, img_np=None)
        rel_or_abs_json = extract_first_json(rel_or_abs_txt)

        print("Rel/Abs Analysis JSON:", rel_or_abs_json)
        request_type = rel_or_abs_json.get("request_type", "relative").lower()
        objects = rel_or_abs_json.get("objects", [])
        logger.info(f"Request Type: {request_type}, Objects: {objects}")


        # B. Branch 1: Absolute Segmentation (e.g., "Click the red cup")
        if request_type == "absolute":
            # Use Saygment to find the center of the mask
            # Saygment returns list of masks
            masks = self.saygment.predict(img_cv, objects)

            # Simple heuristic: take centroid of first mask
            if masks:
                M = cv2.moments(masks[0].astype(np.uint8))
                if M["m00"] != 0:
                    cX = int(M["m10"] / M["m00"])
                    cY = int(M["m01"] / M["m00"])
                    final_point = Point(cX, cY)
                raw_output = "Segmentation Mask Centroid"

        # C. Branch 2: Relational Reasoning (e.g., "Between the cup and the fork")
        else:
            # 1. Detect Anchors (Yello)
            bbs = []
            if objects:
                bbs = self.yello.predict(img_cv, objects)

            # 2. Construct Scene Description
            scene_desc = "Detected Objects:\n"
            for bb in bbs:
                # Use helper from geom_utils if available, or manual f-string
                scene_desc += f"- {bb.class_name} at box [x={bb.x:.0f}, y={bb.y:.0f}, w={bb.w:.0f}, h={bb.h:.0f}]\n"

            # 3. Ask VLM
            self.conv_builder.task_type = TaskType.KEYPOINT_PREDICTION
            user_content = f"{scene_desc}\nUser Instruction: {prompt}"

            messages = self.conv_builder.build(user_text=user_content, include_examples=True)

            # Generate
            raw_output = self.backend.generate(messages, img_np=img_cv)
            json_output = extract_first_json(raw_output)
            # 4. Parse Math/JSON
            pos_dict = get_pos_from_llm_response(json_output)
            x, y, z = pos_dict.get("x", 0.0), pos_dict.get("y", 0.0), pos_dict.get("z", 0.0)

            final_point = Point(
                x=min(max(int(simple_eval(str(x))), 0), W-1),
                y=min(max(int(simple_eval(str(y))), 0), H-1)
            )


        # Return Result
        return ModelPrediction(
            sample_id="w2c_run",
            pred_keypoints=np.array([[final_point.y, final_point.x]]),
            coord_format=CoordinateFormat.YX_PIXEL,
            raw_text_output=raw_output
        )
