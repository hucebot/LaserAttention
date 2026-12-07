import logging
import re
import torch
import numpy as np
from PIL import Image
from typing import List, Tuple, Optional, Any

# Internal Imports
from laserattention.prompts.loader import PromptRegistry

logger = logging.getLogger(__name__)

# Handle optional dependencies for RoboPoint
try:
    from robopoint.model.builder import load_pretrained_model
    from robopoint.utils import disable_torch_init
    from robopoint.conversation import conv_templates
    from robopoint.mm_utils import (
        tokenizer_image_token,
        process_images,
        get_model_name_from_path,
    )
    from robopoint.constants import (
        IMAGE_TOKEN_INDEX,
        DEFAULT_IMAGE_TOKEN,
        DEFAULT_IM_START_TOKEN,
        DEFAULT_IM_END_TOKEN,
    )
    ROBOPOINT_AVAILABLE = True
except ImportError:
    ROBOPOINT_AVAILABLE = False
    logger.warning("RoboPoint dependencies not found. Please install the robopoint package.")


class RoboPointModel:
    """
    Wrapper for the RoboPoint VLM.
    """
    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        conv_mode: str = "vicuna_v1", # Default for v1.5 models
        load_8bit: bool = False,
        **kwargs
    ):
        if not ROBOPOINT_AVAILABLE:
            raise ImportError("RoboPoint is not installed.")

        self.model_path = model_path
        self.device = device
        self.conv_mode = conv_mode
        self.load_8bit = load_8bit

        self._load_model(**kwargs)

    def _load_model(self,**kwargs):
        disable_torch_init()
        model_name = get_model_name_from_path(self.model_path)
        logger.info(f"Loading RoboPoint: {model_name}")

        self.tokenizer, self.model, self.image_processor, _ = load_pretrained_model(
            self.model_path,
            None,
            model_name,
            load_8bit=self.load_8bit,
            device=self.device,
            **kwargs
        )

    def predict(self, query: str, image: np.ndarray, use_bbox_prompt: bool = False) -> np.ndarray:
        """
        Returns: np.ndarray of shape (N, 2) in Pixel Coordinates (X, Y).
        """
        # 1. Prepare Image
        image_pil = Image.fromarray(image)


        text_prompt = f"Pinpoint the area that best describes the instruction:{query}. Your answer should be formatted as a list of tuples [(x1, y1), (x2, y2), ...], with normalized coordinates between 0 and 1."


        # Add Token Markers
        if DEFAULT_IMAGE_TOKEN not in text_prompt:
            if self.model.config.mm_use_im_start_end:
                text_prompt = f"{DEFAULT_IM_START_TOKEN}{DEFAULT_IMAGE_TOKEN}{DEFAULT_IM_END_TOKEN}\n{text_prompt}"
            else:
                text_prompt = f"{DEFAULT_IMAGE_TOKEN}\n{text_prompt}"

        # 3. Build Conversation
        conv = conv_templates[self.conv_mode].copy()
        conv.append_message(conv.roles[0], text_prompt)
        conv.append_message(conv.roles[1], None)
        final_prompt = conv.get_prompt()

        # 4. Process Inputs
        input_ids = tokenizer_image_token(
            final_prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
        ).unsqueeze(0).to(self.device)

        image_tensor = process_images(
            [image_pil], self.image_processor, self.model.config
        )[0]

        # 5. Generate
        with torch.inference_mode():
            output_ids = self.model.generate(
                input_ids,
                images=image_tensor.unsqueeze(0).half(), # Assuming float16 model
                image_sizes=[image_pil.size],
                do_sample=False,
                max_new_tokens=512,
                use_cache=True,
            )

        output_text = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
        logger.info(f"RoboPoint Output: {output_text}")

        # 6. Parse
        return self._parse_output(output_text, image_pil.width, image_pil.height)

    def _parse_output(self, text: str, width: int, height: int) -> np.ndarray:
        pattern = r"\(([-+]?\d*\.?\d+),\s*([-+]?\d*\.?\d+)\)"
        matches = re.findall(pattern, text)
        points = []
        for x_str, y_str in matches:
            x, y = float(x_str), float(y_str)
            # Handle normalized vs absolute
            if 0 <= x <= 1.0 and 0 <= y <= 1.0:
                x, y = int(x * width), int(y * height)
            else:
                x, y = int(x), int(y)
            points.append([x, y])

        return np.array(points)