import os
import base64
import logging
from io import BytesIO
from typing import List, Dict, Optional, Union, Any

import torch
import numpy as np
from PIL import Image

# Transformers & Model Imports
try:
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        AutoProcessor,
        LlavaForConditionalGeneration,
        Qwen2_5_VLForConditionalGeneration,
        Gemma3ForConditionalGeneration
    )
except ImportError as e:
    # robopoint has an older version of transformers that may conflict
    # raise ImportError("Please ensure 'transformers' is installed and up to date.") from e
    pass

# Internal Imports
from laserattention.core.interfaces import BaseVLM
from laserattention.prompts.loader import TemplateEngine, TemplateStyle

logger = logging.getLogger(__name__)

# Optional Import for Janus (prevents crash if not installed)
try:
    from janus.models import MultiModalityCausalLM, VLChatProcessor
except ImportError:
    MultiModalityCausalLM = Any
    VLChatProcessor = Any

class VLMBackend(BaseVLM):
    def __init__(self,
                 model_id: str,
                 device: str = "cuda",
                 cache_dir: str = "./models_cache"):
        """
        Args:
            model_id: HuggingFace ID (e.g., 'deepseek-ai/Janus-Pro-7B') or API model name.
            device: 'cuda' or 'cpu'.
            cache_dir: Local path to store downloaded weights.
        """
        self.model_id = model_id
        self.use_api = "/" not in model_id  # crude heuristic
        self.api_provider = "openai" if "gpt" in model_id.lower() else "gemini"
        self.device = device
        self.cache_dir = cache_dir
        self.backend_type = "unknown"

        if self.use_api:
            self._init_api_client()
        else:
            self._load_local_model()

    def _init_api_client(self):
        # Lazy import to avoid hard dependency if using local only
        from openai import OpenAI

        if self.api_provider == "openai":
            self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            self.backend_type = "api_openai"
        elif self.api_provider == "gemini":
            self.client = OpenAI(
                api_key=os.getenv("GEMINI_API_KEY"),
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            )
            self.backend_type = "api_gemini"

    def _load_local_model(self):
        logger.info(f"Loading local VLM: {self.model_id}")
        lower_id = self.model_id.lower()

        # --- Janus Family ---
        if "janus" in lower_id:
            try:
                self.vl_chat_processor = VLChatProcessor.from_pretrained(
                    self.model_id, trust_remote_code=True, cache_dir=self.cache_dir
                )
                self.tokenizer = self.vl_chat_processor.tokenizer
                self.model = MultiModalityCausalLM.from_pretrained(
                    self.model_id, trust_remote_code=True, cache_dir=self.cache_dir
                ).to(torch.bfloat16).to(self.device).eval()
                self.backend_type = "janus"
            except Exception as e:
                logger.error(f"Failed to load Janus model. Ensure janus repo is installed. Error: {e}")
                raise e

        # --- Qwen Family ---
        elif "qwen" in lower_id:
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_id, torch_dtype=torch.float16, device_map="auto", cache_dir=self.cache_dir
            ).eval()
            self.processor = AutoProcessor.from_pretrained(self.model_id)
            # Qwen uses the processor for templating usually
            self.tokenizer = self.processor.tokenizer if hasattr(self.processor, 'tokenizer') else None
            self.backend_type = "qwen"

        # --- LLaVA / Gemma Family ---
        elif "llava" in lower_id or "gemma" in lower_id:
            if "gemma" in lower_id:
                 self.model = Gemma3ForConditionalGeneration.from_pretrained(
                    self.model_id, device_map="auto", cache_dir=self.cache_dir
                ).eval()
            else:
                self.model = LlavaForConditionalGeneration.from_pretrained(
                    self.model_id, torch_dtype=torch.float16, device_map="auto", cache_dir=self.cache_dir
                )
            self.processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
            self.tokenizer = self.processor.tokenizer
            self.backend_type = "hf_standard"

        # --- Text Only Fallback ---
        else:
            logger.warning(f"Model {self.model_id} not recognized as VLM. Loading as Text-Only.")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id, device_map="auto", torch_dtype=torch.float16
            )
            self.backend_type = "text_only"

    def generate(self, messages: List[Dict], img_np: Optional[np.ndarray] = None, temperature: float = 0.1) -> str:
        """
        Unified generation entry point.
        """
        if self.use_api:
            return self._generate_api(messages, img_np, temperature)
        else:
            return self._generate_local(messages, img_np, temperature)

    # --- Internal Generation Logic ---

    def _generate_api(self, messages: List[Dict], img_np: np.ndarray, temperature: float) -> str:
        # 1. Convert Image (Backend Responsibility)
        b64_img = None
        if img_np is not None:
            b64_img = self._numpy_to_base64(img_np)

        # 2. Apply Template (Delegated to Prompts Module)
        # This handles the injection of the image into the JSON structure
        formatted_messages = TemplateEngine.apply(
            messages,
            style=TemplateStyle.OPENAI_VISUAL,
            image_base64=b64_img
        )

        # 3. Network Call
        # Select model name for API (default fallback if local path provided)
        if self.api_provider == "openai":
            api_model = "gpt-4o" if "/" in self.model_id else self.model_id
        else:
            api_model = "gemini-2.0-flash" if "/" in self.model_id else self.model_id

        response = self.client.chat.completions.create(
            model=api_model,
            messages=formatted_messages,
            temperature=temperature,
            response_format= {"type": "json_object"}  # Ensures structured response if supported
        )
        return response.choices[0].message.content

    def _generate_local(self, messages: List[Dict], img_np: np.ndarray, temperature: float) -> str:
        pil_image = self._numpy_to_pil(img_np) if img_np is not None else None

        # --- Janus Logic ---
        if self.backend_type == "janus":
            # 1. Get the text prompt using the TemplateEngine
            # This extracts the pure string prompt: "User: ... Assistant:"
            prompt_str = TemplateEngine.apply(messages, style=TemplateStyle.JANUS)

            # 2. Construct Janus-specific object
            conversation = [
                {"role": "<|User|>", "content": prompt_str, "images": [pil_image] if pil_image else []},
                {"role": "<|Assistant|>", "content": ""}
            ]

            inputs = self.vl_chat_processor(
                conversations=conversation,
                images=[pil_image] if pil_image else [],
                force_batchify=True
            ).to(self.device)

            inputs_embeds = self.model.prepare_inputs_embeds(**inputs)

            outputs = self.model.language_model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=inputs.attention_mask,
                max_new_tokens=512,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id
            )
            return self.tokenizer.decode(outputs[0].cpu().tolist(), skip_special_tokens=True)

        # --- Qwen Logic ---
        elif self.backend_type == "qwen":
            # Qwen is unique; it often needs the image in the message list before templating.
            # We treat this as a specialized "RAW" style where we modify the list first.
            qwen_messages = []
            img_consumed = False

            for msg in messages:
                if msg['role'] == 'user' and pil_image and not img_consumed:
                    # Qwen specific structure
                    qwen_messages.append({
                        "role": "user",
                        "content": [
                            {"type": "image", "image": pil_image},
                            {"type": "text", "text": msg['content']},
                        ]
                    })
                    img_consumed = True
                else:
                    qwen_messages.append(msg)

            # Apply HF Template (Qwen processor handles the rest)
            text_prompt = self.processor.apply_chat_template(qwen_messages, add_generation_prompt=True)

            inputs = self.processor(
                text=[text_prompt],
                images=[pil_image] if pil_image else None,
                padding=True,
                return_tensors="pt"
            ).to(self.device)

            output_ids = self.model.generate(**inputs, max_new_tokens=512, temperature=temperature or 0.1)
            generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, output_ids)]
            return self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

        # --- HF Standard (LLaVA/Gemma) Logic ---
        elif self.backend_type == "hf_standard":
            # 1. Get Text Prompt via TemplateEngine
            # LLaVA/Gemma usually handle image via processor args, not embedded in text
            text_prompt = TemplateEngine.apply(
                messages,
                style=TemplateStyle.HF_AUTO,
                tokenizer=self.processor.tokenizer,
                add_image_token=pil_image is not None
            )

            inputs = self.processor(text=text_prompt, images=pil_image, return_tensors="pt").to(self.device)

            output = self.model.generate(**inputs, max_new_tokens=512, do_sample=False)
            full_decode = self.processor.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)



            return full_decode

        # --- Fallback Text Only ---
        else:
            text_prompt = TemplateEngine.apply(
                messages,
                style=TemplateStyle.HF_AUTO,
                tokenizer=self.tokenizer
            )
            inputs = self.tokenizer(text_prompt, return_tensors="pt").to(self.device)
            output = self.model.generate(**inputs, max_new_tokens=512, temperature=temperature)
            return self.tokenizer.decode(output[0], skip_special_tokens=True)

    # --- Helpers ---
    @staticmethod
    def _numpy_to_pil(img_np: np.ndarray) -> Image.Image:
        if img_np.dtype != np.uint8:
            img_np = (np.clip(img_np, 0, 1) * 255).astype(np.uint8)
        return Image.fromarray(img_np)

    def _numpy_to_base64(self, img_np: np.ndarray) -> str:
        pil_img = self._numpy_to_pil(img_np)
        buffered = BytesIO()
        pil_img.save(buffered, format="JPEG")
        return base64.b64encode(buffered.getvalue()).decode('utf-8')