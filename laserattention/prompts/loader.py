import json
import logging
import os
from enum import Enum
from typing import List, Dict, Optional, Union, Any
from dataclasses import dataclass, field
from pathlib import Path

# Try importing transformers for type hints, but don't crash if missing
try:
    from transformers import PreTrainedTokenizer, ProcessorMixin
except ImportError:
    PreTrainedTokenizer = Any
    ProcessorMixin = Any

logger = logging.getLogger(__name__)

# Directory holding the system-prompt JSON files shipped with the package
PROMPTS_DIR = Path(__file__).resolve().parent

# ENUMS
class TaskType(Enum):
    """
    Defines the specific VLM task to select the optimal System Prompt.
    Matches keys in your system_prompts.json.
    """
    GENERAL = "general"
    INFORMATION_RETRIEVAL = "information_retrieval"
    KEYPOINT_PREDICTION = "keypoint_prediction"
    KEYPOINT_PREDICTION_NO_PARSING = "keypoint_prediction_no_parsing"
    HRI = "hri"
    CLASSIFIER = "classifier"
    OBJECT_DETECTION = "object_detection"
    CORRECTION = "correction"
    REL_OR_ABS = "rel_or_abs"

class TemplateStyle(Enum):
    """
    Defines how the message list is rendered into a final prompt/payload.
    """
    HF_AUTO = "hf_auto"       # Use tokenizer.apply_chat_template()
    JANUS = "janus"           # Manual string concatenation for Janus models
    OPENAI_VISUAL = "openai"  # Injects Base64 image into JSON structure
    QWEN = "qwen"             # Uses Qwen-specific chat format (Injects PIL image into 'type':'image')
    RAW = "raw"               # Returns the List[Dict] unmodified

# PROMPT REGISTRY
class PromptRegistry:
    """
    Singleton-style manager to load and serve prompts/examples from JSON files.
    """
    _prompts: Dict[str, str] = {}
    _examples: Dict[str, List[Dict]] = {}

    def __init__(self,
                 prompts_path: Union[str, Path],
                 ):

        self.load_prompts(prompts_path)


    def load_prompts(self, path: Union[str, Path]):
        """
        Loads prompts and examples from a given JSON file.
        the expected format of the json file is
        {
         "prompts": {
                task_type :{
                    "system_prompt": "..."
                    "examples": [ {"user": "...", "assistant"}]
                }
         }
        }
        """
        # load the json file
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Prompt file not found: {path}")
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        prompts_data = data.get("prompts", {})
        for task_key, content in prompts_data.items():
            system_prompt = content.get("system_prompt", "")
            examples = content.get("examples", [])
            self._prompts[task_key] = system_prompt
            self._examples[task_key] = examples


    def get_system_prompt(self, task_type: Union[TaskType, str]) -> str:
        key = task_type.value if isinstance(task_type, TaskType) else task_type
        # Fallback to a safe default if key missing
        return self._prompts.get(key, "You are a helpful AI assistant.")

    def get_examples(self, task_type: Union[TaskType, str]) -> List[Dict]:
        key = task_type.value if isinstance(task_type, TaskType) else task_type
        return self._examples.get(key, [])


    def _pprint(self) -> None:
        # print the prompts in a readable format
        output = "PromptRegistry Contents:\n"
        for key in self._prompts:
            output += f"Task Type: {key}\n"
            output += f"System Prompt: {self._prompts[key]}\n"

            # no for the examples let's loop over the interactiosn and print them nicely
            output += "Examples:\n"
            for ex in self._examples[key]:
                output += f"  User: {ex.get('user', '')}\n"
                output += f"  Assistant: {ex.get('assistant', '')}\n"
                output += "\n"
            output += "-------------------------\n"
        print(output)

# CONVERSATION BUILDER
@dataclass
class ConversationBuilder:
    """
    Constructs the logical list of messages (System -> History -> Examples -> User).
    Does NOT handle formatting (JSON vs String).
    """
    registry: PromptRegistry
    task_type: TaskType = TaskType.GENERAL

    # Optional override if you don't want to use the registry for a specific run
    custom_system_prompt: Optional[str] = None

    def build(self,
              user_text: str,
              include_examples: bool = False,
              history: Optional[List[Dict]] = None) -> List[Dict]:
        """
        Builds the standard message list.
        """
        messages = []

        # 1. System Prompt
        sys_content = self.custom_system_prompt or self.registry.get_system_prompt(self.task_type)
        if sys_content:
            messages.append({"role": "system", "content": sys_content})

        # 2. Few-Shot Examples (Optional injection from JSON)
        if include_examples:
            examples = self.registry.get_examples(self.task_type)
            for ex in examples:
                # Expecting format {"user": "...", "assistant": "..."} in JSON
                messages.append({"role": "user", "content": ex.get("user", "")})
                messages.append({"role": "assistant", "content": ex.get("assistant", "")})

        # 3. History (Previous turns in a chat)
        if history:
            messages.extend(history)

        # 4. Current User Query
        messages.append({"role": "user", "content": user_text})

        return messages

# TEMPLATE ENGINE
class TemplateEngine:
    """
    Handles the conversion of List[Dict] -> String (or specific API JSON)
    based on model requirements.
    """

    @staticmethod
    def apply(messages: List[Dict],
              style: TemplateStyle = TemplateStyle.HF_AUTO,
              tokenizer: Optional[PreTrainedTokenizer] = None,
              image_base64: Optional[str] = None,
              add_generation_prompt: bool = True,
              add_image_token: Optional[bool]=True) -> Union[str, List[Dict]]:
        """
        Applies the specific chat template to the message list.

        Args:
            messages: The list of dicts from ConversationBuilder.
            style: The formatting style (HF, Janus, OpenAI).
            tokenizer: Required for HF_AUTO style.
            image_base64: Optional raw base64 string.
                          Only used if style is OPENAI_VISUAL (or compatible API).
            add_generation_prompt: Whether to append the assistant start token.

        Returns:
            String (for local models) or List[Dict] (for APIs).
        """

        # --- 1. Standard HuggingFace / Jinja2 ---
        if style == TemplateStyle.HF_AUTO:
            if tokenizer is None:
                raise ValueError("Tokenizer required for HF_AUTO template style.")

            if add_image_token:
                # for llava like vlms if an image is included we need the {"type": "image"} in the content
                # of the last user message
                for msg in reversed(messages):
                    if msg['role'] == 'user':
                        if add_image_token:
                            # Inject image token into the last user message
                            msg['content'] = [
                                {"type": "text", "text": msg['content']},
                                {"type": "image"}
                            ]
                        break


            # Use HF's robust apply_chat_template
            # Note: HF templates usually expect images to be handled via the processor
            # separately, or via special <image> tokens in the text.
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt
            )

        # --- 2. Janus Custom Formatting ---
        elif style == TemplateStyle.JANUS:
            formatted_str = ""
            for m in messages:
                role = m['role']
                content = m['content']

                if role == 'system':
                    formatted_str += f"{content}\n"
                elif role == 'user':
                    formatted_str += f"<|User|>:\n{content}\n"
                elif role == 'assistant':
                    formatted_str += f"<|Assistant|>: {content}\n"

            if add_generation_prompt:
                formatted_str += "<|Assistant|>:"

            return formatted_str

        # --- 3. OpenAI/Gemini API Formatting (Visual Injection) ---
        elif style == TemplateStyle.OPENAI_VISUAL:
            # If no image is provided, return messages as-is
            if not image_base64:
                return messages

            formatted_messages = []

            # Handle System Prompt separately (some APIs are strict about position)
            system_msg = next((m for m in messages if m['role'] == 'system'), None)
            if system_msg:
                formatted_messages.append(system_msg)

            image_attached = False

            for msg in messages:
                if msg['role'] == 'system':
                    continue

                # Attach image to the *first* user message found
                if msg['role'] == 'user' and not image_attached:
                    content = [
                        {"type": "text", "text": msg['content']},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}
                        }
                    ]
                    formatted_messages.append({"role": "user", "content": content})
                    image_attached = True
                else:
                    # Pass other messages (history/assistant) as is
                    formatted_messages.append(msg)

            return formatted_messages

        # --- 4. Raw Pass-through ---
        elif style == TemplateStyle.RAW:
            return messages

        else:
            raise ValueError(f"Unknown template style: {style}")


if __name__ == "__main__":
    # Example usage
    registry = PromptRegistry(prompts_path=PROMPTS_DIR / "prompts_laserattention.json")
    registry._pprint()