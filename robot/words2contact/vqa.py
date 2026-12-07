import torch
from openai import OpenAI
import base64
import json
from PIL import Image
from transformers import AutoModel, AutoTokenizer
import os
from janus.models import MultiModalityCausalLM, VLChatProcessor
from janus.utils.io import load_pil_images
from transformers import AutoModelForCausalLM
from janus.models import MultiModalityCausalLM, VLChatProcessor
import pprint

# Function to encode the image


def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def build_messages_gpt_vlm(prompt_json, user_prompt, img, history):
    messages = []
    messages.append(
        {
            "role": "system",
            "content": prompt_json["system_prompt"],
        }
    )

    for example in prompt_json["examples"]:
        messages.append(
            {
                "role": "user",
                "content": [{"type": "text", "text": f"{example}"}]
            }
        )
        messages.append(
            {
                "role": "assistant",
                "content": example["assistant"],
            }
        )

    for example in history:
        # XXX
        # This is a hack to get the user prompt with image context
        messages.append(example["user"])
        messages.append(
            {
                "role": "assistant",
                "content": example["assistant"],
            }
        )
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"{user_prompt}"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{img}",
                    },
                },
            ],
        }
    )
    return messages


class VQA:
    """
    A class to handle Vision Question Answering.
    """

    def __init__(self, vlm: str = "Janus-Pro-7b", debug: bool = True, device: str = "cuda:0", cache_dir: str = "./models/VQAs/", use_gpt: bool = True):
        """
        Initialize the Saygment class with the specified VLM.

        Args:
            vlm (str): The vision-language model to use.
            debug (bool): Whether to enable debug prints.
            device (str): The device to use for computation.
            cache_dir (str): The directory to cache the models.
        """
        self.use_gpt = use_gpt
        self.device = device
        self.vlm = vlm
        self.debug = debug
        self.cache_dir = cache_dir
        self.hf_token = os.getenv("HF_TOKEN")
        self.system_prompts = json.load(
            open("prompts/prompts_pretty_copy.json"))["prompts"]
        self.history = []
        # Load the appropriate model
        self._load_model()

    def _load_model(self):
        # specify the path to the model
        if self.use_gpt:
            self.openai_key = os.getenv("OPENAI_KEY")
            if self.openai_key is None:
                raise ValueError("OPENAI_KEY is not set.")
            self.client = OpenAI(api_key=self.openai_key)
        else:
            model_path = "deepseek-ai/Janus-Pro-7B"
            self.vl_chat_processor: VLChatProcessor = VLChatProcessor.from_pretrained(
                model_path, cache_dir=self.cache_dir)
            self.tokenizer = self.vl_chat_processor.tokenizer
            self.vl_gpt: MultiModalityCausalLM = AutoModelForCausalLM.from_pretrained(
                model_path, trust_remote_code=True, cache_dir=self.cache_dir
            )
            self.vl_gpt = self.vl_gpt.to(torch.bfloat16).cuda().eval()

    def predict(self, img_path: str, question: str) -> str:

        if self.use_gpt:
            return self.predict_gpt(img_path, question)
        else:
            return self.predict_janus(img_path, question)

    def predict_gpt(self, img_path: str, question: str) -> str:

        base64_image = encode_image(img_path)

        messages = build_messages_gpt_vlm(
            self.system_prompts["information_retrieval"],
            question,
            base64_image,
            self.history,
        )

        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            response_format={"type": "json_object"},
            messages=messages,
        )

        self.history.append(
            {"user": messages[-1], "assistant": response.choices[0].message.content})

        # store to file the history
        with open("history.json", "w") as f:
            json.dump(self.history, f, indent=4)

        return json.loads(response.choices[0].message.content)

    def predict_janus(self, img_path: str, question: str) -> str:
        conversation = [
            {
                "role": "<|User|>",
                "content": f"<image_placeholder>\n{question}",
                "images": [f"{img_path}"],
            },
            {"role": "<|Assistant|>", "content": ""},
        ]

        pil_images = load_pil_images(conversation)
        prepare_inputs = self.vl_chat_processor(
            conversations=conversation, images=pil_images, force_batchify=True
        ).to(self.vl_gpt.device)

        inputs_embeds = self.vl_gpt.prepare_inputs_embeds(**prepare_inputs)

        outputs = self.vl_gpt.language_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=prepare_inputs.attention_mask,
            pad_token_id=self.tokenizer.eos_token_id,
            bos_token_id=self.tokenizer.bos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            max_new_tokens=512,
            do_sample=False,
            use_cache=True,
        )

        answer = self.tokenizer.decode(
            outputs[0].cpu().tolist(), skip_special_tokens=True)
        return answer


if __name__ == "__main__":
    image_path = "debug/2025-04-10-20-16/0/image.png"
    vqa = VQA()
    while True:
        question = input("Enter your question: ")
        if question.lower() == "exit":
            break

        answer = vqa.predict(image_path, question)
        print(f"Answer: {answer}")
