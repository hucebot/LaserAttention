import os
import json

from openai import OpenAI
from typing import Dict, Any
from llama_cpp import Llama, LlamaGrammar


def convert_to_template(user_prompt: str, system_prompt: str, template: str) -> str:
    if template == 'Orca-Vicuna':
        # SYSTEM: {system_message}
        # USER: {prompt}
        # ASSISTANT:
        return f'SYSTEM: {system_prompt}\nUSER: {user_prompt}\nASSISTANT:'
    elif template == 'Llama-2-Chat':
        # [INST] <<SYS>>
        # You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe.  Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature. If a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information.
        # <</SYS>>
        # {prompt}[/INST]
        return f'[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n{user_prompt}[/INST]'
    elif template == 'Orca-Hashes':
        # ### System:
        # {system_message}

        # ### User:
        # {prompt}

        # ### Assistant:
        return f'### System:\n{system_prompt}\n\n### User:\n{user_prompt}\n\n### Assistant:'
    elif template == 'Alpaca':
        # Below is an instruction that describes a task. Write a response that appropriately completes the request.

        # ### Instruction:
        # {prompt}

        # ### Response:
        return f'Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n{system_prompt}{user_prompt}\n\n### Response:'
    elif template == "ChatML":
        # <|im_start|>system
        # {system_message}<|im_end|>
        # <|im_start|>user
        # {prompt}<|im_end|>
        # <|im_start|>assistant
        return f'<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant'
    elif template == "Vicuna":
        # A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions. USER: {prompt} ASSISTANT:
        return f'A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user\'s questions. USER:{system_prompt}\n {user_prompt} ASSISTANT:'
    elif template == "Llama-3":
        # <|begin_of_text|><|start_header_id|>system<|end_header_id|>

        # {system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>

        # {prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
        return f'<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{user_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>'

    elif template == "phi":
        return f'<|system|>\n{system_prompt}<|end|>\n<|user|>\n{user_prompt}<|end|>\n<|assistant|>'

    else:
        return f'{system_prompt}\nUser:\n{user_prompt}'


def covert_to_template_with_examples(user_prompt: str, system_prompt: str, examples: dict, history: list[dict], template: str) -> str:

    if len(history) > 0 and template != "Llama-3":
        exit(
            f"Only Llama3 has history, need to implement for template {template}")
    if template == "ChatML":
        # <|im_start|>system
        # {system_message}<|im_end|>
        # <|im_start|>user
        # {prompt}<|im_end|>
        # <|im_start|>assistant

        prompt = ""

        # let's start by adding the system prompt
        prompt += f'<|im_start|>system\n{system_prompt}<|im_end|>\n'

        # now we add every example
        for ex in examples:
            prompt += f'<|im_start|>user\n{ex["user"]}<|im_end|>\n<|im_start|>assistant\n{ex["assistant"]}<|im_end|>\n'

        # finally we add the user prompt
        prompt += f'<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant'
        return prompt

    elif template == "Orca-Vicuna":
        # SYSTEM: {system_message}
        # USER: {prompt}
        # ASSISTANT:
        prompt = ""
        prompt += f'SYSTEM: {system_prompt}\n'
        for ex in examples:
            prompt += f'USER: {ex["user"]}\nASSISTANT: {ex["assistant"]}\n'
        prompt += f'USER: {user_prompt}\nASSISTANT:'
        return prompt

    elif template == "Llama-3":
        # <|begin_of_text|><|start_header_id|>system<|end_header_id|>
        #
        # {system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>
        #
        # {prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

        prompt = ""
        prompt += f'<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system_prompt}<|eot_id|>'
        for ex in examples:
            prompt += f'<|start_header_id|>user<|end_header_id|>\n{ex["user"]}\n<|start_header_id|>assistant<|end_header_id|>\n{ex["assistant"]}\n'

        for ex in history:
            prompt += f'<|start_header_id|>user<|end_header_id|>\n{ex["user"]}\n<|start_header_id|>assistant<|end_header_id|>\n{ex["assistant"]}\n'

        prompt += f'<|start_header_id|>user<|end_header_id|>\n{user_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>'
        return prompt

    elif template == "phi":
        # f'<|system|>\n{system_prompt}<|end|>\n<|user|>\n{user_prompt}<|end|>\n<|assistant|>'
        prompt = ""
        prompt += f'<|system|>\n{system_prompt}<|end|>\n'
        for ex in examples:
            prompt += f'<|user|>\n{ex["user"]}<|end|>\n<|assistant|>\n{ex["assistant"]}<|end|>\n'
        prompt += f'<|user|>\n{user_prompt}<|end|>\n<|assistant|>'
        return prompt
    else:
        prompt = ""
        prompt += f'{system_prompt}\n'
        for ex in examples:
            prompt += f'User: {ex["user"]}\nAssistant: {ex["assistant"]}\n'
        prompt += f'User: {user_prompt}'
        return prompt


def build_messages_gpt(prompt_json, user_prompt, history):
    messages = []

    messages.append(
        {"role": "system", "content": prompt_json["system_prompt"]})

    for example in prompt_json["examples"]:
        messages.append({"role": "user", "content": example["user"]})
        messages.append({"role": "assistant", "content": example["assistant"]})

    for example in history:
        messages.append({"role": "user", "content": example["user"]})
        messages.append({"role": "assistant", "content": example["assistant"]})

    # now we add the user prompt
    messages.append({"role": "user", "content": user_prompt})

    return messages


class LLM():
    def __init__(self, use_gpt: bool = True, llm_path: str = None, template: str = "Orca-Vicuna", debug: bool = False):
        # LLM
        self.use_gpt = use_gpt
        self.debug = debug
        self.histories = {
            "information_retrieval": [],
            "keypoint_prediction": [],
            "hri": []
        }
        self.system_prompts = json.load(
            open("prompts/prompts_pretty_copy.json"))["prompts"]

        if self.use_gpt:
            # read openai_key from environment variable
            openai_key = os.getenv("OPENAI_KEY")

            if openai_key is None:
                raise Exception("OpenAI key not set")
            self.client = OpenAI(api_key=openai_key)
        else:
            if self.debug:
                print("Loading LLM...")

            self.model = Llama(self.llm_path, n_gpu_layers=32,
                               verbose=False, n_ctx=2048)

    def prompt_llm(self, user_prompt: str, llm_selector: str, temperature: float = 0.2) -> Dict[str, Any]:
        prompts = self.system_prompts[llm_selector]

        if self.use_gpt:
            model = "gpt-4o" if llm_selector == "keypoint_prediction" else "gpt-4o-mini"
            messages = build_messages_gpt(
                prompts, user_prompt, self.histories[llm_selector])
            completion = self.client.chat.completions.create(
                model=model,
                response_format={"type": "json_object"},
                messages=messages,
                temperature=temperature,
                max_tokens=1024
            )
            response = completion.choices[0].message.content
        else:
            final_prompt = covert_to_template_with_examples(
                user_prompt, prompts["system_prompt"], prompts["examples"], self.histories[llm_selector], self.template)
            print("Final Prompt: ", final_prompt)
            # now we also need to load the corresponding grammar
            grammar = LlamaGrammar.from_file(
                f"grammars/{llm_selector}.gbnf", verbose=False)
            response = self.model(final_prompt, max_tokens=1024, grammar=grammar)[
                "choices"][0]["text"]

        # Update and clean the histories
        self.histories[llm_selector].append(
            {"user": user_prompt, "assistant": response})
        if len(self.histories[llm_selector]) > 10:
            self.histories[llm_selector].pop(0)

        # All responses are in json, so parse them to a dict
        response = json.loads(response)

        if self.debug:
            print("="*10)
            print(f"{llm_selector} response")
            print(response)
            print("="*10)

        return response

    def predict_point(self, user_prompt: str) -> Dict[str, Any]:
        return self.prompt_llm(user_prompt, "keypoint_prediction", temperature=0.1)

    def information_retrieval(self, user_prompt: str) -> Dict[str, Any]:
        return self.prompt_llm(user_prompt, "information_retrieval")

    def talk_to_human(self, user_prompt: str) -> Dict[str, Any]:
        return self.prompt_llm(user_prompt, "hri", temperature=0.7)

    def test_llms(self, llm_name: str = "information_retrieval"):
        # Get user input:
        user_input = ""
        while user_input != "exit":
            user_input = input("Enter a prompt: ")
            response = self.prompt_llm(user_input, llm_name)
            # pretty print the json response
            print(json.dumps(response, indent=4))
        pass
