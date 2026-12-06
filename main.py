import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoTokenizer

from model.Qwen3 import Qwen3ForCausalLM, QwenConfig


def main():
    model_name = "Qwen/Qwen3-0.6B"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    texts = [
        "你好，介绍一下你自己。",
        "中国的首都是哪里？",
        "用一句话解释什么是人工智能。",
    ]

    path = hf_hub_download(model_name, filename="model.safetensors")
    weights = load_file(path, device="cpu")

    config = QwenConfig()
    model = Qwen3ForCausalLM(config)
    model.load_state_dict(weights, strict=True)
    model.eval()

    with torch.inference_mode():
        for text in texts:
            inputs = tokenizer(text, return_tensors="pt")["input_ids"]
            prompt_length = inputs.shape[1]

            for _ in range(32):
                logits = model(inputs)
                next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                inputs = torch.cat([inputs, next_token], dim=-1)

                if next_token.item() == tokenizer.eos_token_id:
                    break

            result = tokenizer.decode(
                inputs[0, prompt_length:],
                skip_special_tokens=True,
            )
            print(f"输入：{text}")
            print(f"续写：{result}")
            print()


if __name__ == "__main__":
    main()
