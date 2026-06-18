"""
Streaming inference / smoke-test for the fine-tuned Qwen3-0.6B math model.

Usage:
    python verify_local.py "Solve 2x + 5 = 13"
    python verify_local.py          # runs the default test question

Setup:
    1. This directory already contains the tokenizer + config files
       (config.json / tokenizer.json / tokenizer_config.json / vocab.json /
        merges.txt / generation_config.json).
    2. Place the fine-tuned `model.safetensors` (~1.2 GB, available on request)
       into this same directory.
    3. `from_pretrained` loads everything together.

If you hit a segfault on CPU:
    try dtype=torch.float32 or reduce max_new_tokens.
"""
import sys
from pathlib import Path
from threading import Thread

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODEL_DIR = Path(__file__).parent

DEFAULT_QUESTION = "Solve the equation 2x + 5 = 13. Show your reasoning step by step."


def load_model_and_tokenizer():
    print(f"[tokenizer] loading from {MODEL_DIR}")
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))

    print(f"[model] loading from {MODEL_DIR} (bfloat16, CPU)")
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR),
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model.eval()
    print(f"[model] loaded: {type(model).__name__}, param count ≈ {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    return model, tokenizer


def run_inference(model, tokenizer, question: str):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
    )
    print("\n[prompt preview]")
    print("-" * 60)
    print(prompt)
    print("-" * 60)

    inputs = tokenizer(prompt, return_tensors="pt")
    print(f"[prompt] {inputs.input_ids.shape[1]} input tokens")

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    gen_kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=256,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.1,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
    )

    thread = Thread(target=model.generate, kwargs=gen_kwargs, daemon=True)
    thread.start()

    print("\n[answer]")
    for token in streamer:
        print(token, end="", flush=True)
    print()


def main():
    question = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_QUESTION
    print(f"[question] {question}\n")

    model, tokenizer = load_model_and_tokenizer()
    run_inference(model, tokenizer, question)


if __name__ == "__main__":
    main()
