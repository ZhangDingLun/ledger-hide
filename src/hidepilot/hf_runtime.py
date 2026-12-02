"""Hugging Face runtime is imported lazily and GPU access requires explicit opt-in."""
from pathlib import Path
import subprocess
import json
import os


def check_model_reference(model_ref, allow_hub_download):
    if not allow_hub_download and not Path(model_ref).is_dir():
        raise RuntimeError(f"Model must be an existing LOCAL DIRECTORY: {model_ref}. Download explicitly yourself, or pass --allow-hub-download.")


def gpu_preflight(allow_gpu, min_free_gib=12.0, max_util=20):
    if not allow_gpu:
        raise RuntimeError("GPU execution requires --allow-gpu. CPU-only use the separate CPU commands.")
    try:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is not None and (not visible.strip() or visible.strip() == "-1"):
            raise RuntimeError("No CUDA device allocated")
        device = visible.split(",")[0].strip() if visible else None
        command = ["nvidia-smi", "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits"]
        if device:
            command += ["-i", device]
        raw = subprocess.check_output(
            command,
            text=True, timeout=8)
        lines = raw.strip().splitlines()
        if len(lines) != 1:
            raise RuntimeError("Set CUDA_VISIBLE_DEVICES to one scheduler-allocated GPU (prefer GPU UUID)")
        first = lines[0].split(",")
        free_mib, util = float(first[0]), float(first[1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as e:
        raise RuntimeError(f"Cannot verify GPU availability: {e}") from e
    if free_mib < min_free_gib * 1024 or util > max_util:
        raise RuntimeError(f"GPU BUSY: free={free_mib/1024:.1f} GiB, util={util:.1f}%. "
                           f"Require >= {min_free_gib} GiB and <= {max_util}% utilization. "
                           "Use the scheduler; do NOT kill existing jobs.")
    return {"free_gib": free_mib / 1024, "gpu_util_percent": util}


def load_hf(model_ref, allow_hub_download=False, adapter=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    check_model_reference(model_ref, allow_hub_download)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not visible in this process; obtain a GPU scheduler slot first")
    tokenizer = AutoTokenizer.from_pretrained(model_ref, local_files_only=not allow_hub_download, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_ref, local_files_only=not allow_hub_download,
                                                trust_remote_code=False, dtype="auto",
                                                attn_implementation="sdpa")
    model.to("cuda")
    if adapter:
        from peft import PeftModel
        if not Path(adapter).is_dir():
            raise RuntimeError(f"Adapter not found locally: {adapter}")
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return torch, tokenizer, model


def chat_tokens(tokenizer, system, user):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                             enable_thinking=False)
    except TypeError as e:
        # Not all models implement `enable_thinking` in the tokenizer Jinja template.
        # Distinguish missing support from other template failures.
        if "enable_thinking" not in str(e):
            raise
        return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)


def completion_ids(tokenizer, system, user, completion):
    prompt_ids = chat_tokens(tokenizer, system, user)
    target_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    if not isinstance(prompt_ids, list):
        prompt_ids = prompt_ids.tolist()
    return prompt_ids, target_ids + [tokenizer.eos_token_id]
