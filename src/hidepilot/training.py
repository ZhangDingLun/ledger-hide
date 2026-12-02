"""Minimal, explicit opt-in LoRA SFT; identical steps/budget per arm.

Not for QLoRA and no silent quantization. Run only on scheduled, sufficiently idle GPU.
"""
from pathlib import Path
import json
import random
import time
import platform
from .hf_runtime import gpu_preflight, check_model_reference, completion_ids
from .protocol import SYSTEM, user_prompt, gold_completion
from .io import read_jsonl, write_json, sha256
from .numeric import decimal_to_text


def train_lora(examples, output_dir, model_ref, token_report, admission_report, arm, seed=42, steps=30,
               learning_rate=1e-4, max_length=2048, rank=8, allow_gpu=False,
               allow_training=False, allow_hub_download=False, min_free_gib=12.0, max_util=20, gate_a_file=None):
    if not allow_training or not allow_gpu:
        raise RuntimeError("Training requires BOTH --allow-training and --allow-gpu")
    if not gate_a_file:
        raise RuntimeError("Missing Gate A artifact: --gate-a required before training")
    approved = json.loads(Path(gate_a_file).read_text(encoding="utf-8"))
    if approved.get("status") != "GATE_A_GO_TO_MANUAL_LORA_DECISION":
        raise RuntimeError("Gate A was not admitted. STOP")
    science = json.loads(Path(admission_report).read_text(encoding="utf-8"))
    if approved.get("source_hashes", {}).get("admission_file_sha256") != sha256(admission_report):
        raise RuntimeError("Gate A admitted a different admission report")
    if science.get("status") != "READY_FOR_MANUAL_TRAINING_DECISION":
        raise RuntimeError("Not admitted: output/error evidence gate did not pass")
    selection_file = Path(examples).parent / "selection_manifest.json"
    if not selection_file.is_file():
        raise RuntimeError("Missing selection manifest; cannot audit arm selection")
    selection_meta = json.loads(selection_file.read_text(encoding="utf-8"))
    if approved.get("source_hashes", {}).get("selection_file_sha256") != sha256(selection_file):
        raise RuntimeError("Gate A admitted a different selection pool")
    if selection_meta.get("selection_novelty_status") == "NO_DISTINCT_SELECTION_MECHANISM":
        raise RuntimeError("HIDE selection equivalent to strong simple baseline; STOP, do not train")
    if any(x.get("split") != "train" for x in read_jsonl(examples)):
        raise RuntimeError("Training split contains non-train records")
    report = json.loads(Path(token_report).read_text(encoding="utf-8"))
    if report.get("status") != "PASS":
        raise RuntimeError("Token audit was not PASS. Do not train.")
    arm_report = report["arms"].get(arm)
    if selection_meta.get("arms", {}).get(arm, {}).get("sha256") != sha256(examples):
        raise RuntimeError("Arm identity/hash mismatch against admitted selection")
    if arm_report is None or sha256(examples) != arm_report["sha256"]:
        raise RuntimeError("Arm identity/hash mismatch against token audit")
    if max_length != report["max_length"]:
        raise RuntimeError("max_length mismatch with frozen token report")
    if steps != report.get("schedule_steps") or seed != report.get("schedule_seed"):
        raise RuntimeError("training seed/steps mismatch with exposure-level token audit")
    if str(model_ref) != report.get("tokenizer_reference"):
        raise RuntimeError("model/tokenizer mismatch with token audit")
    target = Path(output_dir)
    if target.exists() and any(target.iterdir()):
        raise RuntimeError(f"Output directory already nonempty: {target}")
    gpu_info = gpu_preflight(allow_gpu, min_free_gib, max_util)
    check_model_reference(model_ref, allow_hub_download)
    started = time.monotonic()
    import torch
    import transformers, peft
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import LoraConfig, TaskType, get_peft_model
    torch.manual_seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    tok = AutoTokenizer.from_pretrained(model_ref, local_files_only=not allow_hub_download,
                                       trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_ref,
                 local_files_only=not allow_hub_download, dtype="auto",
                 trust_remote_code=False, attn_implementation="sdpa")
    model.to("cuda")
    model.config.use_cache = False
    config = LoraConfig(r=rank, lora_alpha=rank * 2, lora_dropout=0,
                        target_modules=["q_proj", "v_proj"], task_type=TaskType.CAUSAL_LM)
    model = get_peft_model(model, config)
    model.train()
    source = list(read_jsonl(examples))
    data = []
    for rec in source:
        prompt_ids, target_ids = completion_ids(tok, SYSTEM, user_prompt(rec),
                                                 gold_completion(rec))
        ids = prompt_ids + target_ids
        if len(ids) > max_length:
            raise RuntimeError(f"Overlong example {rec['id']} was not rejected by token audit")
        data.append((ids, [-100] * len(prompt_ids) + target_ids))
    if not data:
        raise RuntimeError("empty training source")
    if steps <= 0:
        raise ValueError("steps must be positive")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=learning_rate)
    losses = []
    try:
        for step in range(steps):
            # Same seeded permutation for all arms, but independent sample content.
            ix = random.Random(seed + step // len(data)).sample(range(len(data)), len(data))[step % len(data)]
            ids, labels = data[ix]
            x = torch.tensor([ids], device="cuda", dtype=torch.long)
            y = torch.tensor([labels], device="cuda", dtype=torch.long)
            mask = torch.ones_like(x)
            out = model(input_ids=x, attention_mask=mask, labels=y)
            loss = out.loss
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Nonfinite loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(float(loss.detach().cpu().item()))
    except Exception:
        # Deliberate fail-fast; avoid claiming a partial adapter as a completed run.
        raise
    target.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(target))
    tok.save_pretrained(str(target / "tokenizer_reference"))
    metadata = {"arm": arm, "seed": seed, "steps": steps, "learning_rate": learning_rate,
                "rank": rank, "base_model": model_ref, "train_sha256": sha256(examples),
                "token_audit_sha256": sha256(token_report), "admission_sha256": sha256(admission_report), "max_length": max_length,
                "loss_history": losses, "gpu_start_snapshot": gpu_info,
                "python": platform.python_version(), "torch": torch.__version__,
                "transformers": transformers.__version__, "peft": peft.__version__,
                "process_wall_seconds": round(time.monotonic() - started, 3),
                "warning": "Adapter trained; no generalization claim without independent evaluations."}
    write_json(target / "run_manifest.json", metadata)
    return {"saved_adapter": str(target), "final_loss": losses[-1], "steps": steps}
