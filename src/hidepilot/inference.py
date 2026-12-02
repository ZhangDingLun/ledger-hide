"""Deterministic local Qwen inference. Refuses to run against busy GPU by default."""
from pathlib import Path
import time
import platform
from .hf_runtime import gpu_preflight, load_hf, chat_tokens
from .protocol import SYSTEM, user_prompt, parse_final
from .numeric import score_answer
from .io import read_jsonl, write_jsonl, write_json, sha256


def infer(examples, out, model_ref, allow_gpu=False, allow_hub_download=False,
          adapter=None, min_free_gib=12.0, max_util=20, max_new_tokens=96,
          max_input_tokens=3072, limit=0):
    if adapter:
        import json
        run_info = Path(adapter) / "run_manifest.json"
        if run_info.is_file():
            recorded_base = json.loads(run_info.read_text(encoding="utf-8")).get("base_model")
            if recorded_base != model_ref:
                raise RuntimeError(f"Adapter was trained for {recorded_base!r}, not {model_ref!r}")
    started = time.monotonic()
    gpu_stats = gpu_preflight(allow_gpu, min_free_gib, max_util)
    torch, tok, model = load_hf(model_ref, allow_hub_download, adapter)
    model.eval()
    predictions, n_valid = [], 0
    ids = set()
    for index, rec in enumerate(read_jsonl(examples)):
        if limit > 0 and index >= limit:
            break
        if str(rec["id"]) in ids:
            raise ValueError("duplicate example ID")
        ids.add(str(rec["id"]))
        prompt_ids = chat_tokens(tok, SYSTEM, user_prompt(rec))
        if len(prompt_ids) > max_input_tokens:
            predictions.append({"id": rec["id"], "status": "INPUT_TOO_LONG", "value": None,
                                "input_tokens": len(prompt_ids), "output_tokens": 0, "raw": ""})
            continue
        inputs = torch.tensor([prompt_ids], device=model.device)
        with torch.no_grad():
            outputs = model.generate(inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                     pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
        suffix = outputs[0, len(prompt_ids):].tolist()
        raw = tok.decode(suffix, skip_special_tokens=True).strip()
        truncated = (len(suffix) >= max_new_tokens and suffix[-1] != tok.eos_token_id)
        parsed = parse_final(raw, truncated=truncated)
        n_valid += parsed["status"] == "VALID"
        correct = None
        if parsed["status"] == "VALID":
            try:
                correct = score_answer(parsed["value"], rec["answer"])
            except ValueError:
                correct = None
        predictions.append({"id": rec["id"], "status": parsed["status"],
                            "value": parsed["value"], "correct": correct, "raw": raw,
                            "input_tokens": len(prompt_ids), "output_tokens": len(suffix),
                            "truncated": truncated, "family": rec.get("family")})
    write_jsonl(out, predictions)
    count = len(predictions)
    import transformers
    meta = {"model": model_ref, "adapter": adapter, "examples_sha256": sha256(examples),
            "count": count, "format_valid": n_valid, "valid_fraction": n_valid / count if count else 0,
            "gpu_snapshot": gpu_stats, "max_new_tokens": max_new_tokens,
            "python": platform.python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__,
            "total_input_tokens": sum(x["input_tokens"] for x in predictions),
            "total_output_tokens": sum(x["output_tokens"] for x in predictions),
            "process_wall_seconds": round(time.monotonic() - started, 3),
            "max_input_tokens": max_input_tokens, "config": "do_sample=False;enable_thinking=False",
            "scoring": "direct_numeric_1pct_proxy_NOT_official_FinQA_program_execution_accuracy"}
    write_json(str(out) + ".manifest.json", meta)
    return meta
