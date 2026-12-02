"""Before any training, audit label/prompt token budgets and arm identity."""
from pathlib import Path
import random
from .hf_runtime import check_model_reference, completion_ids
from .protocol import SYSTEM, user_prompt, gold_completion
from .numeric import decimal_to_text
from .io import read_jsonl, write_json, sha256


def audit_tokens(arm_files, model_ref, out, max_length=2048, tolerance=0.05,
                 allow_hub_download=False, steps=30, seed=42):
    from transformers import AutoTokenizer
    check_model_reference(model_ref, allow_hub_download)
    tok = AutoTokenizer.from_pretrained(model_ref, local_files_only=not allow_hub_download,
                                       trust_remote_code=False)
    if steps < 1:
        raise ValueError("steps must be positive")
    if not 0 <= tolerance < 1:
        raise ValueError("tolerance must be in [0,1)")
    stats = {}
    for arm_file in arm_files:
        data = list(read_jsonl(arm_file))
        if not data:
            raise ValueError(f"empty arm {arm_file}")
        total, supervised, lengths, target_lengths, excluded = 0, 0, [], [], []
        for example in data:
            prompt, target = completion_ids(tok, SYSTEM, user_prompt(example),
                                            gold_completion(example))
            length = len(prompt) + len(target)
            if length > max_length:
                excluded.append({"id": example["id"], "length": length})
            total += length
            supervised += len(target)
            lengths.append(length)
            target_lengths.append(len(target))
        # Audit exact training *exposure*, not only total pool tokens: training
        # samples one example per update and can stop before exhausting pool.
        schedule = [random.Random(seed + step // len(data)).sample(range(len(data)), len(data))[step % len(data)]
                    for step in range(steps)]
        scheduled_total = sum(lengths[i] for i in schedule)
        scheduled_supervised = sum(target_lengths[i] for i in schedule)
        name = Path(arm_file).stem
        if name in stats:
            raise ValueError("arm filenames must be unique")
        stats[name] = {"file": str(arm_file), "sha256": sha256(arm_file), "count": len(data),
                       "total_input_and_label_tokens": total, "supervised_answer_tokens": supervised,
                       "min_length": min(lengths), "max_length": max(lengths),
                       "overlong": excluded,
                       "scheduled_tokens": scheduled_total,
                       "scheduled_supervised_tokens": scheduled_supervised}
    counts = {v["count"] for v in stats.values()}
    totals = [v["total_input_and_label_tokens"] for v in stats.values()]
    ratio = (max(totals) - min(totals)) / max(totals)
    scheduled = [v["scheduled_tokens"] for v in stats.values()]
    scheduled_gap = (max(scheduled)-min(scheduled)) / max(scheduled)
    supervised = [v["scheduled_supervised_tokens"] for v in stats.values()]
    supervised_gap = (max(supervised)-min(supervised)) / max(supervised)
    ok = (len(counts) == 1 and ratio <= tolerance and scheduled_gap <= tolerance
          and supervised_gap <= tolerance and not any(v["overlong"] for v in stats.values()))
    report = {"status": "PASS" if ok else "BLOCKED_TOKEN_MISMATCH", "max_length": max_length,
              "tolerance": tolerance, "relative_token_gap": ratio,
              "scheduled_token_gap": scheduled_gap,
              "scheduled_supervised_gap": supervised_gap,
              "schedule_steps": steps, "schedule_seed": seed,
              "tokenizer_reference": model_ref,
              "arms": stats,
              "description": "Compares prompt+label tokens; label tokens also disclosed. No model loaded."}
    write_json(out, report)
    return report
