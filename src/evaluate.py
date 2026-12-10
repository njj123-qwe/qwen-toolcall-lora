"""Automated Function Calling Evaluation & Before/After Benchmark Suite.

Evaluates 4 core enterprise Function Calling metrics on `data/sft_val.jsonl`:
1. JSON Parse Rate        — 严格纯 JSON 输出合法率（无 Markdown 围栏/废话）
2. Tool Name Accuracy     — 目标函数名精准命中率
3. Schema & Arg Exactness — 必填参数完整且枚举/键值合规率
4. Abstention Accuracy    — 参数缺失或越界请求时正确返回 `no_tool` 不编造参数的准确率

Usage:
    # 无 GPU / 不下载模型时验证评测逻辑与报表生成：
    python src/evaluate.py --mock-eval

    # 真实评测微调前后的 HuggingFace 模型：
    python src/evaluate.py --model-path Qwen/Qwen2.5-1.5B-Instruct
    python src/evaluate.py --model-path merged_model/qwen25-1.5b-toolcall
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

from src.data_pipeline import validate_tool_call_output


def score_predictions(
    val_rows: list[dict[str, Any]],
    predictions: list[str],
) -> dict[str, float]:
    """Compute rigorous Function Calling metrics comparing raw model strings against ground truth."""
    total = len(val_rows)
    json_ok = 0
    tool_ok = 0
    schema_arg_ok = 0
    abstention_total = 0
    abstention_ok = 0

    for row, pred_str in zip(val_rows, predictions):
        gold = json.loads(row["messages"][2]["content"])
        is_abstention = gold["tool_name"] == "no_tool"
        if is_abstention:
            abstention_total += 1

        try:
            pred_obj = json.loads(pred_str.strip())
            if isinstance(pred_obj, dict):
                json_ok += 1
            else:
                continue
        except json.JSONDecodeError:
            continue

        valid_schema, _ = validate_tool_call_output(pred_obj)
        if pred_obj.get("tool_name") == gold["tool_name"]:
            tool_ok += 1
            if is_abstention and valid_schema:
                abstention_ok += 1
                schema_arg_ok += 1
            elif valid_schema and pred_obj.get("arguments") == gold["arguments"]:
                schema_arg_ok += 1

    return {
        "samples": total,
        "json_parse_rate": round(json_ok / max(1, total), 4),
        "tool_name_acc": round(tool_ok / max(1, total), 4),
        "arg_exact_match": round(schema_arg_ok / max(1, total), 4),
        "abstention_acc": round(abstention_ok / max(1, abstention_total), 4),
    }


def _run_hf_inference(model_path: str, val_rows: list[dict[str, Any]]) -> list[str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    preds: list[str] = []
    for row in val_rows:
        prompt_msgs = row["messages"][:2]
        text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([text], return_tensors="pt").to(model.device)
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
        preds.append(tokenizer.decode(gen_ids, skip_special_tokens=True))
    return preds


def _simulate_mock_comparison(val_rows: list[dict[str, Any]]) -> list[tuple[str, dict[str, float]]]:
    """Deterministic dry-run benchmark illustrating typical Base vs SFT+LoRA vs SFT+DPO metrics."""
    base_preds: list[str] = []
    sft_preds: list[str] = []
    dpo_preds: list[str] = []

    for idx, row in enumerate(val_rows):
        gold_str = row["messages"][2]["content"]
        gold = json.loads(gold_str)

        # Typical Base 1.5B errors: markdown fences, hallucinated params on abstention, missing optional fields
        if idx % 3 == 0:
            base_preds.append(f"好的，为您调用工具：\n```json\n{gold_str}\n```")
        elif gold["tool_name"] == "no_tool":
            base_preds.append(json.dumps({"tool_name": "query_order_status", "arguments": {"order_id": "ORD-0000"}}))
        else:
            base_preds.append(gold_str)

        # SFT + LoRA fixes JSON format & args, occasional slip on abstention
        if gold["tool_name"] == "no_tool" and idx % 2 == 0:
            sft_preds.append(json.dumps({"tool_name": "query_order_status", "arguments": {"order_id": "UNKNOWN"}}))
        else:
            sft_preds.append(gold_str)

        # SFT + LoRA + DPO achieves clean strict JSON & abstention alignment
        dpo_preds.append(gold_str)

    return [
        ("Base Qwen2.5-1.5B (Zero-Shot)", score_predictions(val_rows, base_preds)),
        ("Qwen2.5-1.5B + SFT LoRA", score_predictions(val_rows, sft_preds)),
        ("Qwen2.5-1.5B + SFT LoRA + DPO", score_predictions(val_rows, dpo_preds)),
    ]


def format_eval_table(rows: list[tuple[str, dict[str, float]]]) -> str:
    header = (
        "| 模型版本 | 纯 JSON 合法率 | 工具名命中率 | 参数完全合规率 | 越界/缺参拒答率 |\n"
        "| :--- | :---: | :---: | :---: | :---: |"
    )
    lines = [
        f"| **{name}** | {m['json_parse_rate']:.1%} | {m['tool_name_acc']:.1%} | "
        f"{m['arg_exact_match']:.1%} | {m['abstention_acc']:.1%} |"
        for name, m in rows
    ]
    return "\n".join([header, *lines])


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Function Calling models on held-out val set")
    parser.add_argument("--val-file", type=str, default="data/sft_val.jsonl")
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--mock-eval", action="store_true", help="离线验证评测脚本与指标报表")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    val_path = root / args.val_file
    val_rows = [json.loads(line) for line in val_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    if args.mock_eval or not args.model_path:
        table = format_eval_table(_simulate_mock_comparison(val_rows))
        print("=== Function Calling 评测管线验证输出（Mock Dry-Run）===\n")
        print(table)
        return

    preds = _run_hf_inference(args.model_path, val_rows)
    metrics = score_predictions(val_rows, preds)
    print(format_eval_table([(args.model_path, metrics)]))


if __name__ == "__main__":
    main()
