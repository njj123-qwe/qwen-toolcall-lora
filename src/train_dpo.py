"""DPO (Direct Preference Optimization) Alignment Script using TRL DPOTrainer.

目标：在 SFT 微调之后，利用 (prompt, chosen, rejected) 偏好对进一步对齐模型：
- 消除多余寒暄与 Markdown 代码块围栏，稳定输出纯 JSON；
- 抑制参数缺失时的编造幻觉，学会主动返回 `no_tool` 追问用户。

Usage:
    python src/train_dpo.py --dry-run
    python src/train_dpo.py --base-model outputs/qwen25-1.5b-toolcall-lora/merged
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def run_dry_run(dpo_file: Path) -> dict:
    if not dpo_file.exists():
        raise FileNotFoundError(f"DPO 数据集不存在：{dpo_file}")
    rows = [json.loads(line) for line in dpo_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    for idx, r in enumerate(rows):
        for field in ("prompt", "chosen", "rejected"):
            assert field in r and isinstance(r[field], str) and r[field].strip(), f"Row {idx} missing {field}"
    return {
        "mode": "dpo_dry_run_validated",
        "dpo_pairs": len(rows),
        "sample_chosen": rows[0]["chosen"],
        "sample_rejected_preview": rows[0]["rejected"][:60],
    }


def run_dpo_training(
    *,
    base_model: str,
    dpo_file: Path,
    output_dir: Path,
    beta: float = 0.1,
    learning_rate: float = 5e-5,
    epochs: int = 2,
) -> None:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )

    dataset = load_dataset("json", data_files={"train": str(dpo_file)})["train"]

    dpo_args = DPOConfig(
        output_dir=str(output_dir),
        beta=beta,
        learning_rate=learning_rate,
        num_train_epochs=epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=1,
        save_strategy="epoch",
        report_to="none",
    )

    trainer = DPOTrainer(
        model=model,
        args=dpo_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.model.save_pretrained(str(output_dir / "dpo_adapter"))
    tokenizer.save_pretrained(str(output_dir / "dpo_adapter"))
    print(f"DPO 对齐 Adapter 已保存至: {output_dir / 'dpo_adapter'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="DPO Alignment Script")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--dpo-file", type=str, default="data/dpo_prefs.jsonl")
    parser.add_argument("--output-dir", type=str, default="outputs/qwen25-1.5b-toolcall-dpo")
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    dpo_path = root / args.dpo_file

    if args.dry_run:
        print(json.dumps(run_dry_run(dpo_path), ensure_ascii=False, indent=2))
        return

    run_dpo_training(
        base_model=args.base_model,
        dpo_file=dpo_path,
        output_dir=root / args.output_dir,
        beta=args.beta,
    )


if __name__ == "__main__":
    main()
