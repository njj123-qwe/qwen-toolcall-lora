"""Industrial SFT + LoRA / 4-bit QLoRA Training Script (Qwen2.5 + PEFT + TRL).

Usage:
    # 1) 验证配置与数据管线（不下载模型、不占用 GPU）：
    python src/train_sft_lora.py --config configs/qwen25_1.5b_lora.yaml --dry-run

    # 2) 在 RTX 5070 Ti (12GB) 或云端 GPU 上正式启动微调：
    python src/train_sft_lora.py --config configs/qwen25_1.5b_lora.yaml
    python src/train_sft_lora.py --config configs/qwen25_7b_qlora.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load YAML config (uses PyYAML if installed, or minimal fallback parser for dry-run)."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        return yaml.safe_load(text)
    except ImportError:
        cfg: dict[str, Any] = {}
        current_list_key: str | None = None
        for raw_line in text.splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            if line.startswith("- ") and current_list_key:
                cfg[current_list_key].append(line[2:].strip().strip('"').strip("'"))
                continue
            current_list_key = None
            if ":" in line:
                key, val = line.split(":", 1)
                key = key.strip()
                val = val.strip()
                if val == "":
                    cfg[key] = []
                    current_list_key = key
                elif val.lower() in ("true", "false"):
                    cfg[key] = val.lower() == "true"
                else:
                    val_clean = val.strip('"').strip("'")
                    try:
                        cfg[key] = int(val_clean) if val_clean.isdigit() else float(val_clean)
                    except ValueError:
                        cfg[key] = val_clean
        return cfg


def count_jsonl_rows(path: str | Path) -> int:
    with Path(path).open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def run_dry_run(cfg: dict[str, Any], root: Path) -> dict[str, Any]:
    """Validate config keys, dataset paths, and JSONL ChatML structure without loading weights."""
    train_path = root / cfg["train_file"]
    val_path = root / cfg["val_file"]
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            f"数据集不存在：{train_path} 或 {val_path}，请先运行 `python src/data_pipeline.py`"
        )

    n_train = count_jsonl_rows(train_path)
    n_val = count_jsonl_rows(val_path)

    # Verify first record has valid ChatML messages
    first_row = json.loads(train_path.read_text(encoding="utf-8").splitlines()[0])
    assert "messages" in first_row and len(first_row["messages"]) == 3, "Invalid ChatML format"

    eff_batch = int(cfg["per_device_train_batch_size"]) * int(cfg["gradient_accumulation_steps"])
    steps_per_epoch = max(1, (n_train + eff_batch - 1) // eff_batch)

    summary = {
        "mode": "dry_run_validated",
        "model": cfg["model_name_or_path"],
        "quantization": "4-bit NF4 QLoRA" if cfg.get("use_qlora_4bit") else "BF16 LoRA",
        "lora_r": cfg["lora_r"],
        "lora_alpha": cfg["lora_alpha"],
        "target_modules": cfg["target_modules"],
        "train_samples": n_train,
        "val_samples": n_val,
        "effective_batch_size": eff_batch,
        "estimated_total_steps": steps_per_epoch * int(cfg["num_train_epochs"]),
    }
    return summary


def run_training(cfg: dict[str, Any], root: Path) -> None:
    """Run full SFT + LoRA / 4-bit QLoRA training on GPU via transformers + peft + trl."""
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    model_id = cfg["model_name_or_path"]
    use_qlora = bool(cfg.get("use_qlora_4bit", False))
    dtype = torch.bfloat16 if cfg.get("bf16", True) else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    quant_config = None
    if use_qlora:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=cfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_use_double_quant=bool(cfg.get("bnb_4bit_use_double_quant", True)),
            bnb_4bit_compute_dtype=dtype,
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=quant_config,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False

    if use_qlora:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
        )

    peft_config = LoraConfig(
        r=int(cfg["lora_r"]),
        lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        target_modules=list(cfg["target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )

    dataset = load_dataset(
        "json",
        data_files={
            "train": str(root / cfg["train_file"]),
            "validation": str(root / cfg["val_file"]),
        },
    )

    sft_args = SFTConfig(
        output_dir=str(root / cfg["output_dir"]),
        num_train_epochs=float(cfg["num_train_epochs"]),
        per_device_train_batch_size=int(cfg["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(cfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(cfg["gradient_accumulation_steps"]),
        learning_rate=float(cfg["learning_rate"]),
        warmup_ratio=float(cfg.get("warmup_ratio", 0.05)),
        lr_scheduler_type=str(cfg.get("lr_scheduler_type", "cosine")),
        weight_decay=float(cfg.get("weight_decay", 0.01)),
        bf16=bool(cfg.get("bf16", True)),
        gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
        logging_steps=int(cfg.get("logging_steps", 5)),
        eval_strategy="steps",
        eval_steps=int(cfg.get("eval_steps", 20)),
        save_steps=int(cfg.get("save_steps", 50)),
        save_total_limit=2,
        max_length=int(cfg.get("max_seq_length", 1024)),
        seed=int(cfg.get("seed", 42)),
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=sft_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        peft_config=peft_config,
    )

    trainer.train()
    adapter_dir = root / cfg["output_dir"] / "final_adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"LoRA Adapter 已保存至: {adapter_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="SFT + LoRA/QLoRA Training Script")
    parser.add_argument("--config", type=str, default="configs/qwen25_1.5b_lora.yaml")
    parser.add_argument("--dry-run", action="store_true", help="仅校验配置与数据集，不加载大模型")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    cfg_path = root / args.config if not Path(args.config).is_absolute() else Path(args.config)
    cfg = load_yaml_config(cfg_path)

    if args.dry_run:
        summary = run_dry_run(cfg, root)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    run_training(cfg, root)


if __name__ == "__main__":
    main()
