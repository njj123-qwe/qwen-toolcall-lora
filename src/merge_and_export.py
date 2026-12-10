"""Merge LoRA Adapter into Base Model for Zero-Overhead Inference & GGUF / vLLM Export.

Usage:
    python src/merge_and_export.py \
        --base-model Qwen/Qwen2.5-1.5B-Instruct \
        --adapter-path outputs/qwen25-1.5b-toolcall-lora/final_adapter \
        --output-dir merged_model/qwen25-1.5b-toolcall
"""

from __future__ import annotations

import argparse
from pathlib import Path


def merge_lora_adapter(base_model: str, adapter_path: str, output_dir: str) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] 加载基座模型: {base_model}")
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    print(f"[2/3] 挂载并合并 LoRA Adapter: {adapter_path}")
    peft_model = PeftModel.from_pretrained(model, adapter_path)
    merged_model = peft_model.merge_and_unload()

    print(f"[3/3] 保存合并后的完整权重至: {out}")
    merged_model.save_pretrained(str(out), safe_serialization=True)
    tokenizer.save_pretrained(str(out))

    print("\n合并完成！后续部署参考命令：")
    print(f"  - vLLM 高吞吐推理: vllm serve {out} --port 8000")
    print(f"  - Ollama 本地部署: 使用 llama.cpp convert_hf_to_gguf.py 转为 Q4_K_M GGUF 后 `ollama create`")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA adapter into base HuggingFace model")
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--adapter-path", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="merged_model/qwen25-toolcall")
    args = parser.parse_args()
    merge_lora_adapter(args.base_model, args.adapter_path, args.output_dir)


if __name__ == "__main__":
    main()
