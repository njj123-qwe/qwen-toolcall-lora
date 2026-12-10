# Qwen-ToolCall-LoRA：垂直领域 Function Calling 大模型微调与对齐工程

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PEFT](https://img.shields.io/badge/PEFT-LoRA%20%2F%20QLoRA-orange.svg)](https://github.com/huggingface/peft)
[![TRL](https://img.shields.io/badge/TRL-SFT%20%2B%20DPO-purple.svg)](https://github.com/huggingface/trl)

一套面向企业级 **Function Calling / 结构化 JSON 抽取** 场景的大模型微调全链路工程项目。完整覆盖 **手写 PyTorch LoRA 底层原理 → 数据工程（Schema 校验 / 去重 / 分层切分）→ SFT + LoRA / 4-bit NF4 QLoRA 训练 → DPO 偏好对齐（消除废话与编造参数）→ LoRA 权重合并与 vLLM/Ollama 导出 → 4 维度自动化评测 Benchmark**。

---

## 一、全链路微调工程架构

```mermaid
flowchart LR
    A[原始业务工具 Schema] --> B[data_pipeline.py<br/>ChatML 构造 / 校验 / 分层切分]
    B --> C1[sft_train.jsonl & sft_val.jsonl]
    B --> C2[dpo_prefs.jsonl<br/>chosen vs rejected]

    C1 --> D[train_sft_lora.py<br/>SFTTrainer + BF16 LoRA / 4-bit QLoRA]
    D --> E[merge_and_export.py<br/>merge_and_unload 合并权重]
    C2 --> F[train_dpo.py<br/>DPOTrainer 偏好对齐]
    E --> F

    F --> G[evaluate.py<br/>纯JSON率 / 函数名 / 参数合规 / 缺参拒答]
    G --> H[vLLM / Ollama 生产部署]
```

---

## 二、核心模块与学习重点

| 模块文件 | 核心作用 | 面试高频考点 |
| :--- | :--- | :--- |
| `src/lora_from_scratch.py` | 纯 PyTorch 手写 `LoRALinear` 与显存估算器 | `A` Kaiming 初始化、`B` 全 0 初始化原因；`scaling = alpha / r`；`merge_weights()` 零推理延迟原理 |
| `src/data_pipeline.py` | 构造、Schema 强校验并分层切分 SFT & DPO 数据集 | 防数据泄露分层切分；加入 `no_tool` 负样本防止参数缺失时盲目编造 |
| `src/train_sft_lora.py` | 工业级 `SFTTrainer` + `LoraConfig` + `BitsAndBytesConfig` | 4-bit NF4 双重量化（QLoRA）、Gradient Checkpointing、梯度累积等效 Batch Size、Cosine Warmup |
| `src/train_dpo.py` | 基于 `DPOTrainer` 的偏好对齐 | SFT 与 DPO 分工：SFT 学格式与领域知识，DPO 用 `chosen/rejected` 压制废话与幻觉 |
| `src/merge_and_export.py` | `PeftModel.merge_and_unload()` 权重合并 | 合并后消除推理期 Adapter 矩阵额外开销，兼容 vLLM 与 llama.cpp GGUF |
| `src/evaluate.py` | 4 维度 Function Calling 自动化评测 | 纯 JSON 合法率、Tool Name Accuracy、Argument Exact Match、Abstention Accuracy |

---

## 三、12GB 显存（如 RTX 5070 Ti）配置与显存估算

| 配置方案 | 配置文件 | 精度与量化 | 估算训练显存峰值 | 适用场景 |
| :--- | :--- | :--- | :---: | :--- |
| **Qwen2.5-1.5B-Instruct** | `configs/qwen25_1.5b_lora.yaml` | BF16 LoRA (`r=16, α=32`) | ~6.5 GB | 快速实验、高吞吐边缘端侧部署 |
| **Qwen2.5-7B-Instruct** | `configs/qwen25_7b_qlora.yaml` | 4-bit NF4 QLoRA + Double Quant | ~10.2 GB | 高精度企业级结构化抽取与工具调用 |

---

## 四、快速验证（无需 GPU）与真机训练命令

### 1. 零 GPU 本地验证全链路（不下载模型）

```bash
# 生成并校验 SFT / DPO 数据集
python src/data_pipeline.py

# 查看手写 LoRA 参数占比与显存估算
python src/lora_from_scratch.py

# Dry-run 校验 1.5B LoRA 与 7B QLoRA 配置及数据格式
python src/train_sft_lora.py --config configs/qwen25_1.5b_lora.yaml --dry-run
python src/train_sft_lora.py --config configs/qwen25_7b_qlora.yaml --dry-run
python src/train_dpo.py --dry-run

# 离线验证评测管线与指标报表
python src/evaluate.py --mock-eval

# 运行单元测试
python -m unittest discover -s tests -v
```

### 2. 在 GPU（本地 RTX 5070 Ti 或云端 A10/A100）上正式微调

```bash
pip install -r requirements.txt

# Step 1: SFT + LoRA 微调
python src/train_sft_lora.py --config configs/qwen25_1.5b_lora.yaml

# Step 2: 合并 LoRA 权重
python src/merge_and_export.py \
  --base-model Qwen/Qwen2.5-1.5B-Instruct \
  --adapter-path outputs/qwen25-1.5b-toolcall-lora/final_adapter \
  --output-dir merged_model/qwen25-1.5b-toolcall

# Step 3: DPO 偏好对齐（可选进阶）
python src/train_dpo.py --base-model merged_model/qwen25-1.5b-toolcall

# Step 4: 微调前后真实对比评测
python src/evaluate.py --model-path Qwen/Qwen2.5-1.5B-Instruct
python src/evaluate.py --model-path merged_model/qwen25-1.5b-toolcall
```
