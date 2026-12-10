"""Unit tests for Qwen Tool-Call LoRA Fine-Tuning Pipeline (zero GPU / zero download)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.data_pipeline import build_datasets, validate_tool_call_output
from src.evaluate import score_predictions
from src.lora_from_scratch import compute_lora_param_stats
from src.train_dpo import run_dry_run as dpo_dry_run
from src.train_sft_lora import load_yaml_config, run_dry_run as sft_dry_run

ROOT = Path(__file__).resolve().parent.parent


class TestFineTuningPipeline(unittest.TestCase):
    def test_lora_param_stats(self) -> None:
        stats = compute_lora_param_stats(in_features=1536, out_features=1536, rank=16, num_layers=28)
        self.assertGreater(stats.total_params, 0)
        self.assertLess(stats.trainable_ratio, 0.03)
        self.assertLess(stats.estimated_adamw_state_mb, 200.0)

    def test_schema_validation(self) -> None:
        ok, _ = validate_tool_call_output({
            "tool_name": "create_it_ticket",
            "arguments": {"category": "vpn", "priority": "P1", "summary": "VPN 掉线"},
        })
        self.assertTrue(ok)

        bad, err = validate_tool_call_output({
            "tool_name": "create_it_ticket",
            "arguments": {"category": "invalid_cat", "priority": "P1", "summary": "test"},
        })
        self.assertFalse(bad)
        self.assertIn("Invalid enum", err)

    def test_datasets_and_dry_runs(self) -> None:
        counts = build_datasets(ROOT / "data")
        self.assertGreaterEqual(counts["sft_train"], 30)
        self.assertGreaterEqual(counts["sft_val"], 8)
        self.assertGreaterEqual(counts["dpo_prefs"], 5)

        for cfg_name in ("qwen25_1.5b_lora.yaml", "qwen25_7b_qlora.yaml"):
            cfg = load_yaml_config(ROOT / "configs" / cfg_name)
            summary = sft_dry_run(cfg, ROOT)
            self.assertEqual(summary["mode"], "dry_run_validated")
            self.assertGreater(summary["estimated_total_steps"], 0)

        dpo_summary = dpo_dry_run(ROOT / "data" / "dpo_prefs.jsonl")
        self.assertEqual(dpo_summary["mode"], "dpo_dry_run_validated")

    def test_evaluation_scoring(self) -> None:
        val_rows = [
            json.loads(line)
            for line in (ROOT / "data" / "sft_val.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        perfect_preds = [r["messages"][2]["content"] for r in val_rows]
        metrics = score_predictions(val_rows, perfect_preds)
        self.assertEqual(metrics["json_parse_rate"], 1.0)
        self.assertEqual(metrics["tool_name_acc"], 1.0)
        self.assertEqual(metrics["arg_exact_match"], 1.0)
        self.assertEqual(metrics["abstention_acc"], 1.0)


if __name__ == "__main__":
    unittest.main()
