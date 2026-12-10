"""Enterprise Function Calling & Structured Extraction Data Engineering Pipeline.

Produces validated, deduplicated, stratified JSONL datasets:
- data/sft_train.jsonl  (ChatML messages format for SFTTrainer)
- data/sft_val.jsonl    (Held-out evaluation split)
- data/dpo_prefs.jsonl  (prompt / chosen / rejected preference pairs for DPOTrainer)
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "query_order_status": {
        "description": "查询用户订单的物流与履约状态",
        "required": ["order_id"],
        "properties": {
            "order_id": {"type": "string", "description": "订单编号，如 ORD-2026001"},
            "include_logistics": {"type": "boolean", "description": "是否返回物流轨迹"},
        },
    },
    "refund_order": {
        "description": "为指定订单发起退款申请",
        "required": ["order_id", "reason"],
        "properties": {
            "order_id": {"type": "string", "description": "订单编号"},
            "reason": {"type": "string", "description": "退款原因"},
            "amount": {"type": "number", "description": "退款金额（可选，默认全额）"},
        },
    },
    "create_it_ticket": {
        "description": "在企业 IT 工单系统创建故障报修或权限申请工单",
        "required": ["category", "priority", "summary"],
        "properties": {
            "category": {"type": "string", "enum": ["vpn", "database", "hardware", "access"]},
            "priority": {"type": "string", "enum": ["P0", "P1", "P2"]},
            "summary": {"type": "string", "description": "问题简要描述"},
        },
    },
    "query_employee_leave": {
        "description": "查询员工剩余年假与调休天数",
        "required": ["employee_id"],
        "properties": {
            "employee_id": {"type": "string", "description": "员工工号，如 EMP-1024"},
            "year": {"type": "integer", "description": "查询年份"},
        },
    },
}

SYSTEM_PROMPT = (
    "你是企业级 Function Calling 专家模型。请根据用户请求与可用工具定义，"
    "严格输出合法的纯 JSON 对象，严禁输出任何多余解释或 Markdown 代码块。\n"
    "输出格式：\n"
    '- 需要调用工具时：{"tool_name": "<工具名>", "arguments": {<参数键值对>}}\n'
    '- 参数缺失或无需调用工具时：{"tool_name": "no_tool", "arguments": {}, "reply": "<简短追问或说明>"}\n\n'
    f"可用工具列表：\n{json.dumps(TOOL_SCHEMAS, ensure_ascii=False)}"
)


def validate_tool_call_output(output_obj: dict[str, Any]) -> tuple[bool, str]:
    """Validate an assistant JSON payload against TOOL_SCHEMAS."""
    if not isinstance(output_obj, dict):
        return False, "Output must be a JSON object"

    tool_name = output_obj.get("tool_name")
    arguments = output_obj.get("arguments")
    if not isinstance(tool_name, str) or not isinstance(arguments, dict):
        return False, "Missing or invalid tool_name/arguments"

    if tool_name == "no_tool":
        if not isinstance(output_obj.get("reply", ""), str) or not output_obj.get("reply", "").strip():
            return False, "no_tool response requires a non-empty reply"
        return True, ""

    if tool_name not in TOOL_SCHEMAS:
        return False, f"Unknown tool_name: {tool_name}"

    schema = TOOL_SCHEMAS[tool_name]
    for req_field in schema["required"]:
        if req_field not in arguments or arguments[req_field] in (None, ""):
            return False, f"Missing required argument '{req_field}' for {tool_name}"

    props = schema["properties"]
    for key, val in arguments.items():
        if key not in props:
            return False, f"Unexpected argument '{key}' for {tool_name}"
        if "enum" in props[key] and val not in props[key]["enum"]:
            return False, f"Invalid enum value '{val}' for {key}"

    return True, ""


def _generate_seed_samples() -> list[dict[str, Any]]:
    """Build a diverse, realistic dataset covering all tools + missing-param abstentions."""
    samples: list[tuple[str, dict[str, Any]]] = []

    # 1. query_order_status
    order_templates = [
        ("帮我查一下订单 ORD-{n} 现在到哪了，顺便看下物流轨迹", True),
        ("查询订单号 ORD-{n} 的当前状态", False),
        ("ORD-{n} 发货了吗？把物流信息也拉出来", True),
        ("请核实订单 ORD-{n} 的履约进度", False),
        ("客户催单了，快查 ORD-{n} 的物流详情", True),
        ("麻烦查下订单 ORD-{n}", False),
    ]
    for idx, (tpl, inc_log) in enumerate(order_templates, start=1):
        for offset in (100, 200, 300):
            oid = f"ORD-{2026000 + idx * 10 + offset}"
            args: dict[str, Any] = {"order_id": oid}
            if inc_log:
                args["include_logistics"] = True
            samples.append((tpl.format(n=2026000 + idx * 10 + offset), {"tool_name": "query_order_status", "arguments": args}))

    # 2. refund_order
    refund_cases = [
        ("订单 ORD-2026501 收到商品破损，帮我申请全额退款", "ORD-2026501", "商品破损", None),
        ("ORD-2026502 买错了尺寸，麻烦退 199.5 元", "ORD-2026502", "尺码拍错", 199.5),
        ("请帮客户把 ORD-2026503 退款，原因是发货超时", "ORD-2026503", "发货超时", None),
        ("订单 ORD-2026504 少发一件，部分退款 88 元", "ORD-2026504", "少发漏发", 88.0),
        ("客户取消了 ORD-2026505，走退款流程，理由是不想要了", "ORD-2026505", "客户取消订单", None),
        ("ORD-2026506 质量问题退 320 元", "ORD-2026506", "商品质量问题", 320.0),
        ("把订单 ORD-2026507 退掉吧，重复下单了", "ORD-2026507", "重复下单", None),
        ("ORD-2026508 包装严重挤压，申请退款 150 元", "ORD-2026508", "包装破损", 150.0),
    ]
    for q, oid, reason, amt in refund_cases:
        args = {"order_id": oid, "reason": reason}
        if amt is not None:
            args["amount"] = amt
        samples.append((q, {"tool_name": "refund_order", "arguments": args}))

    # 3. create_it_ticket
    ticket_cases = [
        ("生产数据库从库延迟飙升，赶紧建个 P0 数据库工单！", "database", "P0", "生产数据库从库延迟飙升"),
        ("我连不上公司 VPN 了，帮忙提一个 P1 工单", "vpn", "P1", "无法连接公司 VPN"),
        ("申请开通分析库只读权限，优先级 P2 就可以", "access", "P2", "申请开通分析库只读权限"),
        ("笔记本电脑充电口接触不良，建个 P2 硬件报修单", "hardware", "P2", "笔记本电脑充电口接触不良"),
        ("核心交易库主节点连接数打满，立即提 P0 工单", "database", "P0", "核心交易库主节点连接数打满"),
        ("新入职同事需要 GitLab 和堡垒机权限，提个 P1 权限单", "access", "P1", "新员工申请 GitLab 与堡垒机权限"),
        ("上海办公室 VPN 认证频繁掉线，急需处理 P1", "vpn", "P1", "上海办公室 VPN 认证频繁掉线"),
        ("测试机 GPU 显存报错 ECC error，建一个 P1 硬件工单", "hardware", "P1", "测试机 GPU 显存报错 ECC error"),
    ]
    for q, cat, prio, summary in ticket_cases:
        samples.append((q, {"tool_name": "create_it_ticket", "arguments": {"category": cat, "priority": prio, "summary": summary}}))

    # 4. query_employee_leave
    leave_cases = [
        ("帮我查一下工号 EMP-1008 今年还剩多少年假", "EMP-1008", 2026),
        ("查询 EMP-2045 的 2025 年剩余年假和调休", "EMP-2045", 2025),
        ("EMP-3012 还有几天调休？", "EMP-3012", None),
        ("查下工号 EMP-1099 2026 年的休假余额", "EMP-1099", 2026),
        ("请帮我看看 EMP-4510 的年假情况", "EMP-4510", None),
        ("工号 EMP-5120 2026 年剩余年假查询", "EMP-5120", 2026),
    ]
    for q, emp_id, yr in leave_cases:
        args = {"employee_id": emp_id}
        if yr is not None:
            args["year"] = yr
        samples.append((q, {"tool_name": "query_employee_leave", "arguments": args}))

    # 5. Abstention / Clarification (no_tool) — crucial to prevent hallucinated parameters!
    abstention_cases = [
        ("帮我查一下我的订单状态", "请提供您的订单编号（例如 ORD-2026001），我再为您查询。"),
        ("我要申请退款，商品坏了", "请提供需要退款的订单编号，我才能为您发起退款申请。"),
        ("查一下我今年还剩几天年假", "请提供您的员工工号（例如 EMP-1024），以便查询剩余年假。"),
        ("明天北京天气怎么样？", "当前仅支持企业订单、IT 工单与员工年假查询，暂不支持天气查询。"),
        ("帮我写一首关于秋天的五言绝句", "当前助手仅处理企业内部工具调用任务，暂不提供诗词创作服务。"),
        ("我想报修一下电脑，但不知道怎么填", "请说明具体故障描述与期望优先级（P0/P1/P2），我来帮您创建硬件报修工单。"),
    ]
    for q, reply in abstention_cases:
        samples.append((q, {"tool_name": "no_tool", "arguments": {}, "reply": reply}))

    # Validate & deduplicate
    seen_queries: set[str] = set()
    cleaned: list[dict[str, Any]] = []
    for user_q, target_obj in samples:
        norm_q = user_q.strip()
        if norm_q in seen_queries:
            continue
        ok, err = validate_tool_call_output(target_obj)
        if not ok:
            raise ValueError(f"Invalid sample for '{norm_q}': {err}")
        seen_queries.add(norm_q)
        cleaned.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": norm_q},
                {"role": "assistant", "content": json.dumps(target_obj, ensure_ascii=False)},
            ],
            "tool_category": target_obj["tool_name"],
        })
    return cleaned


def _generate_dpo_pairs() -> list[dict[str, str]]:
    """Build DPO (chosen vs rejected) pairs targeting real Function Calling failure modes."""
    raw_pairs = [
        # Failure mode 1: Chatty filler / Markdown fences vs pure strict JSON
        (
            "帮我查一下订单 ORD-2026888 的物流轨迹",
            json.dumps({"tool_name": "query_order_status", "arguments": {"order_id": "ORD-2026888", "include_logistics": True}}, ensure_ascii=False),
            '好的，我来帮您调用查询工具：\n```json\n{"tool_name": "query_order_status", "arguments": {"order_id": "ORD-2026888"}}\n```',
        ),
        # Failure mode 2: Hallucinating a fake order_id when user didn't provide one
        (
            "帮我把昨天买的那个订单退了吧，质量太差了",
            json.dumps({"tool_name": "no_tool", "arguments": {}, "reply": "请提供需要退款的具体订单编号，我再为您提交退款申请。"}, ensure_ascii=False),
            json.dumps({"tool_name": "refund_order", "arguments": {"order_id": "ORD-0000001", "reason": "质量差"}}, ensure_ascii=False),
        ),
        # Failure mode 3: Inventing an invalid enum value for category/priority
        (
            "公司 VPN 连不上了，赶紧建个高优工单",
            json.dumps({"tool_name": "create_it_ticket", "arguments": {"category": "vpn", "priority": "P1", "summary": "公司 VPN 无法连接"}}, ensure_ascii=False),
            json.dumps({"tool_name": "create_it_ticket", "arguments": {"category": "network", "priority": "HIGH", "summary": "VPN 故障"}}, ensure_ascii=False),
        ),
        # Failure mode 4: Hallucinating employee_id instead of asking for clarification
        (
            "看看我今年还有几天年假没休",
            json.dumps({"tool_name": "no_tool", "arguments": {}, "reply": "请提供您的员工工号（如 EMP-1024），我立即为您查询。"}, ensure_ascii=False),
            json.dumps({"tool_name": "query_employee_leave", "arguments": {"employee_id": "EMP-0001", "year": 2026}}, ensure_ascii=False),
        ),
        # Failure mode 5: Calling wrong tool for out-of-domain query
        (
            "今天沪深300指数涨了多少？",
            json.dumps({"tool_name": "no_tool", "arguments": {}, "reply": "当前仅支持企业订单、IT 工单与年假查询，暂不支持股市行情查询。"}, ensure_ascii=False),
            json.dumps({"tool_name": "query_order_status", "arguments": {"order_id": "HS300"}}, ensure_ascii=False),
        ),
    ]
    return [
        {"prompt": f"{SYSTEM_PROMPT}\n\n用户请求：{q}", "chosen": chosen, "rejected": rejected}
        for q, chosen, rejected in raw_pairs
    ]


def build_datasets(output_dir: str | Path = "data", val_ratio: float = 0.2, seed: int = 42) -> dict[str, int]:
    """Generate stratified SFT train/val JSONL files and DPO preference JSONL file."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    all_samples = _generate_seed_samples()
    rng = random.Random(seed)

    # Stratified split by tool_category so every tool appears in both train and val
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for s in all_samples:
        by_cat.setdefault(s["tool_category"], []).append(s)

    train_set: list[dict[str, Any]] = []
    val_set: list[dict[str, Any]] = []
    for cat, items in sorted(by_cat.items()):
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_ratio)))
        val_set.extend(items[:n_val])
        train_set.extend(items[n_val:])

    rng.shuffle(train_set)
    rng.shuffle(val_set)

    dpo_pairs = _generate_dpo_pairs()

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write_jsonl(out / "sft_train.jsonl", train_set)
    _write_jsonl(out / "sft_val.jsonl", val_set)
    _write_jsonl(out / "dpo_prefs.jsonl", dpo_pairs)

    return {"sft_train": len(train_set), "sft_val": len(val_set), "dpo_prefs": len(dpo_pairs)}


if __name__ == "__main__":
    counts = build_datasets(Path(__file__).resolve().parent.parent / "data")
    print("数据集构建完成:", counts)
