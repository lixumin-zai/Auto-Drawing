#!/usr/bin/env python3
"""Pi-Style Closed-Loop Multi-Turn Multimodal Agent Harness for Auto-Draw Studio.

Mirrors mask-labeling/backend/harness.py:
- Transparent `while turn < max_turns and cost < max_cost_cny:` tool-calling loop
- Supports Mode A (image-annotate), Mode B (text-to-handwriting), Mode C (query-synth)
- Injects rendered composite + mask + trajectory QA comparison strips back into the VLM for self-correction
- Tracks exact input/cache-hit/output token usage & CNY cost
- Exposes async NDJSON event emitter for live streaming in FastAPI & CLI execution
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Awaitable, Callable
import httpx
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from core.image_io import image_to_base64_jpeg, load_dotenv_files, load_image_from_data_url_or_path
from engine.exporters import build_meta_payload, build_trajectories_payload, export_bundle_to_dir, image_to_data_url
from engine.ir import DEFAULT_PEN_PRESETS, DEFAULT_WRITER_PROFILES, PAPER_PRESETS, DrawDocument
from engine.renderer import render_draw_document
from engine.svg_rough import PRIMITIVE_CATALOG
from session import AutoDrawSession

load_dotenv_files()

SYSTEM_PROMPT = f"""你是 Auto-Draw Studio 的自动手写字迹与书写轨迹生成 Agent。
你的职责是将任务规划为精确、美观、无印刷字碰撞的声明式手写图层，经由确定性单线笔顺与 SVG 手写化引擎渲染出：
1) 逼真合成图；2) 像素级精确二值 Mask；3) 完整带时间戳与压力的书写轨迹（trajectories）。

## 坐标系约定
- 所有工具坐标均为原图 **0–1000 归一化坐标**：`bbox_norm = [xmin, ymin, xmax, ymax]`，`points_norm = [[x, y], ...]`。
- 你可以使用轻量级内联公式语法（无需重型 LaTeX）：`x^2`、`a_1`、`\\frac{{分子}}{{分母}}`、`\\sqrt{{内容}}`、`\\vec{{F}}` 及常用符号 `∠△⊥∥∵∴π±×÷≤≥≠≈°→⇌`。
- 可选写字人人设（`writer_profile`）：{', '.join(DEFAULT_WRITER_PROFILES.keys())}。可通过 `writer_overrides.layout_messiness`（`0.0..2.0`，默认 `1.0`）调节版面随性度（行首漂移、行斜率、OU 基线起伏、手绘图表不规则度）。
- 可选笔刷（`pen_preset`）：{', '.join(DEFAULT_PEN_PRESETS.keys())}（含 `fountain_black` 钢笔、`gel_blue`/`gel_black`/`gel_red` 中性笔、`ballpoint_blue` 圆珠笔、`pencil_2b` 铅笔、`highlighter_yellow`/`highlighter_green` 荧光笔）。
- 可选光影质感（`compositor_config.photo_look`）：`clean` | `photo`（自然台灯实拍光影）| `scan`（扫描件）。
- 可选纸张（`paper_preset`，仅纯文本无底图模式）：{', '.join(PAPER_PRESETS.keys())}。
- 可选内置原语（`primitive`）：{', '.join(sorted(PRIMITIVE_CATALOG.keys()))}。

## 标准闭环流程
1. 调用 `plan_draw_task` 设定任务模式、全局人设、纸张或目标 Query 清单。
2. 若有底图：先按需调用 `detect_writing_zones` / `crop_zoom` 精确定位填空横线、括号区间或空白答题区，避免压盖印刷文字。
3. 调用 `upsert_text_layer`、`upsert_primitive_layer`、`upsert_svg_layer`、`upsert_freehand_layer` 或 `run_python_draw` 写入所有手写内容与标注。
   - 学生答题常用 `gel_blue` / `gel_black` / `pencil_2b`；教师批改常用 `gel_red` + `writer_profile="teacher_red"`。
   - 圈选、下划线、高亮、涂改、打勾打叉应设 `allow_overlap_printed=true`。
4. 调用 `render_and_verify` 触发确定性审计并查看回传的三联自检图（合成图 | Mask 叠加图 | 书写轨迹时序图）。
5. 若肉眼检查或审计发现压字、偏位、字号过大/过小、内容遗漏或视觉违和，立刻调用 `upsert_*` / `delete_layer` 增量修正并再次 `render_and_verify`。
6. 确认最新自检图无误后，调用 `confirm_visual_review(preview_revision=..., note=...)` 再调用 `finish(summary=...)` 结束。
"""


def get_openai_tool_schemas() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "plan_draw_task",
                "description": "规划手写生成任务：设置模式、标题、写字人人设、纸张（无底图时）以及 Mode C 下的目标 Query 列表。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "mode": {"type": "string", "enum": ["image-annotate", "text-to-handwriting", "query-synth"]},
                        "title": {"type": "string"},
                        "instruction": {"type": "string"},
                        "writer_profile": {"type": "string", "enum": list(DEFAULT_WRITER_PROFILES.keys())},
                        "writer_overrides": {
                            "type": "object",
                            "description": "可选覆写，如 {\"layout_messiness\": 1.3, \"slant_deg\": 3.0, \"stroke_jitter\": 0.35}",
                        },
                        "photo_look": {"type": "string", "enum": ["clean", "photo", "scan"]},
                        "paper_preset": {"type": "string", "enum": list(PAPER_PRESETS.keys())},
                        "width": {"type": "integer"},
                        "height": {"type": "integer"},
                        "seed": {"type": "integer"},
                        "queries": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "query_id": {"type": "string"},
                                    "query_type": {"type": "string"},
                                    "query": {"type": "string"},
                                    "target_layer_ids": {"type": "array", "items": {"type": "string"}},
                                    "expected_geometry": {"type": "string", "enum": ["region", "line", "point", "none"]},
                                },
                                "required": ["query_id", "query_type", "query"],
                            },
                        },
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "crop_zoom",
                "description": "裁切并放大底图或合成图的局部区域（附 0-1000 标尺）以便精准定位书写坐标。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "bbox_norm": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "source": {"type": "string", "enum": ["base", "composite"]},
                    },
                    "required": ["bbox_norm"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "detect_writing_zones",
                "description": "在底图指定 0-1000 框内自动检测填空横线基线、括号空位和空白书写区域，返回精确坐标与预览图。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "bbox_norm": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "kind": {"type": "string", "enum": ["auto", "blank_line", "bracket", "free_space"]},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "upsert_text_layer",
                "description": "新增或修改一条手写文本/轻量化数学公式图层（自动按单线笔顺库渲染并生成轨迹与 Mask）。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "layer_id": {"type": "string"},
                        "text": {"type": "string", "description": "支持中英数、多行\\n、上标^、下标_、\\frac{a}{b}、\\sqrt{x} 与数理化符号"},
                        "bbox_norm": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "label": {"type": "string"},
                        "semantic_role": {"type": "string"},
                        "bind_target": {"type": "string"},
                        "query_refs": {"type": "array", "items": {"type": "string"}},
                        "font_size_px": {"type": "number"},
                        "line_spacing": {"type": "number"},
                        "align": {"type": "string", "enum": ["left", "center", "right"]},
                        "pen_preset": {"type": "string", "enum": list(DEFAULT_PEN_PRESETS.keys())},
                        "writer_profile": {"type": "string", "enum": list(DEFAULT_WRITER_PROFILES.keys())},
                        "jitter_scale": {"type": "number"},
                        "ligature_override": {"type": "number"},
                        "rotation_deg": {"type": "number"},
                        "allow_overlap_printed": {"type": "boolean"},
                    },
                    "required": ["layer_id", "text", "bbox_norm"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "upsert_primitive_layer",
                "description": "新增或修改手绘教学/批注原语（打勾/半勾/打叉/圈选/下划线/波浪线/箭头/虚线辅助线/直角标/涂改/荧光笔等）。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "layer_id": {"type": "string"},
                        "primitive": {"type": "string", "enum": sorted(PRIMITIVE_CATALOG.keys())},
                        "bbox_norm": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "points_norm": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                        "primitive_params": {"type": "object"},
                        "label": {"type": "string"},
                        "semantic_role": {"type": "string"},
                        "bind_target": {"type": "string"},
                        "query_refs": {"type": "array", "items": {"type": "string"}},
                        "pen_preset": {"type": "string", "enum": list(DEFAULT_PEN_PRESETS.keys())},
                        "writer_profile": {"type": "string", "enum": list(DEFAULT_WRITER_PROFILES.keys())},
                        "jitter_scale": {"type": "number"},
                        "allow_overlap_printed": {"type": "boolean"},
                    },
                    "required": ["layer_id", "primitive"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "upsert_svg_layer",
                "description": "新增或修改自定义 SVG 轮廓（图表、几何图形、流程图、箭头组合等），自动转为手绘笔迹与书写轨迹。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "layer_id": {"type": "string"},
                        "svg": {"type": "string"},
                        "bbox_norm": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "label": {"type": "string"},
                        "semantic_role": {"type": "string"},
                        "pen_preset": {"type": "string", "enum": list(DEFAULT_PEN_PRESETS.keys())},
                        "writer_profile": {"type": "string", "enum": list(DEFAULT_WRITER_PROFILES.keys())},
                        "jitter_scale": {"type": "number"},
                        "allow_overlap_printed": {"type": "boolean"},
                    },
                    "required": ["layer_id", "svg", "bbox_norm"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "upsert_freehand_layer",
                "description": "直接写入自定义手绘多笔画折线轨迹（0-1000 归一化坐标）。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "layer_id": {"type": "string"},
                        "freehand_strokes_norm": {
                            "type": "array",
                            "items": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                        },
                        "label": {"type": "string"},
                        "semantic_role": {"type": "string"},
                        "pen_preset": {"type": "string", "enum": list(DEFAULT_PEN_PRESETS.keys())},
                    },
                    "required": ["layer_id", "freehand_strokes_norm"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_python_draw",
                "description": "在安全子进程沙箱中执行纯 Python 几何代码，将 `result` 设为 `{strokes_norm}`、`{svg}` 或 `{layers}`。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {"type": "string"},
                        "layer_id": {"type": "string"},
                        "bbox_norm": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "pen_preset": {"type": "string"},
                        "label": {"type": "string"},
                    },
                    "required": ["code"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "delete_layer",
                "description": "删除指定的图层。",
                "parameters": {
                    "type": "object",
                    "properties": {"layer_id": {"type": "string"}},
                    "required": ["layer_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "render_and_verify",
                "description": "渲染当前全部图层，运行印刷碰撞/越界/轨迹/Query 确定性审计，并返回三联视觉自检图供肉眼验收。",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "confirm_visual_review",
                "description": "查看最新三联自检图后提交明确验收结论，解锁 finish。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "preview_revision": {"type": "integer"},
                        "note": {"type": "string"},
                    },
                    "required": ["preview_revision", "note"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "finish",
                "description": "确认所有图层已渲染并通过视觉自检后结束任务。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "summary": {"type": "string"},
                        "allow_partial": {"type": "boolean"},
                    },
                    "required": ["summary"],
                },
            },
        },
    ]


def resolve_vlm_config(
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    url = (base_url or os.getenv("AUTODRAW_BASE_URL") or os.getenv("REFDET_BASE_URL") or "").strip().rstrip("/")
    key = (api_key or os.getenv("AUTODRAW_API_KEY") or os.getenv("REFDET_API_KEY") or "").strip()
    mdl = (model or os.getenv("AUTODRAW_MODEL") or os.getenv("REFDET_MODEL") or "doubao-seed-2-1-pro-260915").strip()
    timeout = float(os.getenv("AUTODRAW_TIMEOUT") or os.getenv("REFDET_TIMEOUT") or "180")
    reasoning = (os.getenv("AUTODRAW_REASONING_EFFORT") or os.getenv("REFDET_REASONING_EFFORT") or "").strip()
    if not reasoning and any(k in mdl.lower() for k in ("seed-2", "seed-1-6", "thinking")):
        reasoning = "minimal"
    pricing = {
        "input_per_m": float(os.getenv("AUTODRAW_PRICE_INPUT_PER_M") or os.getenv("REFDET_PRICE_INPUT_PER_M") or "4.8"),
        "output_per_m": float(os.getenv("AUTODRAW_PRICE_OUTPUT_PER_M") or os.getenv("REFDET_PRICE_OUTPUT_PER_M") or "24.0"),
        "cache_hit_per_m": float(os.getenv("AUTODRAW_PRICE_CACHE_HIT_PER_M") or os.getenv("REFDET_PRICE_CACHE_HIT_PER_M") or "1.2"),
        "currency": os.getenv("AUTODRAW_CURRENCY", "CNY"),
    }
    return {
        "base_url": url,
        "api_key": key,
        "model": mdl,
        "timeout": timeout,
        "reasoning_effort": reasoning,
        "pricing": pricing,
    }


def compute_usage_cost(usage: dict[str, Any], pricing: dict[str, Any]) -> tuple[float, dict[str, int]]:
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    details = usage.get("prompt_tokens_details") or {}
    cached_tokens = int(details.get("cached_tokens") or usage.get("cached_prompt_tokens") or 0)
    uncached = max(0, prompt_tokens - cached_tokens)
    cost = (
        uncached * pricing["input_per_m"]
        + cached_tokens * pricing["cache_hit_per_m"]
        + completion_tokens * pricing["output_per_m"]
    ) / 1_000_000.0
    return cost, {
        "prompt_tokens": prompt_tokens,
        "uncached_input_tokens": uncached,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


async def run_auto_draw_harness(
    *,
    instruction: str,
    mode: str = "image-annotate",
    base_image: Image.Image | None = None,
    initial_document: DrawDocument | None = None,
    max_turns: int = 10,
    max_cost_cny: float = 1.0,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    on_event: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    llm_caller: Callable[[list[dict[str, Any]], list[dict[str, Any]]], Awaitable[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Run closed-loop multimodal Auto-Draw Agent Harness (supports real OpenAI-compat API or injected mock caller)."""
    cfg = resolve_vlm_config(base_url=base_url, api_key=api_key, model=model)
    if llm_caller is None and (not cfg["base_url"] or not cfg["api_key"]):
        raise RuntimeError(
            "未配置多模态模型接口：请在 .env 中设置 AUTODRAW_BASE_URL 与 AUTODRAW_API_KEY（或 REFDET_*），"
            "或使用无需密钥的演示模式 / 当前会话 $auto-draw 插件。"
        )

    session = AutoDrawSession(document=initial_document, base_image=base_image)
    if initial_document is None:
        session.document = session.document.model_copy(
            update={"mode": mode, "instruction": instruction}  # type: ignore[arg-type]
        )

    async def emit(ev: dict[str, Any]) -> None:
        if on_event is not None:
            await on_event(ev)

    await emit({
        "type": "start",
        "mode": session.document.mode,
        "width": session.document.width,
        "height": session.document.height,
        "max_turns": max_turns,
        "max_cost_cny": max_cost_cny,
        "model": cfg["model"],
        "pricing": cfg["pricing"],
    })

    user_parts: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"任务模式：{session.document.mode}\n"
                f"画布尺寸：{session.document.width} x {session.document.height}\n"
                f"任务要求：{instruction}\n\n"
                "请先规划任务，按需定位空白书写区域，写入所有手写文本/公式/SVG/批注原语，调用 render_and_verify 审图修正，最后 confirm_visual_review 并 finish。"
            ),
        }
    ]
    if base_image is not None:
        b64 = image_to_base64_jpeg(base_image, max_side=1500)
        user_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_parts},
    ]
    tools = get_openai_tool_schemas()

    total_cost = 0.0
    total_tokens = {"uncached_input_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    total_calls = 0
    stop_reason = "max_turns"
    turns_trace: list[dict[str, Any]] = []

    async def call_openai(msgs: list[dict[str, Any]], t_defs: list[dict[str, Any]]) -> dict[str, Any]:
        if llm_caller is not None:
            return await llm_caller(msgs, t_defs)
        endpoint = f"{cfg['base_url']}/chat/completions"
        body: dict[str, Any] = {
            "model": cfg["model"],
            "messages": msgs,
            "tools": t_defs,
            "tool_choice": "auto",
            "temperature": 0.2,
        }
        if cfg["reasoning_effort"] and cfg["reasoning_effort"].lower() != "off":
            body["reasoning_effort"] = cfg["reasoning_effort"]
        headers = {"Authorization": f"Bearer {cfg['api_key']}", "Content-Type": "application/json"}
        async with httpx.AsyncClient(timeout=cfg["timeout"]) as client:
            resp = await client.post(endpoint, headers=headers, json=body)
            resp.raise_for_status()
            return resp.json()

    for turn in range(1, max_turns + 1):
        if total_cost >= max_cost_cny:
            stop_reason = "budget_reached"
            await emit({"type": "budget_reached", "turn": turn, "cumulative_cost": round(total_cost, 5)})
            break

        await emit({
            "type": "turn_start",
            "turn": turn,
            "max_turns": max_turns,
            "progress": round((turn - 1) / max(1, max_turns), 2),
            "cumulative_cost": round(total_cost, 5),
        })
        t0 = time.perf_counter()
        raw_resp = await call_openai(messages, tools)
        total_calls += 1
        turn_cost, tok = compute_usage_cost(raw_resp.get("usage") or {}, cfg["pricing"])
        total_cost += turn_cost
        for k in total_tokens:
            total_tokens[k] += tok[k]

        msg = (raw_resp.get("choices") or [{}])[0].get("message") or {}
        tool_calls = msg.get("tool_calls") or []
        assistant_content = msg.get("content") or ""

        messages.append({
            "role": "assistant",
            "content": assistant_content,
            **({"tool_calls": tool_calls} if tool_calls else {}),
        })

        await emit({
            "type": "assistant_response",
            "turn": turn,
            "assistant_note": assistant_content[:240],
            "tool_count": len(tool_calls),
            "turn_cost": round(turn_cost, 5),
            "cumulative_cost": round(total_cost, 5),
            **tok,
        })

        if not tool_calls:
            stop_reason = "no_tool_calls"
            break

        pending_visuals: list[tuple[str, Image.Image]] = []
        turn_tool_logs: list[dict[str, Any]] = []

        for tc_idx, tc in enumerate(tool_calls):
            tc_id = tc.get("id") or f"call_{turn}_{tc_idx}"
            fn = tc.get("function") or {}
            fn_name = fn.get("name") or ""
            raw_args = fn.get("arguments") or "{}"
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                parsed_args = {}

            await emit({"type": "tool_start", "turn": turn, "call_id": tc_id, "name": fn_name})
            t_tool0 = time.perf_counter()
            tool_out = session.execute_tool(fn_name, parsed_args)
            dur_ms = int((time.perf_counter() - t_tool0) * 1000)

            vis_img = tool_out.pop("visual_image", None)
            if isinstance(vis_img, Image.Image):
                pending_visuals.append((fn_name, vis_img))

            messages.append({
                "role": "tool",
                "tool_call_id": tc_id,
                "name": fn_name,
                "content": json.dumps(
                    {"ok": tool_out["ok"], "summary": tool_out["summary"], "data": tool_out.get("data")},
                    ensure_ascii=False,
                ),
            })

            ev_end: dict[str, Any] = {
                "type": "tool_end",
                "turn": turn,
                "call_id": tc_id,
                "name": fn_name,
                "ok": tool_out["ok"],
                "result_summary": tool_out["summary"],
                "duration_ms": dur_ms,
                "layer_count": len(session.document.layers),
                "repair_count": session.repair_count,
                "has_visual_feedback": vis_img is not None,
            }
            if isinstance(vis_img, Image.Image):
                ev_end["visual_preview"] = image_to_data_url(vis_img, "JPEG", quality=82)
            await emit(ev_end)
            turn_tool_logs.append({"name": fn_name, "ok": tool_out["ok"], "summary": tool_out["summary"], "duration_ms": dur_ms})

        # Feed visual observations (crop_zoom / detect_writing_zones / render_and_verify) back to VLM!
        if pending_visuals and not session.finished:
            obs_parts: list[dict[str, Any]] = [
                {
                    "type": "text",
                    "text": (
                        f"以下是第 {turn} 轮工具返回的可视化观察图（当前文档版本 rev={session.doc_revision}）。"
                        "请仔细肉眼检查笔迹位置、是否压盖印刷文字、字号与风格是否自然、Mask 与书写轨迹是否完整；"
                        "若有问题请直接微调图层并重新 render_and_verify，确认无误请调用 confirm_visual_review 后 finish。"
                    ),
                }
            ]
            for vname, vimg in pending_visuals[-2:]:
                b64 = image_to_base64_jpeg(vimg, max_side=1400, quality=85)
                obs_parts.append({"type": "text", "text": f"[{vname} 视觉反馈]"})
                obs_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
            messages.append({"role": "user", "content": obs_parts})

        turns_trace.append({
            "turn": turn,
            "duration_ms": int((time.perf_counter() - t0) * 1000),
            "turn_cost": round(turn_cost, 5),
            "tools": turn_tool_logs,
        })
        await emit({"type": "turn_end", "turn": turn, "layer_count": len(session.document.layers), "repair_count": session.repair_count})

        if session.finished:
            stop_reason = "finished"
            break

    # Guarantee final render even if stopped early due to budget/turns
    final_render = render_draw_document(session.document, base_image=session.base_image)
    result_payload = {
        "mode": session.document.mode,
        "stop_reason": stop_reason,
        "finished": session.finished,
        "finish_summary": session.finish_summary,
        "review_note": session.review_note,
        "repair_count": session.repair_count,
        "document": session.document.model_dump(),
        "meta": build_meta_payload(final_render),
        "trajectories": build_trajectories_payload(final_render),
        "audit": final_render.audit.model_dump(),
        "composite_image": image_to_data_url(final_render.composite_image, "PNG"),
        "ink_alpha_image": image_to_data_url(final_render.ink_alpha_image, "PNG"),
        "all_mask_image": image_to_data_url(Image.fromarray(final_render.all_mask_u8, mode="L"), "PNG"),
        "mask_overlay_image": image_to_data_url(final_render.mask_overlay_image, "JPEG", quality=88),
        "trajectory_preview_image": image_to_data_url(final_render.trajectory_preview_image, "JPEG", quality=88),
        "compare_grid_image": image_to_data_url(final_render.compare_grid_image, "JPEG", quality=88),
        "cost": {
            "currency": cfg["pricing"]["currency"],
            "model": cfg["model"],
            "total_calls": total_calls,
            "total_cost": round(total_cost, 5),
            **total_tokens,
        },
        "turns": turns_trace,
        "_render_result": final_render,
    }
    public_result = {k: v for k, v in result_payload.items() if k != "_render_result"}
    await emit({"type": "result", "result": public_result})
    return result_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-Draw closed-loop Agent Harness CLI")
    parser.add_argument("--image", help="Optional base image path (Mode A / C)")
    parser.add_argument("--mode", choices=["image-annotate", "text-to-handwriting", "query-synth"], default="image-annotate")
    parser.add_argument("--instruction", "-i", required=True, help="Task prompt / text / query specification")
    parser.add_argument("--output-dir", "-o", default="out/harness_run", help="Output bundle directory")
    parser.add_argument("--model", help="Override VLM model name")
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--max-cost", type=float, default=1.0)
    args = parser.parse_args()

    base_img = load_image_from_data_url_or_path(args.image) if args.image else None
    mode = args.mode if args.image else ("query-synth" if args.mode == "query-synth" else "text-to-handwriting")

    async def _log(ev: dict[str, Any]) -> None:
        t = ev.get("type")
        if t in ("start", "turn_start", "tool_end", "budget_reached"):
            print(f"[{t}] {ev.get('name') or ''} {ev.get('result_summary') or ev.get('model') or ''}")

    res = asyncio.run(
        run_auto_draw_harness(
            instruction=args.instruction,
            mode=mode,
            base_image=base_img,
            max_turns=args.max_turns,
            max_cost_cny=args.max_cost,
            model=args.model,
            on_event=_log,
        )
    )
    out_dir = Path(args.output_dir)
    paths = export_bundle_to_dir(res["_render_result"], out_dir, include_zip=True)
    (out_dir / "trace.json").write_text(
        json.dumps({"cost": res["cost"], "turns": res["turns"], "stop_reason": res["stop_reason"]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[done] exported to {out_dir}: {json.dumps(paths, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
