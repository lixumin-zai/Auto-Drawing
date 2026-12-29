"""AST-validated subprocess Python sandbox for procedural diagram/stroke generation (`run_python_draw`)."""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from typing import Any

FORBIDDEN_NODES = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)
FORBIDDEN_NAMES = {
    "__import__", "open", "exec", "eval", "compile", "input", "breakpoint",
    "getattr", "setattr", "delattr", "globals", "locals", "vars", "dir",
}


def validate_python_ast(code: str) -> None:
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, FORBIDDEN_NODES):
            raise ValueError(f"Sandbox forbids {type(node).__name__} statements.")
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            raise ValueError(f"Sandbox forbids identifier `{node.id}`.")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError(f"Sandbox forbids dunder attribute `{node.attr}`.")


_RUNNER_TEMPLATE = r'''
import json, math, sys

payload = json.loads(sys.stdin.read())
width = int(payload["width"])
height = int(payload["height"])
bbox = payload.get("bbox")

def arc_points(cx, cy, rx, ry, start_deg, end_deg, steps=24):
    return [
        [round(cx + rx * math.cos(math.radians(start_deg + (end_deg - start_deg) * i / steps)), 2),
         round(cy + ry * math.sin(math.radians(start_deg + (end_deg - start_deg) * i / steps)), 2)]
        for i in range(steps + 1)
    ]

def bezier_curve(ctrl, steps=24):
    n = len(ctrl) - 1
    out = []
    for k in range(steps + 1):
        t = k / steps
        x = y = 0.0
        for i, (px, py) in enumerate(ctrl):
            c = math.comb(n, i) * ((1 - t) ** (n - i)) * (t ** i)
            x += c * px
            y += c * py
        out.append([round(x, 2), round(y, 2)])
    return out

def line_points(x1, y1, x2, y2, steps=10):
    return [[round(x1 + (x2 - x1) * i / steps, 2), round(y1 + (y2 - y1) * i / steps, 2)] for i in range(steps + 1)]

def regular_polygon(cx, cy, r, sides=6, rotation_deg=-90.0):
    pts = [
        [round(cx + r * math.cos(math.radians(rotation_deg + 360.0 * i / sides)), 2),
         round(cy + r * math.sin(math.radians(rotation_deg + 360.0 * i / sides)), 2)]
        for i in range(sides)
    ]
    pts.append(pts[0])
    return pts

safe_builtins = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict, "enumerate": enumerate,
    "float": float, "int": int, "len": len, "list": list, "max": max, "min": min,
    "pow": pow, "range": range, "round": round, "set": set, "sorted": sorted,
    "str": str, "sum": sum, "tuple": tuple, "zip": zip, "True": True, "False": False, "None": None,
}
ns = {
    "__builtins__": safe_builtins,
    "math": math,
    "width": width,
    "height": height,
    "bbox": bbox,
    "arc_points": arc_points,
    "bezier_curve": bezier_curve,
    "line_points": line_points,
    "regular_polygon": regular_polygon,
    "result": None,
}
exec(compile(payload["code"], "<draw_sandbox>", "exec"), ns, ns)
print(json.dumps({"ok": True, "result": ns.get("result")}, ensure_ascii=False))
'''


def execute_draw_python(
    code: str,
    *,
    width: int,
    height: int,
    bbox_norm: list[float] | None = None,
    timeout_sec: float | None = None,
) -> dict[str, Any]:
    """Execute AST-validated procedural drawing Python in an isolated child process.

    User code assigns `result` to one of:
    - `{"strokes_norm": [[[x, y], ...], ...]}` (0..1000 normalized freehand strokes)
    - `{"svg": "<svg ...>...</svg>"}`
    - `{"layers": [{...}, ...]}` (list of DrawLayer dicts)
    """
    validate_python_ast(code)
    timeout = timeout_sec or float(os.getenv("AUTODRAW_PYTHON_TIMEOUT_SEC", "15"))
    payload = json.dumps({"code": code, "width": width, "height": height, "bbox": bbox_norm}, ensure_ascii=False)
    proc = subprocess.run(
        [sys.executable, "-c", _RUNNER_TEMPLATE],
        input=payload,
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "Sandbox execution failed").strip()
        raise RuntimeError(err[-1200:])
    data = json.loads(proc.stdout.strip() or "{}")
    res = data.get("result")
    if not isinstance(res, dict):
        raise ValueError("Sandbox code must set `result` to a dict containing `strokes_norm`, `svg`, or `layers`.")
    return res
