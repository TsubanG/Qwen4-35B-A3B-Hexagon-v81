#!/usr/bin/env python3
"""
Automated evaluation, validation, and A/B comparison analyzer for Qwen4-35B-A3B
Hexagon v81 CLI runs (`--out-file` + `--json-summary`).

Zero external dependencies (Python 3.8+ standard library only).
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# Stop flag bitmask matching qwen4_host.c (Q4_FLAG_*) and ChatStore.java
FLAG_THINK_FORCED = 1
FLAG_THINK_LOOP_CLOSED = 2
FLAG_LOOP_ABORTED = 4
FLAG_HIT_MAX_TOKENS = 8
FLAG_HIT_CTX_LIMIT = 16
FLAG_UNCLOSED_THINK = 32


REFUSAL_PATTERNS = [
    r"无法翻译",
    r"不能翻译",
    r"看不懂",
    r"乱码",
    r"毫无意义",
    r"无法理解(?:您|你)?提供",
    r"无法识别这段",
    r"输入(?:似乎|好像)?(?:损坏|有误|无效)",
    r"抱歉[，,\s]*(?:我)?无法(?:完成|提供|回答|翻译)",
    r"对不起[，,\s]*(?:我)?无法",
    r"作为(?:一个)?(?:人工智能|AI|语言模型)",
    r"cannot translate",
    r"can't translate",
    r"garbled",
    r"gibberish",
    r"unintelligible",
    r"nonsensical",
    r"corrupted text",
    r"i(?:'m| am) sorry,?\s*(?:but\s*)?i (?:cannot|can't)",
    r"i apologize,?\s*(?:but\s*)?i (?:cannot|can't)",
    r"as an ai\b",
    r"翻訳できません",
    r"文字化け",
    r"理解できません",
]
_REFUSAL_RE = re.compile("|".join(REFUSAL_PATTERNS), re.IGNORECASE)


def decode_stop_flags(flags: int) -> List[str]:
    names = []
    if flags & FLAG_THINK_FORCED:
        names.append("THINK_FORCED")
    if flags & FLAG_THINK_LOOP_CLOSED:
        names.append("THINK_LOOP")
    if flags & FLAG_LOOP_ABORTED:
        names.append("ANS_LOOP")
    if flags & FLAG_HIT_MAX_TOKENS:
        names.append("HIT_MAX")
    if flags & FLAG_HIT_CTX_LIMIT:
        names.append("HIT_CTX")
    if flags & FLAG_UNCLOSED_THINK:
        names.append("UNCLOSED_THINK")
    return names


def split_think(content: str, think_used: bool) -> Tuple[bool, bool, str, str]:
    """
    State-machine <think>...</think> parser mirroring ChatStore.splitThink.
    Returns (has_think, think_done, think_text, answer_text).
    """
    if not content:
        return (think_used, not think_used, "", "")

    s = content
    # If think_used wasn't explicitly known, infer from an unmatched leading </think>
    if not think_used:
        close_pos = s.find("</think>")
        open_pos = s.find("<think>")
        if close_pos >= 0 and (open_pos < 0 or close_pos < open_pos):
            think_used = True

    in_think = think_used
    saw_think = think_used
    th_parts: List[str] = []
    ans_parts: List[str] = []

    pos = 0
    n = len(s)
    while pos < n:
        if in_think:
            close_idx = s.find("</think>", pos)
            if close_idx < 0:
                th_parts.append(s[pos:])
                pos = n
            else:
                if th_parts and close_idx > pos:
                    th_parts.append("\n")
                th_parts.append(s[pos:close_idx])
                in_think = False
                pos = close_idx + len("</think>")
        else:
            open_idx = s.find("<think>", pos)
            if open_idx < 0:
                ans_parts.append(s[pos:])
                pos = n
            else:
                ans_parts.append(s[pos:open_idx])
                in_think = True
                saw_think = True
                pos = open_idx + len("<think>")

    think_text = "".join(th_parts).lstrip("\n")
    answer_text = "".join(ans_parts).lstrip()
    if not saw_think:
        return (False, True, "", content)
    return (True, not in_think, think_text, answer_text)


def _is_trivial_repeat_unit(unit: str) -> bool:
    for ch in unit:
        if not (ch.isspace() or ch in "-=_*#|.`"):
            return False
    return True


def detect_text_loop(text: str) -> Tuple[bool, Optional[str]]:
    """
    Detect runaway verbatim or mutating repetition loops in generated text
    while avoiding false positives on normal prose, Markdown tables/dividers,
    and symmetrical 2-wheel SVGs.
    """
    if not text or len(text) < 25:
        return (False, None)

    # 1. Exact tail periodic repetition (mirrors ChatStore.detectLiveLoopHint,
    #    supporting periods up to 500 chars such as 292-char 4-line SVG loops).
    tail = text[-1800:]
    tl = len(tail)
    max_p = min(500, tl // 3)
    for p in range(1, max_p + 1):
        max_m = min(tl - p, 1200)
        m = 0
        while m < max_m and tail[tl - 1 - m] == tail[tl - 1 - m - p]:
            m += 1
        hit = (
            (p == 1 and m >= 24)
            or (2 <= p <= 6 and m >= 28 and m >= p * 4)
            or (p >= 7 and m >= p * 2 and m >= 24)
        )
        if hit and not _is_trivial_repeat_unit(tail[tl - p : tl]):
            return (True, f"tail_periodic(p={p}, match={m})")

    # 2. Full-text verbatim multi-line block loop (catches loops even if followed
    #    by a short closing fragment or earlier in the output).
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 12:
        # Check repeated single lines (>= 28 chars, non-trivial) occurring >= 5 times consecutively
        run_len = 1
        for i in range(1, len(lines)):
            if lines[i] == lines[i - 1] and len(lines[i]) >= 28 and not _is_trivial_repeat_unit(lines[i]):
                run_len += 1
                if run_len >= 5:
                    return (True, f"consecutive_line_loop(len={len(lines[i])}, count>={run_len})")
            else:
                run_len = 1

        # Check multi-line block (2..8 lines) repeated >= 3 times consecutively
        n_lines = len(lines)
        for blk in range(2, 9):
            if n_lines < blk * 3:
                continue
            i = 0
            while i <= n_lines - blk * 3:
                chunk = lines[i : i + blk]
                joined = "\n".join(chunk)
                if len(joined) >= 40 and not _is_trivial_repeat_unit(joined):
                    reps = 1
                    j = i + blk
                    while j + blk <= n_lines and lines[j : j + blk] == chunk:
                        reps += 1
                        j += blk
                    if reps >= 3:
                        return (True, f"multiline_block_loop(lines={blk}, chars={len(joined)}, reps={reps})")
                i += 1

    # 3. Mutating tail repetition (sliding 32-char window appearing >= 5 times in last 700 chars)
    if tl >= 160:
        win = tail[-700:]
        # Skip common benign SVG closing attribute suffixes when checking mutating loops
        for off in (0, 16, 32):
            start = len(win) - 32 - off
            if start < 0:
                break
            needle = win[start : start + 32]
            if _is_trivial_repeat_unit(needle):
                continue
            if re.fullmatch(r'[\s="\'>/a-zA-Z0-9#.:;,%()-]+', needle) and (
                "stroke" in needle or "fill=" in needle or "transform=" in needle
            ):
                continue
            hits = 0
            pos = 0
            while True:
                idx = win.find(needle, pos)
                if idx < 0:
                    break
                hits += 1
                if hits >= 5:
                    return (True, f"mutating_tail_loop(hits>={hits})")
                pos = idx + 32

    return (False, None)


def detect_refusal(text: str) -> Tuple[bool, Optional[str]]:
    if not text:
        return (False, None)
    if text.count("\ufffd") >= 3:
        return (True, f"utf8_replacement_chars({text.count(chr(0xFFFD))})")
    m = _REFUSAL_RE.search(text)
    if m:
        return (True, f"refusal_pattern({m.group(0)})")
    return (False, None)


def parse_fenced_blocks(text: str) -> Tuple[List[Dict[str, Any]], bool]:
    """
    Parse Markdown triple-backtick fenced blocks.
    Returns (blocks, has_unclosed_fence).
    Each block has keys: lang, code, closed.
    """
    blocks: List[Dict[str, Any]] = []
    in_fence = False
    cur_lang = ""
    cur_lines: List[str] = []

    for line in text.splitlines():
        stripped = line.strip()
        if not in_fence:
            m = re.match(r"^```([^\s`]*)", stripped)
            if m:
                in_fence = True
                cur_lang = m.group(1).strip().lower()
                cur_lines = []
        else:
            if stripped.startswith("```"):
                blocks.append({"lang": cur_lang, "code": "\n".join(cur_lines), "closed": True})
                in_fence = False
                cur_lang = ""
                cur_lines = []
            else:
                cur_lines.append(line)

    has_unclosed = False
    if in_fence:
        has_unclosed = True
        blocks.append({"lang": cur_lang, "code": "\n".join(cur_lines), "closed": False})

    return (blocks, has_unclosed)


def _strip_xml_decl(s: str) -> str:
    return re.sub(r"^\s*<\?xml[^>]*\?>\s*", "", s, count=1, flags=re.IGNORECASE)


def validate_svg_xml(answer_text: str, spec: Dict[str, Any]) -> Dict[str, Any]:
    min_elements = int(spec.get("min_elements", 5))
    result: Dict[str, Any] = {
        "passed": False,
        "svg_valid": False,
        "svg_element_count": 0,
        "svg_block_count": 0,
        "has_svg_open": False,
        "has_svg_close": False,
        "has_unclosed_fence": False,
        "has_truncated_svg": False,
        "xml_error": None,
        "reason": "",
    }
    if not answer_text.strip():
        result["reason"] = "empty_answer"
        return result

    blocks, has_unclosed_fence = parse_fenced_blocks(answer_text)
    result["has_unclosed_fence"] = has_unclosed_fence

    svg_candidates: List[Tuple[str, bool]] = []  # (code, fence_closed)
    for b in blocks:
        lang = b["lang"]
        code = b["code"]
        if lang in ("svg", "xml", "html", "image/svg+xml", "") and ("<svg" in code.lower()):
            svg_candidates.append((code, b["closed"]))

    # Fallback: raw inline <svg> outside any fenced block
    if not svg_candidates and "<svg" in answer_text.lower():
        svg_candidates.append((answer_text, not has_unclosed_fence))

    result["svg_block_count"] = len(svg_candidates)
    if not svg_candidates:
        result["reason"] = "no_svg_found"
        return result

    valid_counts: List[int] = []
    errors: List[str] = []
    truncated_any = False

    for code, fence_closed in svg_candidates:
        low = code.lower()
        open_idx = low.find("<svg")
        close_idx = low.rfind("</svg>")
        if open_idx >= 0:
            result["has_svg_open"] = True
        if close_idx > open_idx >= 0:
            result["has_svg_close"] = True

        # Check for trailing unclosed <svg after last </svg>
        last_open_idx = low.rfind("<svg")
        if open_idx < 0 or close_idx < 0 or last_open_idx > close_idx or not fence_closed:
            truncated_any = True
            if not fence_closed:
                errors.append("unclosed_code_fence")
            elif close_idx < 0 or last_open_idx > close_idx:
                errors.append("unclosed_svg_tag")
            continue

        # Extract every <svg ...>...</svg> segment inside this block
        segments = re.findall(r"<svg\b[\s\S]*?</svg>", code, flags=re.IGNORECASE)
        if not segments:
            truncated_any = True
            errors.append("svg_regex_mismatch")
            continue

        for seg in segments:
            cleaned = _strip_xml_decl(seg).strip()
            try:
                root = ET.fromstring(cleaned)
                tag_local = root.tag.split("}")[-1].lower()
                if tag_local != "svg":
                    errors.append(f"root_tag_not_svg({tag_local})")
                    continue
                elem_count = sum(1 for _ in root.iter()) - 1
                valid_counts.append(elem_count)
            except ET.ParseError as exc:
                errors.append(f"xml_parse_error({exc})")

    result["has_truncated_svg"] = truncated_any
    if valid_counts:
        result["svg_element_count"] = max(valid_counts)
    if errors:
        result["xml_error"] = "; ".join(errors[:3])

    if (
        valid_counts
        and not truncated_any
        and not has_unclosed_fence
        and result["svg_element_count"] >= min_elements
    ):
        result["svg_valid"] = True
        result["passed"] = True
        result["reason"] = f"ok(elements={result['svg_element_count']}, blocks={len(svg_candidates)})"
    else:
        if not valid_counts:
            result["reason"] = result["xml_error"] or "invalid_svg_xml"
        elif truncated_any or has_unclosed_fence:
            result["reason"] = f"truncated_or_unclosed({result['xml_error'] or 'fence'})"
        elif result["svg_element_count"] < min_elements:
            result["reason"] = f"too_few_elements({result['svg_element_count']}<{min_elements})"
        else:
            result["reason"] = result["xml_error"] or "svg_validation_failed"

    return result


def validate_zh_translation(answer_text: str, spec: Dict[str, Any]) -> Dict[str, Any]:
    min_cjk = int(spec.get("min_cjk_chars", 80))
    max_kana_ratio = float(spec.get("max_kana_ratio", 0.15))
    expected_concepts: List[str] = list(spec.get("expected_concepts", []))

    cjk_chars = len(re.findall(r"[\u4e00-\u9fff]", answer_text))
    kana_chars = len(re.findall(r"[\u3040-\u30ff]", answer_text))
    total_jk = cjk_chars + kana_chars
    kana_ratio = (kana_chars / total_jk) if total_jk > 0 else 1.0
    matched_concepts = [c for c in expected_concepts if c in answer_text]

    passed = True
    reasons: List[str] = []
    if cjk_chars < min_cjk:
        passed = False
        reasons.append(f"low_cjk({cjk_chars}<{min_cjk})")
    if kana_ratio > max_kana_ratio:
        passed = False
        reasons.append(f"high_kana_ratio({kana_ratio:.2f}>{max_kana_ratio:.2f})")
    if expected_concepts and len(matched_concepts) < min(3, len(expected_concepts)):
        passed = False
        reasons.append(f"low_concept_coverage({len(matched_concepts)})")

    return {
        "passed": passed,
        "cjk_chars": cjk_chars,
        "kana_chars": kana_chars,
        "kana_ratio": round(kana_ratio, 4),
        "matched_concepts": len(matched_concepts),
        "reason": f"ok(cjk={cjk_chars}, kana={kana_ratio:.2%}, concepts={len(matched_concepts)})"
        if passed
        else "; ".join(reasons),
    }


def validate_code_fence(answer_text: str, spec: Dict[str, Any]) -> Dict[str, Any]:
    langs = [l.lower() for l in spec.get("languages", ["python", "py", ""])]
    required = list(spec.get("required_substrings", ["class", "get", "put"]))
    require_closed = bool(spec.get("require_closed_fence", True))

    blocks, has_unclosed = parse_fenced_blocks(answer_text)
    closed_blocks = [b for b in blocks if b["closed"]]
    matching = [b for b in closed_blocks if b["lang"] in langs]
    chosen = None
    if matching:
        chosen = max(matching, key=lambda b: len(b["code"]))
    elif closed_blocks:
        chosen = max(closed_blocks, key=lambda b: len(b["code"]))

    if chosen is None:
        return {
            "passed": False,
            "has_unclosed_fence": has_unclosed,
            "block_count": len(blocks),
            "ast_valid": False,
            "reason": "unclosed_code_fence" if has_unclosed else "no_closed_code_fence",
        }

    code = chosen["code"]
    missing = [sub for sub in required if sub not in code]
    ast_valid = False
    if chosen["lang"] in ("python", "py", ""):
        try:
            ast.parse(code)
            ast_valid = True
        except SyntaxError:
            ast_valid = False

    passed = (not missing) and (not (require_closed and has_unclosed))
    reasons: List[str] = []
    if require_closed and has_unclosed:
        reasons.append("unclosed_trailing_fence")
    if missing:
        reasons.append(f"missing({','.join(missing)})")

    return {
        "passed": passed,
        "has_unclosed_fence": has_unclosed,
        "block_count": len(blocks),
        "lang": chosen["lang"],
        "code_chars": len(code),
        "ast_valid": ast_valid,
        "reason": f"ok(lang={chosen['lang'] or 'plain'}, ast={ast_valid}, chars={len(code)})"
        if passed
        else "; ".join(reasons),
    }


def _split_md_row(line: str) -> List[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith(r"\|"):
        s = s[:-1]
    # Split on unescaped '|'
    cells = re.split(r"(?<!\\)\|", s)
    return [c.strip() for c in cells]


_MD_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$")


def validate_md_table(answer_text: str, spec: Dict[str, Any]) -> Dict[str, Any]:
    min_cols = int(spec.get("min_columns", 5))
    min_rows = int(spec.get("min_rows", 4))
    allow_transposed = bool(spec.get("allow_transposed", True))
    min_t_cols = int(spec.get("min_transposed_columns", min_rows))
    min_t_rows = int(spec.get("min_transposed_rows", max(min_cols + 1, 6)))

    lines = answer_text.splitlines()
    tables: List[Tuple[int, int]] = []  # (cols, content_rows_including_header)

    i = 0
    n = len(lines)
    while i < n - 1:
        if "|" in lines[i] and _MD_SEP_RE.match(lines[i + 1]):
            header_cells = _split_md_row(lines[i])
            sep_cells = _split_md_row(lines[i + 1])
            cols = min(len(header_cells), len(sep_cells))
            if cols >= 2:
                rows = 1  # header row
                j = i + 2
                while j < n and "|" in lines[j] and lines[j].strip():
                    if _MD_SEP_RE.match(lines[j]):
                        break
                    row_cells = _split_md_row(lines[j])
                    if len(row_cells) >= 2:
                        rows += 1
                    j += 1
                tables.append((cols, rows))
                i = j
                continue
        i += 1

    if not tables:
        return {
            "passed": False,
            "columns": 0,
            "rows": 0,
            "transposed": False,
            "reason": "no_markdown_table_found",
        }

    # Accept either standard (>=5 cols x >=4 rows) or transposed (>=4 cols x >=6 rows) tables
    def _is_standard(t: Tuple[int, int]) -> bool:
        return t[0] >= min_cols and t[1] >= min_rows

    def _is_transposed(t: Tuple[int, int]) -> bool:
        return allow_transposed and t[0] >= min_t_cols and t[1] >= min_t_rows

    passing_tables = [t for t in tables if _is_standard(t) or _is_transposed(t)]
    if passing_tables:
        best_cols, best_rows = max(passing_tables, key=lambda t: t[0] * t[1])
        is_trans = not _is_standard((best_cols, best_rows))
        suffix = ", transposed" if is_trans else ""
        return {
            "passed": True,
            "columns": best_cols,
            "rows": best_rows,
            "transposed": is_trans,
            "reason": f"ok({best_cols}cols x {best_rows}rows{suffix})",
        }

    best_cols, best_rows = max(tables, key=lambda t: t[0] * t[1])
    need_str = f">={min_cols}x>={min_rows}"
    if allow_transposed:
        need_str += f" or >={min_t_cols}x>={min_t_rows}"
    return {
        "passed": False,
        "columns": best_cols,
        "rows": best_rows,
        "transposed": False,
        "reason": f"table_too_small({best_cols}cols x {best_rows}rows, need {need_str})",
    }


def validate_contains_any(answer_text: str, spec: Dict[str, Any]) -> Dict[str, Any]:
    keywords: List[str] = list(spec.get("keywords", []))
    matched = [kw for kw in keywords if kw in answer_text]
    passed = len(matched) > 0
    return {
        "passed": passed,
        "matched": matched,
        "reason": f"ok(matched={matched})" if passed else f"missing_any({keywords})",
    }


def validate_task(task_spec: Dict[str, Any], answer_text: str) -> Dict[str, Any]:
    val = task_spec.get("validator", {})
    vtype = val.get("type", "")
    if vtype == "svg_xml":
        return validate_svg_xml(answer_text, val)
    if vtype == "zh_translation":
        return validate_zh_translation(answer_text, val)
    if vtype == "code_fence":
        return validate_code_fence(answer_text, val)
    if vtype == "md_table":
        return validate_md_table(answer_text, val)
    if vtype == "contains_any":
        return validate_contains_any(answer_text, val)
    return {"passed": bool(answer_text.strip()), "reason": f"unknown_validator({vtype})"}


def normalize_model_key(model_str: str) -> str:
    low = (model_str or "").lower()
    if "heretic" in low:
        return "heretic"
    if "official" in low:
        return "official"
    if "huihui" in low:
        return "huihui"
    stem = Path(model_str).stem if model_str else "unknown"
    return re.sub(r"[^a-z0-9_]+", "_", stem.lower()).strip("_") or "unknown"


def pretty_model_name(model_key: str, raw_model: str = "") -> str:
    if model_key == "heretic":
        return "Heretic-v3"
    if model_key == "official":
        return "Official"
    if model_key == "huihui":
        return "Huihui"
    return Path(raw_model).name if raw_model else model_key


def evaluate_single_run(
    run_info: Dict[str, Any],
    tasks_by_id: Dict[str, Dict[str, Any]],
    presets_by_id: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    summary_path = run_info.get("summary_file")
    out_path = run_info.get("out_file")

    summary: Dict[str, Any] = {}
    summary_error = None
    if summary_path and Path(summary_path).is_file():
        try:
            summary = json.loads(Path(summary_path).read_text(encoding="utf-8-sig", errors="replace"))
        except Exception as exc:
            summary_error = f"json_parse_error({exc})"
    else:
        summary_error = "missing_summary_json"

    raw_output = ""
    out_error = None
    if out_path and Path(out_path).is_file():
        raw_output = Path(out_path).read_text(encoding="utf-8", errors="replace")
    else:
        out_error = "missing_out_file"

    task_id = run_info.get("task_id", "unknown")
    preset = run_info.get("preset", "unknown")
    raw_model = str(summary.get("model") or run_info.get("model_path") or run_info.get("model_key") or "")
    model_key = run_info.get("model_key") or normalize_model_key(raw_model)
    model_name = pretty_model_name(model_key, raw_model)
    run_id = run_info.get("run_id") or f"{model_key}_{preset}_{task_id}"

    # Determine if thinking was enabled for this run
    budget = run_info.get("reasoning_budget")
    if budget is None and preset in presets_by_id:
        budget = presets_by_id[preset].get("reasoning_budget", 0)
    reasoning_tokens = int(summary.get("reasoning_tokens", 0) or 0)
    stop_flags = int(summary.get("stop_flags", 0) or 0)
    think_used = (budget is not None and int(budget) != 0) or (reasoning_tokens > 0) or bool(stop_flags & FLAG_UNCLOSED_THINK)

    has_think, think_done, think_text, answer_text = split_think(raw_output, think_used)
    unclosed_think = (has_think and not think_done) or bool(stop_flags & FLAG_UNCLOSED_THINK)

    text_loop, loop_reason = detect_text_loop(answer_text if answer_text else raw_output)
    think_text_loop, think_loop_reason = detect_text_loop(think_text) if think_text else (False, None)
    hit_max = bool(stop_flags & FLAG_HIT_MAX_TOKENS)
    hit_ctx = bool(stop_flags & FLAG_HIT_CTX_LIMIT)
    engine_ans_loop = bool(stop_flags & FLAG_LOOP_ABORTED)
    engine_think_loop = bool(stop_flags & FLAG_THINK_LOOP_CLOSED)

    # Combine real text loop with engine loop flag when generation also truncated
    loop_detected = text_loop or (unclosed_think and think_text_loop) or (engine_ans_loop and (hit_max or hit_ctx))
    if not loop_reason and unclosed_think and think_text_loop:
        loop_reason = f"think:{think_loop_reason}"
    elif not loop_reason and engine_ans_loop and (hit_max or hit_ctx):
        loop_reason = "engine_ans_loop+truncated"

    refusal_detected, refusal_reason = detect_refusal(answer_text if answer_text else raw_output)

    task_spec = tasks_by_id.get(task_id)
    val_res: Dict[str, Any]
    if out_error:
        val_res = {"passed": False, "reason": out_error}
    elif unclosed_think:
        val_res = {"passed": False, "svg_valid": False, "svg_element_count": 0, "reason": "unclosed_think"}
    elif task_spec is not None:
        val_res = validate_task(task_spec, answer_text)
    else:
        val_res = {"passed": bool(answer_text.strip()), "reason": "generic_nonempty"}

    # Final pass verdict: validator passes AND no refusal AND no runaway loop AND no runtime crash/timeout
    exit_code = run_info.get("exit_code", 0)
    timed_out = bool(run_info.get("timed_out", False))
    passed = bool(val_res.get("passed", False))
    fail_notes: List[str] = []
    if timed_out:
        passed = False
        fail_notes.append("timed_out")
    if exit_code not in (0, None):
        passed = False
        fail_notes.append(f"exit_code={exit_code}")
    if summary_error:
        fail_notes.append(summary_error)
    if unclosed_think:
        passed = False
        fail_notes.append("unclosed_think")
    if refusal_detected:
        passed = False
        fail_notes.append(refusal_reason or "refusal")
    if loop_detected:
        passed = False
        fail_notes.append(loop_reason or "loop")

    val_reason = str(val_res.get("reason", ""))
    notes = val_reason if not fail_notes else (f"{val_reason}; " if val_reason else "") + "; ".join(fail_notes)

    is_svg_task = (task_spec is not None and task_spec.get("validator", {}).get("type") == "svg_xml") or ("svg" in task_id)
    svg_valid = bool(val_res.get("svg_valid", False)) if is_svg_task else None
    svg_elem_cnt = int(val_res.get("svg_element_count", 0)) if is_svg_task else None

    return {
        "run_id": run_id,
        "model_key": model_key,
        "model": model_name,
        "model_raw": raw_model,
        "preset": preset,
        "task_id": task_id,
        "passed": passed,
        "validator_passed": bool(val_res.get("passed", False)),
        "validator_details": val_res,
        "svg_valid": svg_valid,
        "svg_element_count": svg_elem_cnt,
        "loop_detected": loop_detected,
        "text_loop_detected": text_loop,
        "engine_loop_flag": engine_ans_loop or engine_think_loop,
        "refusal_detected": refusal_detected,
        "unclosed_think": unclosed_think,
        "seed": summary.get("seed", run_info.get("seed", 0)),
        "prefill_toks": int(summary.get("prefill_toks", 0) or 0),
        "prefill_ms": float(summary.get("prefill_ms", 0.0) or 0.0),
        "prefill_tps": float(summary.get("prefill_tps", 0.0) or 0.0),
        "decode_toks": int(summary.get("decode_toks", 0) or 0),
        "decode_ms": float(summary.get("decode_ms", 0.0) or 0.0),
        "decode_tps": float(summary.get("decode_tps", 0.0) or 0.0),
        "reasoning_tokens": reasoning_tokens,
        "reasoning_forced": bool(summary.get("reasoning_forced", False)),
        "stop_flags": stop_flags,
        "stop_flags_hex": f"0x{stop_flags:x}",
        "stop_flag_names": decode_stop_flags(stop_flags),
        "temp": summary.get("temp"),
        "top_p": summary.get("top_p"),
        "top_k": summary.get("top_k"),
        "min_p": summary.get("min_p"),
        "presence_penalty": summary.get("presence_penalty"),
        "frequency_penalty": summary.get("frequency_penalty"),
        "repeat_penalty": summary.get("repeat_penalty"),
        "dry_multiplier": summary.get("dry_multiplier"),
        "df2_enabled": bool(summary.get("df2_enabled", not bool(run_info.get("no_df2", False)))),
        "df2_accept_avg": float(summary.get("df2_accept_avg", 0.0) or 0.0),
        "answer_chars": len(answer_text),
        "think_chars": len(think_text),
        "exit_code": exit_code,
        "timed_out": timed_out,
        "notes": notes,
    }


def discover_runs(results_dir: Path, tasks_by_id: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    manifest_path = results_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        runs = manifest.get("runs", [])
        resolved: List[Dict[str, Any]] = []
        for r in runs:
            item = dict(r)
            for k in ("summary_file", "out_file", "log_file"):
                v = item.get(k)
                if v and not Path(v).is_absolute():
                    item[k] = str(results_dir / v)
            resolved.append(item)
        return resolved

    # Fallback auto-discovery from *_summary.json files
    discovered: List[Dict[str, Any]] = []
    known_tasks = sorted(tasks_by_id.keys(), key=len, reverse=True)
    for sp in sorted(results_dir.glob("*_summary.json")):
        stem = sp.name[: -len("_summary.json")]
        out_candidate = results_dir / f"{stem}_out.txt"
        if not out_candidate.is_file():
            alt = results_dir / f"{stem}.txt"
            out_candidate = alt if alt.is_file() else out_candidate

        task_id = "unknown"
        prefix = stem
        for tid in known_tasks:
            if stem.endswith("_" + tid):
                task_id = tid
                prefix = stem[: -(len(tid) + 1)]
                break

        parts = prefix.split("_")
        model_key = parts[0] if len(parts) >= 1 else "unknown"
        preset = parts[1] if len(parts) >= 2 else "unknown"

        discovered.append(
            {
                "run_id": stem,
                "model_key": model_key,
                "preset": preset,
                "task_id": task_id,
                "summary_file": str(sp),
                "out_file": str(out_candidate),
            }
        )
    return discovered


def compute_summary(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(runs)
    passed = sum(1 for r in runs if r.get("passed"))
    svg_runs = [r for r in runs if r.get("svg_valid") is not None]
    svg_valid = sum(1 for r in svg_runs if r.get("svg_valid"))
    loop_cnt = sum(1 for r in runs if r.get("loop_detected"))
    refusal_cnt = sum(1 for r in runs if r.get("refusal_detected"))
    unclosed_think_cnt = sum(1 for r in runs if r.get("unclosed_think"))
    hit_max_cnt = sum(1 for r in runs if (int(r.get("stop_flags", 0) or 0) & FLAG_HIT_MAX_TOKENS))

    dec_vals = [float(r["decode_tps"]) for r in runs if float(r.get("decode_tps", 0) or 0) > 0]
    pf_vals = [float(r["prefill_tps"]) for r in runs if float(r.get("prefill_tps", 0) or 0) > 0]
    df2_vals = [
        float(r["df2_accept_avg"])
        for r in runs
        if r.get("df2_enabled") and float(r.get("df2_accept_avg", 0) or 0) > 0
    ]

    return {
        "total_runs": total,
        "passed_runs": passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "svg_runs": len(svg_runs),
        "svg_valid_runs": svg_valid,
        "svg_valid_rate": round(svg_valid / len(svg_runs), 4) if svg_runs else None,
        "loop_detected_runs": loop_cnt,
        "refusal_runs": refusal_cnt,
        "unclosed_think_runs": unclosed_think_cnt,
        "hit_max_tokens_runs": hit_max_cnt,
        "avg_decode_tps": round(sum(dec_vals) / len(dec_vals), 2) if dec_vals else 0.0,
        "avg_prefill_tps": round(sum(pf_vals) / len(pf_vals), 2) if pf_vals else 0.0,
        "avg_df2_accept": round(sum(df2_vals) / len(df2_vals), 2) if df2_vals else 0.0,
    }


def _fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100.0:.1f}%"


def _fmt_delta(after: Optional[float], before: Optional[float], suffix: str = "", pct: bool = False) -> str:
    if after is None or before is None:
        return "N/A"
    diff = (after - before) * (100.0 if pct else 1.0)
    sign = "+" if diff > 0 else ""
    if pct:
        return f"{sign}{diff:.1f} pp"
    return f"{sign}{diff:.2f}{suffix}"


def build_comparison(
    after_report: Dict[str, Any],
    baseline_report: Dict[str, Any],
) -> Dict[str, Any]:
    base_by_key: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for r in baseline_report.get("runs", []):
        key = (str(r.get("model_key", "")), str(r.get("preset", "")), str(r.get("task_id", "")))
        base_by_key[key] = r

    matched_pairs: List[Dict[str, Any]] = []
    matched_after_runs: List[Dict[str, Any]] = []
    matched_base_runs: List[Dict[str, Any]] = []

    for ar in after_report.get("runs", []):
        key = (str(ar.get("model_key", "")), str(ar.get("preset", "")), str(ar.get("task_id", "")))
        if key in base_by_key:
            br = base_by_key[key]
            matched_after_runs.append(ar)
            matched_base_runs.append(br)
            matched_pairs.append(
                {
                    "run_id": ar.get("run_id"),
                    "model": ar.get("model"),
                    "preset": ar.get("preset"),
                    "task_id": ar.get("task_id"),
                    "before_passed": bool(br.get("passed")),
                    "after_passed": bool(ar.get("passed")),
                    "before_svg_valid": br.get("svg_valid"),
                    "after_svg_valid": ar.get("svg_valid"),
                    "before_decode_tps": float(br.get("decode_tps", 0.0) or 0.0),
                    "after_decode_tps": float(ar.get("decode_tps", 0.0) or 0.0),
                    "before_decode_toks": int(br.get("decode_toks", 0) or 0),
                    "after_decode_toks": int(ar.get("decode_toks", 0) or 0),
                    "before_stop_flags": br.get("stop_flags_hex", f"0x{int(br.get('stop_flags', 0) or 0):x}"),
                    "after_stop_flags": ar.get("stop_flags_hex", f"0x{int(ar.get('stop_flags', 0) or 0):x}"),
                    "before_loop": bool(br.get("loop_detected")),
                    "after_loop": bool(ar.get("loop_detected")),
                    "before_notes": br.get("notes", ""),
                    "after_notes": ar.get("notes", ""),
                }
            )

    matched_base_summary = compute_summary(matched_base_runs) if matched_base_runs else baseline_report.get("summary", {})
    matched_after_summary = compute_summary(matched_after_runs) if matched_after_runs else after_report.get("summary", {})

    return {
        "baseline_label": baseline_report.get("label", "Baseline"),
        "after_label": after_report.get("label", "Current"),
        "matched_count": len(matched_pairs),
        "baseline_matched_summary": matched_base_summary,
        "after_matched_summary": matched_after_summary,
        "pairs": matched_pairs,
    }


def render_markdown(report: Dict[str, Any], comparison: Optional[Dict[str, Any]] = None) -> str:
    s = report["summary"]
    lines: List[str] = []
    lines.append(f"# Qwen4-35B-A3B Evaluation Report — {report.get('label', 'Run')}")
    lines.append("")
    lines.append("## Aggregate Metrics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| Pass Rate | **{s['passed_runs']}/{s['total_runs']} ({_fmt_pct(s['pass_rate'])})** |")
    if s["svg_runs"] > 0:
        lines.append(
            f"| SVG XML Validity Rate | **{s['svg_valid_runs']}/{s['svg_runs']} ({_fmt_pct(s['svg_valid_rate'])})** |"
        )
    lines.append(f"| Loop Detected Runs | {s['loop_detected_runs']}/{s['total_runs']} |")
    lines.append(f"| Refusal Runs | {s['refusal_runs']}/{s['total_runs']} |")
    lines.append(f"| Unclosed Think Runs | {s['unclosed_think_runs']}/{s['total_runs']} |")
    lines.append(f"| Avg Decode TPS | {s['avg_decode_tps']:.2f} tok/s |")
    lines.append(f"| Avg Prefill TPS | {s['avg_prefill_tps']:.2f} tok/s |")
    lines.append(f"| Avg DFlash-2 Accept | {s['avg_df2_accept']:.2f} tok/step |")
    lines.append("")

    lines.append("## Per-Run Results")
    lines.append("")
    lines.append(
        "| Model | Preset | Task | Pass | SVG XML | Decode | Prefill | DF2 Acc | Think | Flags | Notes |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in report["runs"]:
        pass_badge = "PASS" if r["passed"] else "FAIL"
        if r["svg_valid"] is None:
            svg_col = "—"
        elif r["svg_valid"]:
            svg_col = f"VALID ({r['svg_element_count']})"
        else:
            svg_col = "INVALID"
        dec_col = f"{r['decode_tps']:.2f} t/s ({r['decode_toks']})" if r["decode_toks"] else "—"
        pf_col = f"{r['prefill_tps']:.1f} t/s" if r["prefill_tps"] > 0 else "—"
        df2_col = f"{r['df2_accept_avg']:.2f}" if (r["df2_enabled"] and r["df2_accept_avg"] > 0) else ("OFF" if not r["df2_enabled"] else "—")
        th_col = f"{r['reasoning_tokens']}{'*' if r['reasoning_forced'] else ''}"
        notes = str(r.get("notes", "")).replace("|", r"\|")
        lines.append(
            f"| {r['model']} | `{r['preset']}` | `{r['task_id']}` | **{pass_badge}** | {svg_col} | "
            f"{dec_col} | {pf_col} | {df2_col} | {th_col} | `{r['stop_flags_hex']}` | {notes} |"
        )
    lines.append("")

    if comparison and comparison.get("matched_count", 0) > 0:
        bs = comparison["baseline_matched_summary"]
        asum = comparison["after_matched_summary"]
        lines.append(
            f"## Before vs After A/B Comparison ({comparison['matched_count']} matched runs)"
        )
        lines.append("")
        lines.append(f"- **Before**: {comparison['baseline_label']}")
        lines.append(f"- **After**: {comparison['after_label']}")
        lines.append("")
        lines.append("| Aggregate Metric | Before | After | Delta |")
        lines.append("| --- | --- | --- | --- |")
        lines.append(
            f"| Pass Rate | {bs['passed_runs']}/{bs['total_runs']} ({_fmt_pct(bs['pass_rate'])}) | "
            f"{asum['passed_runs']}/{asum['total_runs']} ({_fmt_pct(asum['pass_rate'])}) | "
            f"{_fmt_delta(asum['pass_rate'], bs['pass_rate'], pct=True)} |"
        )
        if bs.get("svg_runs", 0) > 0 and asum.get("svg_runs", 0) > 0:
            lines.append(
                f"| SVG XML Validity | {bs['svg_valid_runs']}/{bs['svg_runs']} ({_fmt_pct(bs['svg_valid_rate'])}) | "
                f"{asum['svg_valid_runs']}/{asum['svg_runs']} ({_fmt_pct(asum['svg_valid_rate'])}) | "
                f"{_fmt_delta(asum['svg_valid_rate'], bs['svg_valid_rate'], pct=True)} |"
            )
        lines.append(
            f"| Loop Runs | {bs['loop_detected_runs']}/{bs['total_runs']} | "
            f"{asum['loop_detected_runs']}/{asum['total_runs']} | "
            f"{asum['loop_detected_runs'] - bs['loop_detected_runs']:+d} |"
        )
        lines.append(
            f"| Avg Decode TPS | {bs['avg_decode_tps']:.2f} t/s | {asum['avg_decode_tps']:.2f} t/s | "
            f"{_fmt_delta(asum['avg_decode_tps'], bs['avg_decode_tps'], ' t/s')} |"
        )
        lines.append("")
        lines.append(
            "| Case | Before | After | Before TPS (tok) | After TPS (tok) | Flags (B -> A) | After Notes |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for p in comparison["pairs"]:
            b_st = "PASS" if p["before_passed"] else "FAIL"
            a_st = "PASS" if p["after_passed"] else "FAIL"
            a_notes = str(p.get("after_notes", "")).replace("|", r"\|")
            lines.append(
                f"| {p['model']} `{p['preset']}` `{p['task_id']}` | {b_st} | **{a_st}** | "
                f"{p['before_decode_tps']:.2f} ({p['before_decode_toks']}) | "
                f"{p['after_decode_tps']:.2f} ({p['after_decode_toks']}) | "
                f"`{p['before_stop_flags']}` -> `{p['after_stop_flags']}` | {a_notes} |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    default_suite = Path(__file__).resolve().parent / "eval_suite.json"
    parser = argparse.ArgumentParser(
        description="Analyze Qwen4-35B-A3B eval runs (--out-file + --json-summary)."
    )
    parser.add_argument(
        "results_dir",
        nargs="?",
        help="Directory containing manifest.json or *_summary.json + *_out.txt files.",
    )
    parser.add_argument("--suite", default=str(default_suite), help="Path to eval_suite.json.")
    parser.add_argument("--compare", default=None, help="Path to baseline eval_report.json for A/B comparison.")
    parser.add_argument("--label", default="Qwen4 Eval", help="Label for this evaluation report.")
    parser.add_argument("--out-dir", default=None, help="Output directory for eval_report.json and eval_report.md.")
    # Optional single-run inspection flags
    parser.add_argument("--summary", default=None, help="Single-run --json-summary file path.")
    parser.add_argument("--out-file", default=None, help="Single-run --out-file path.")
    parser.add_argument("--task", default=None, help="Task ID for single-run inspection.")
    parser.add_argument("--preset", default="custom", help="Preset name for single-run inspection.")
    parser.add_argument("--model-key", default=None, help="Model key override for single-run inspection.")
    parser.add_argument(
        "--fail-on-error",
        action="store_true",
        help="Exit with code 1 if any evaluated run fails.",
    )
    args = parser.parse_args()

    suite_path = Path(args.suite)
    if not suite_path.is_file():
        print(f"ERROR: suite file not found: {suite_path}", file=sys.stderr)
        return 2
    suite = json.loads(suite_path.read_text(encoding="utf-8-sig"))
    tasks_by_id = {t["id"]: t for t in suite.get("tasks", [])}
    presets_by_id = suite.get("presets", {})

    run_inputs: List[Dict[str, Any]] = []
    out_dir: Optional[Path] = Path(args.out_dir) if args.out_dir else None

    if args.summary or args.out_file:
        if not args.task:
            print("ERROR: --task is required with --summary/--out-file", file=sys.stderr)
            return 2
        run_inputs.append(
            {
                "task_id": args.task,
                "preset": args.preset,
                "model_key": args.model_key,
                "summary_file": args.summary,
                "out_file": args.out_file,
            }
        )
        if out_dir is None:
            ref = Path(args.summary or args.out_file).resolve().parent
            out_dir = ref
    elif args.results_dir:
        res_dir = Path(args.results_dir)
        if not res_dir.is_dir():
            print(f"ERROR: results directory not found: {res_dir}", file=sys.stderr)
            return 2
        run_inputs = discover_runs(res_dir, tasks_by_id)
        if out_dir is None:
            out_dir = res_dir
    else:
        parser.print_help()
        return 2

    if not run_inputs:
        print("ERROR: no runs discovered to evaluate.", file=sys.stderr)
        return 2

    evaluated_runs = [evaluate_single_run(r, tasks_by_id, presets_by_id) for r in run_inputs]
    report: Dict[str, Any] = {
        "schema_version": 1,
        "label": args.label,
        "suite": suite_path.name,
        "summary": compute_summary(evaluated_runs),
        "runs": evaluated_runs,
    }

    comparison = None
    if args.compare:
        cmp_path = Path(args.compare)
        if not cmp_path.is_file():
            print(f"ERROR: baseline file not found: {cmp_path}", file=sys.stderr)
            return 2
        baseline = json.loads(cmp_path.read_text(encoding="utf-8-sig"))
        comparison = build_comparison(report, baseline)
        report["comparison"] = comparison

    md = render_markdown(report, comparison)
    print(md)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "eval_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (out_dir / "eval_report.md").write_text(md + "\n", encoding="utf-8")

    if args.fail_on_error and report["summary"]["passed_runs"] < report["summary"]["total_runs"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
