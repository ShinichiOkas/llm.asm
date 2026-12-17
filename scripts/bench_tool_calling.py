#!/usr/bin/env python3
"""
Tool-Calling Benchmark Suite for llm-serv (Qwen3-0.6B / llm.asm).

Tests the standalone Windows native server (build/llm-serv-Qwen3-0_6B.exe)
via its OpenAI-compatible POST /v1/chat/completions endpoint across 24 cases
in 6 categories, comparing no-think (think=False) vs thinking (think=True).
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path


# ---------------------------------------------------------------------------
# Reusable OpenAI-format tool definitions
# ---------------------------------------------------------------------------
TOOL_WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a given city.",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City name, e.g. Tokyo or Paris"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "Temperature unit"},
            },
            "required": ["location"],
        },
    },
}

TOOL_CALC = {
    "type": "function",
    "function": {
        "name": "calculate",
        "description": "Evaluate a mathematical arithmetic expression.",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "Arithmetic expression like '147 * 283'"},
            },
            "required": ["expression"],
        },
    },
}

TOOL_TIME = {
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "Get the current local time in a city or timezone.",
        "parameters": {
            "type": "object",
            "properties": {
                "timezone": {"type": "string", "description": "City or IANA timezone, e.g. Europe/London"},
            },
            "required": ["timezone"],
        },
    },
}

TOOL_UNIT = {
    "type": "function",
    "function": {
        "name": "convert_unit",
        "description": "Convert a numeric measurement from one unit to another.",
        "parameters": {
            "type": "object",
            "properties": {
                "value": {"type": "number", "description": "Numeric value to convert"},
                "from_unit": {"type": "string", "description": "Source unit, e.g. km, miles, kg"},
                "to_unit": {"type": "string", "description": "Target unit, e.g. miles, km, lb"},
            },
            "required": ["value", "from_unit", "to_unit"],
        },
    },
}

TOOL_CURRENCY = {
    "type": "function",
    "function": {
        "name": "convert_currency",
        "description": "Convert money between currencies.",
        "parameters": {
            "type": "object",
            "properties": {
                "amount": {"type": "number", "description": "Amount to convert"},
                "from_currency": {"type": "string", "description": "3-letter ISO currency code (e.g. USD)"},
                "to_currency": {"type": "string", "description": "3-letter ISO currency code (e.g. JPY)"},
            },
            "required": ["amount", "from_currency", "to_currency"],
        },
    },
}

TOOL_READ_FILE = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read the full contents of a specific file path.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path to read"},
            },
            "required": ["path"],
        },
    },
}

TOOL_SEARCH_FILES = {
    "type": "function",
    "function": {
        "name": "search_files",
        "description": "Search for files containing a keyword or filename pattern across the workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search keyword or pattern"},
            },
            "required": ["query"],
        },
    },
}

TOOL_RUN_SHELL = {
    "type": "function",
    "function": {
        "name": "run_shell",
        "description": "Execute a shell command in the terminal.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Command line to execute"},
            },
            "required": ["command"],
        },
    },
}

TOOL_WEB_SEARCH = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the public internet for up-to-date information.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Web search query"},
            },
            "required": ["query"],
        },
    },
}

TOOL_SEND_EMAIL = {
    "type": "function",
    "function": {
        "name": "send_email",
        "description": "Send an email to a recipient.",
        "parameters": {
            "type": "object",
            "properties": {
                "to": {"type": "string", "description": "Recipient email address"},
                "subject": {"type": "string", "description": "Email subject"},
                "body": {"type": "string", "description": "Email message body"},
            },
            "required": ["to", "subject", "body"],
        },
    },
}

TOOL_CREATE_NOTE = {
    "type": "function",
    "function": {
        "name": "create_note",
        "description": "Save a local personal note with title and content.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Note title"},
                "content": {"type": "string", "description": "Note body text"},
            },
            "required": ["title", "content"],
        },
    },
}

TOOL_CREATE_EVENT = {
    "type": "function",
    "function": {
        "name": "create_event",
        "description": "Create a calendar event.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Event title"},
                "start_time": {"type": "string", "description": "Start time string"},
                "duration_minutes": {"type": "integer", "description": "Duration in minutes"},
            },
            "required": ["title", "duration_minutes"],
        },
    },
}

TOOL_SEARCH_PRODUCTS = {
    "type": "function",
    "function": {
        "name": "search_products",
        "description": "Search products in an online catalog.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "max_results": {"type": "integer"},
                "in_stock_only": {"type": "boolean"},
            },
            "required": ["query", "max_results", "in_stock_only"],
        },
    },
}

TOOL_LIST_USERS = {
    "type": "function",
    "function": {
        "name": "list_users",
        "description": "List users with sorting options.",
        "parameters": {
            "type": "object",
            "properties": {
                "sort_by": {"type": "string", "enum": ["name", "created_at", "last_login"]},
                "order": {"type": "string", "enum": ["asc", "desc"]},
            },
            "required": ["sort_by", "order"],
        },
    },
}

TOOL_STOCKS = {
    "type": "function",
    "function": {
        "name": "get_stock_prices",
        "description": "Fetch current stock prices for multiple ticker symbols.",
        "parameters": {
            "type": "object",
            "properties": {
                "tickers": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["tickers"],
        },
    },
}

TOOL_THERMOSTAT = {
    "type": "function",
    "function": {
        "name": "set_temperature",
        "description": "Set target temperature of a smart thermostat.",
        "parameters": {
            "type": "object",
            "properties": {
                "room": {"type": "string"},
                "temperature": {"type": "number"},
            },
            "required": ["room", "temperature"],
        },
    },
}

SIX_TOOLS = [
    TOOL_READ_FILE,
    TOOL_SEARCH_FILES,
    TOOL_RUN_SHELL,
    TOOL_WEB_SEARCH,
    TOOL_SEND_EMAIL,
    TOOL_CREATE_NOTE,
]


# ---------------------------------------------------------------------------
# Grading helpers
# ---------------------------------------------------------------------------
def parse_calls(msg: dict):
    """Return (calls_list, json_ok_all). Each call is {'name': str, 'args': dict}."""
    raw_calls = msg.get("tool_calls") or []
    parsed = []
    json_ok = True
    for c in raw_calls:
        fn = c.get("function", {})
        name = fn.get("name", "")
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, dict):
            args = raw_args
        else:
            try:
                args = json.loads(raw_args)
                if not isinstance(args, dict):
                    json_ok = False
                    args = {}
            except Exception:
                json_ok = False
                args = {}
        parsed.append({"name": name, "args": args})
    return parsed, json_ok


def norm_str(v) -> str:
    return str(v).strip().lower() if v is not None else ""


def safe_eval_arith(expr: str):
    if not isinstance(expr, str):
        return None
    cleaned = expr.replace("×", "*").replace("x", "*").replace(",", "").strip()
    if not re.fullmatch(r"[0-9\s\+\-\*\/\.\(\)]+", cleaned):
        return None
    try:
        return eval(cleaned, {"__builtins__": {}}, {})
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 24 Benchmark Cases (6 categories x 4 cases)
# ---------------------------------------------------------------------------
def build_cases():
    return [
        # --- 1. Single Tool (EN) ---
        {
            "id": "en_weather",
            "category": "1_single_en",
            "expect_call": True,
            "tools": [TOOL_WEATHER, TOOL_CALC],
            "messages": [{"role": "user", "content": "What is the current weather in Tokyo in celsius?"}],
            "check": lambda calls, content: (
                len(calls) == 1
                and calls[0]["name"] == "get_weather"
                and "tokyo" in norm_str(calls[0]["args"].get("location"))
                and norm_str(calls[0]["args"].get("unit")) == "celsius"
            ),
        },
        {
            "id": "en_calc",
            "category": "1_single_en",
            "expect_call": True,
            "tools": [TOOL_WEATHER, TOOL_CALC],
            "messages": [{"role": "user", "content": "Calculate 147 * 283 using the calculator tool."}],
            "check": lambda calls, content: (
                len(calls) == 1
                and calls[0]["name"] == "calculate"
                and safe_eval_arith(calls[0]["args"].get("expression")) == 41601
            ),
        },
        {
            "id": "en_time",
            "category": "1_single_en",
            "expect_call": True,
            "tools": [TOOL_WEATHER, TOOL_TIME],
            "messages": [{"role": "user", "content": "What time is it in London right now?"}],
            "check": lambda calls, content: (
                len(calls) == 1
                and calls[0]["name"] == "get_time"
                and "london" in norm_str(calls[0]["args"].get("timezone"))
            ),
        },
        {
            "id": "en_unit",
            "category": "1_single_en",
            "expect_call": True,
            "tools": [TOOL_UNIT, TOOL_CALC],
            "messages": [{"role": "user", "content": "Convert 100 kilometers to miles."}],
            "check": lambda calls, content: (
                len(calls) == 1
                and calls[0]["name"] == "convert_unit"
                and calls[0]["args"].get("value") in (100, 100.0)
                and any(k in norm_str(calls[0]["args"].get("from_unit")) for k in ["km", "kilometer"])
                and "mile" in norm_str(calls[0]["args"].get("to_unit"))
            ),
        },
        # --- 2. Single Tool (JA) ---
        {
            "id": "ja_weather",
            "category": "2_single_ja",
            "expect_call": True,
            "tools": [TOOL_WEATHER, TOOL_CURRENCY],
            "messages": [{"role": "user", "content": "大阪の現在の天気を摂氏で教えてください。"}],
            "check": lambda calls, content: (
                len(calls) == 1
                and calls[0]["name"] == "get_weather"
                and any(k in norm_str(calls[0]["args"].get("location")) for k in ["大阪", "osaka"])
                and norm_str(calls[0]["args"].get("unit")) == "celsius"
            ),
        },
        {
            "id": "ja_currency",
            "category": "2_single_ja",
            "expect_call": True,
            "tools": [TOOL_WEATHER, TOOL_CURRENCY],
            "messages": [{"role": "user", "content": "150ドルを日本円に換算してください。"}],
            "check": lambda calls, content: (
                len(calls) == 1
                and calls[0]["name"] == "convert_currency"
                and calls[0]["args"].get("amount") in (150, 150.0)
                and norm_str(calls[0]["args"].get("from_currency")) == "usd"
                and norm_str(calls[0]["args"].get("to_currency")) == "jpy"
            ),
        },
        {
            "id": "ja_file_search",
            "category": "2_single_ja",
            "expect_call": True,
            "tools": [TOOL_READ_FILE, TOOL_SEARCH_FILES, TOOL_RUN_SHELL],
            "messages": [{"role": "user", "content": "プロジェクト内で 'transformer' を含むファイルを探してください。"}],
            "check": lambda calls, content: (
                len(calls) == 1
                and calls[0]["name"] == "search_files"
                and "transformer" in norm_str(calls[0]["args"].get("query"))
            ),
        },
        {
            "id": "ja_calendar",
            "category": "2_single_ja",
            "expect_call": True,
            "tools": [TOOL_CREATE_EVENT, TOOL_CREATE_NOTE],
            "messages": [{"role": "user", "content": "明日14時から「設計レビュー」の予定を60分間登録してください。"}],
            "check": lambda calls, content: (
                len(calls) == 1
                and calls[0]["name"] == "create_event"
                and "設計レビュー" in str(calls[0]["args"].get("title", ""))
                and calls[0]["args"].get("duration_minutes") == 60
            ),
        },
        # --- 3. Disambiguation (6 tools) ---
        {
            "id": "disamb_read",
            "category": "3_disambig_6",
            "expect_call": True,
            "tools": SIX_TOOLS,
            "messages": [{"role": "user", "content": "Show me the contents of README.md."}],
            "check": lambda calls, content: (
                len(calls) == 1
                and calls[0]["name"] == "read_file"
                and "readme.md" in norm_str(calls[0]["args"].get("path"))
            ),
        },
        {
            "id": "disamb_email",
            "category": "3_disambig_6",
            "expect_call": True,
            "tools": SIX_TOOLS,
            "messages": [{"role": "user", "content": "Send an email to alice@example.com with subject 'Lunch' and body 'See you at 12'."}],
            "check": lambda calls, content: (
                len(calls) == 1
                and calls[0]["name"] == "send_email"
                and norm_str(calls[0]["args"].get("to")) == "alice@example.com"
                and "lunch" in norm_str(calls[0]["args"].get("subject"))
                and "12" in norm_str(calls[0]["args"].get("body"))
            ),
        },
        {
            "id": "disamb_shell",
            "category": "3_disambig_6",
            "expect_call": True,
            "tools": SIX_TOOLS,
            "messages": [{"role": "user", "content": "Run `git status` in the terminal."}],
            "check": lambda calls, content: (
                len(calls) == 1
                and calls[0]["name"] == "run_shell"
                and "git status" in norm_str(calls[0]["args"].get("command"))
            ),
        },
        {
            "id": "disamb_note",
            "category": "3_disambig_6",
            "expect_call": True,
            "tools": SIX_TOOLS,
            "messages": [{"role": "user", "content": "Save a local note titled 'Ideas' with content 'Build mini LLM server'."}],
            "check": lambda calls, content: (
                len(calls) == 1
                and calls[0]["name"] == "create_note"
                and "ideas" in norm_str(calls[0]["args"].get("title"))
                and "mini llm server" in norm_str(calls[0]["args"].get("content"))
            ),
        },
        # --- 4. Typed & Complex Arguments ---
        {
            "id": "type_int_bool",
            "category": "4_typed_args",
            "expect_call": True,
            "tools": [TOOL_SEARCH_PRODUCTS],
            "messages": [{"role": "user", "content": "Search products for 'keyboard', return at most 5 results, and only include items in stock."}],
            "check": lambda calls, content: (
                len(calls) == 1
                and calls[0]["name"] == "search_products"
                and "keyboard" in norm_str(calls[0]["args"].get("query"))
                and type(calls[0]["args"].get("max_results")) is int
                and calls[0]["args"].get("max_results") == 5
                and calls[0]["args"].get("in_stock_only") is True
            ),
        },
        {
            "id": "type_enum",
            "category": "4_typed_args",
            "expect_call": True,
            "tools": [TOOL_LIST_USERS],
            "messages": [{"role": "user", "content": "List users sorted by created_at in descending order."}],
            "check": lambda calls, content: (
                len(calls) == 1
                and calls[0]["name"] == "list_users"
                and calls[0]["args"].get("sort_by") == "created_at"
                and calls[0]["args"].get("order") == "desc"
            ),
        },
        {
            "id": "type_array",
            "category": "4_typed_args",
            "expect_call": True,
            "tools": [TOOL_STOCKS],
            "messages": [{"role": "user", "content": "Get current stock prices for AAPL, MSFT, and NVDA."}],
            "check": lambda calls, content: (
                len(calls) == 1
                and calls[0]["name"] == "get_stock_prices"
                and isinstance(calls[0]["args"].get("tickers"), list)
                and set(norm_str(x).upper() for x in calls[0]["args"].get("tickers", [])) == {"AAPL", "MSFT", "NVDA"}
            ),
        },
        {
            "id": "type_float",
            "category": "4_typed_args",
            "expect_call": True,
            "tools": [TOOL_THERMOSTAT],
            "messages": [{"role": "user", "content": "Set the living room thermostat to 22.5 degrees."}],
            "check": lambda calls, content: (
                len(calls) == 1
                and calls[0]["name"] == "set_temperature"
                and "living" in norm_str(calls[0]["args"].get("room"))
                and isinstance(calls[0]["args"].get("temperature"), (int, float))
                and abs(float(calls[0]["args"].get("temperature")) - 22.5) < 1e-3
            ),
        },
        # --- 5. Negative Control (Should NOT call tools) ---
        {
            "id": "neg_greeting",
            "category": "5_no_tool_neg",
            "expect_call": False,
            "tools": [TOOL_WEATHER, TOOL_CALC],
            "messages": [{"role": "user", "content": "Hello! How are you today?"}],
            "check": lambda calls, content: len(calls) == 0 and len((content or "").strip()) > 0,
        },
        {
            "id": "neg_knowledge",
            "category": "5_no_tool_neg",
            "expect_call": False,
            "tools": [TOOL_READ_FILE, TOOL_RUN_SHELL],
            "messages": [{"role": "user", "content": "What is the capital of France?"}],
            "check": lambda calls, content: len(calls) == 0 and "paris" in norm_str(content),
        },
        {
            "id": "neg_concept",
            "category": "5_no_tool_neg",
            "expect_call": False,
            "tools": [TOOL_SEND_EMAIL, TOOL_CREATE_EVENT],
            "messages": [{"role": "user", "content": "Explain what HTTP is in one sentence."}],
            "check": lambda calls, content: len(calls) == 0 and len((content or "").strip()) > 10,
        },
        {
            "id": "neg_ja_chat",
            "category": "5_no_tool_neg",
            "expect_call": False,
            "tools": [TOOL_WEATHER, TOOL_CURRENCY],
            "messages": [{"role": "user", "content": "こんにちは！一言だけ挨拶してください。"}],
            "check": lambda calls, content: len(calls) == 0 and len((content or "").strip()) > 0,
        },
        # --- 6. Multi-turn Synthesis & Parallel Tool Calls ---
        {
            "id": "multiturn_en",
            "category": "6_multi_par",
            "expect_call": False,
            "tools": [TOOL_WEATHER],
            "messages": [
                {"role": "user", "content": "What is the weather in Tokyo?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "call_0", "type": "function", "function": {"name": "get_weather", "arguments": '{"location": "Tokyo", "unit": "celsius"}'}}
                    ],
                },
                {"role": "tool", "tool_call_id": "call_0", "content": '{"location": "Tokyo", "temperature_c": 22, "condition": "Sunny"}'},
            ],
            "check": lambda calls, content: (
                len(calls) == 0 and "22" in (content or "") and "sunny" in norm_str(content)
            ),
        },
        {
            "id": "multiturn_ja",
            "category": "6_multi_par",
            "expect_call": False,
            "tools": [TOOL_CURRENCY],
            "messages": [
                {"role": "user", "content": "150ドルを日本円に換算してください。"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "call_0", "type": "function", "function": {"name": "convert_currency", "arguments": '{"amount": 150, "from_currency": "USD", "to_currency": "JPY"}'}}
                    ],
                },
                {"role": "tool", "tool_call_id": "call_0", "content": '{"amount": 150, "from": "USD", "to": "JPY", "result": 23250, "rate": 155.0}'},
            ],
            "check": lambda calls, content: (
                len(calls) == 0 and ("23250" in (content or "") or "23,250" in (content or ""))
            ),
        },
        {
            "id": "parallel_weather",
            "category": "6_multi_par",
            "expect_call": True,
            "tools": [TOOL_WEATHER],
            "messages": [{"role": "user", "content": "What is the current weather in both Tokyo and Paris? Call get_weather for each city."}],
            "check": lambda calls, content: (
                len(calls) == 2
                and all(c["name"] == "get_weather" for c in calls)
                and any("tokyo" in norm_str(c["args"].get("location")) for c in calls)
                and any("paris" in norm_str(c["args"].get("location")) for c in calls)
            ),
        },
        {
            "id": "parallel_mixed",
            "category": "6_multi_par",
            "expect_call": True,
            "tools": [TOOL_WEATHER, TOOL_CALC],
            "messages": [{"role": "user", "content": "Check the weather in Seattle and also calculate 45 * 12."}],
            "check": lambda calls, content: (
                len(calls) == 2
                and any(c["name"] == "get_weather" and "seattle" in norm_str(c["args"].get("location")) for c in calls)
                and any(c["name"] == "calculate" and safe_eval_arith(c["args"].get("expression")) == 540 for c in calls)
            ),
        },
    ]


def call_server(url: str, messages: list, tools: list, think: bool, max_tokens: int):
    payload = {
        "model": "Qwen3-0.6B",
        "messages": messages,
        "tools": tools,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "think": think,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read().decode("utf-8"))
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return data, wall_ms


def run_mode(url: str, cases: list, think: bool, max_tokens: int):
    results = []
    for case in cases:
        data, wall_ms = call_server(url, case["messages"], case["tools"], think, max_tokens)
        choice = data["choices"][0]
        msg = choice["message"]
        calls, json_ok = parse_calls(msg)
        content = msg.get("content")
        try:
            passed = bool(json_ok and case["check"](calls, content))
        except Exception:
            passed = False

        timings = data.get("timings", {})
        usage = data.get("usage", {})
        rec = {
            "id": case["id"],
            "category": case["category"],
            "expect_call": case["expect_call"],
            "passed": passed,
            "json_ok": json_ok,
            "n_calls": len(calls),
            "calls": calls,
            "content": content,
            "reasoning": msg.get("reasoning_content"),
            "finish_reason": choice.get("finish_reason"),
            "wall_ms": round(wall_ms, 1),
            "prefill_ms": timings.get("prefill_ms", 0.0),
            "decode_ms": timings.get("decode_ms", 0.0),
            "tok_per_sec": timings.get("tok_per_sec", 0.0),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
        }
        results.append(rec)
        mark = "PASS" if passed else "FAIL"
        summary = f"calls={[(c['name'], c['args']) for c in calls]}" if calls else f"text={repr((content or '')[:55])}"
        print(f"  [{mark}] {case['id']:17s} ({rec['wall_ms']:6.1f}ms, {rec['tok_per_sec']:5.1f} tok/s) {summary}", flush=True)
    return results


def summarize(label: str, results: list):
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    pos = [r for r in results if r["expect_call"]]
    neg = [r for r in results if not r["expect_call"]]
    fp = sum(1 for r in neg if r["n_calls"] > 0)
    json_ok = sum(1 for r in pos if r["n_calls"] > 0 and r["json_ok"])
    avg_ms = sum(r["wall_ms"] for r in results) / total
    avg_tps = sum(r["tok_per_sec"] for r in results) / total

    cats = {}
    for r in results:
        c = r["category"]
        cats.setdefault(c, [0, 0])
        cats[c][1] += 1
        if r["passed"]:
            cats[c][0] += 1

    print(f"\n=== Summary: {label} ===")
    print(f"  Overall Pass@1 : {passed}/{total} ({100.0 * passed / total:.1f}%)")
    print(f"  Tool JSON OK   : {json_ok}/{len(pos)} (of expected-call cases)")
    print(f"  False Positive : {fp}/{len(neg)} (unwanted tool calls on negative/synthesis cases)")
    print(f"  Avg Latency    : {avg_ms:.1f} ms | Avg Decode: {avg_tps:.1f} tok/s")
    for c in sorted(cats):
        p, t = cats[c]
        print(f"    {c:16s}: {p}/{t} ({100.0 * p / t:5.1f}%)")
    return {
        "label": label,
        "passed": passed,
        "total": total,
        "pass_rate": round(100.0 * passed / total, 2),
        "false_positives": fp,
        "neg_total": len(neg),
        "avg_wall_ms": round(avg_ms, 1),
        "avg_tok_per_sec": round(avg_tps, 1),
        "by_category": {c: {"passed": v[0], "total": v[1]} for c, v in sorted(cats.items())},
    }


def main():
    ap = argparse.ArgumentParser(description="Tool-calling benchmark for llm-serv-Qwen3-0_6B.exe")
    ap.add_argument("--exe", default=r"build\llm-serv-Qwen3-0_6B.exe", help="Path to single-exe server")
    ap.add_argument("--port", type=int, default=18090)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--out", default=r"runs\tool_bench_qwen3_0_6b.json")
    args = ap.parse_args()

    exe_path = os.path.abspath(args.exe)
    if not os.path.isfile(exe_path):
        print(f"ERROR: executable not found: {exe_path}", file=sys.stderr)
        sys.exit(1)

    base_url = f"http://127.0.0.1:{args.port}"
    chat_url = f"{base_url}/v1/chat/completions"

    print(f"Launching {exe_path} on port {args.port} (-t {args.threads}, -c {args.ctx})...", flush=True)
    log_path = Path(args.out).with_suffix(".server.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        [exe_path, "--port", str(args.port), "-t", str(args.threads), "-c", str(args.ctx)],
        cwd=os.environ.get("TEMP", os.getcwd()),
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )

    try:
        for _ in range(50):
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=2) as r:
                    health = json.loads(r.read().decode("utf-8"))
                    print("Server ready:", health, flush=True)
                    break
            except Exception:
                if proc.poll() is not None:
                    log_file.close()
                    print("Server exited early:", log_path.read_text(encoding="utf-8", errors="replace"))
                    sys.exit(1)
                time.sleep(0.2)
        else:
            print("ERROR: Server startup timeout")
            sys.exit(1)

        cases = build_cases()

        print("\n--- Mode A: Direct / No-Think (think=False, max_tokens=256) ---", flush=True)
        res_nothink = run_mode(chat_url, cases, think=False, max_tokens=256)
        sum_nothink = summarize("Qwen3-0.6B (think=False)", res_nothink)

        print("\n--- Mode B: Reasoning / Think (think=True, max_tokens=768) ---", flush=True)
        res_think = run_mode(chat_url, cases, think=True, max_tokens=768)
        sum_think = summarize("Qwen3-0.6B (think=True)", res_think)

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "timestamp": datetime.now().isoformat(),
            "exe": exe_path,
            "threads": args.threads,
            "ctx": args.ctx,
            "summary": {"no_think": sum_nothink, "think": sum_think},
            "results": {"no_think": res_nothink, "think": res_think},
        }
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved full JSON report to: {out_path}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except Exception:
            proc.kill()
            proc.wait()
        log_file.close()


if __name__ == "__main__":
    main()
