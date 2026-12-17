#!/usr/bin/env python3
"""Unit tests for 04-ring1-kernel-surgeon/dashboard/server.py security & hygiene."""

import ast
import gc
from html.parser import HTMLParser
import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
import warnings

SERVER_PATH = pathlib.Path(__file__).resolve().parent.parent / "dashboard" / "server.py"


def load_server_module():
    """Import dashboard/server.py without requiring fastapi/uvicorn to be installed."""
    fake_fastapi = types.ModuleType("fastapi")
    fake_responses = types.ModuleType("fastapi.responses")
    fake_uvicorn = types.ModuleType("uvicorn")

    class _FakeApp:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def get(self, *args, **kwargs):
            def _dec(fn):
                return fn
            return _dec

    class _FakeResp:
        def __init__(self, content):
            self.content = content

    fake_fastapi.FastAPI = _FakeApp
    fake_responses.HTMLResponse = _FakeResp
    fake_responses.JSONResponse = _FakeResp
    fake_uvicorn.run = lambda *a, **kw: None

    saved = {k: sys.modules.get(k) for k in ("fastapi", "fastapi.responses", "uvicorn")}
    sys.modules["fastapi"] = fake_fastapi
    sys.modules["fastapi.responses"] = fake_responses
    sys.modules["uvicorn"] = fake_uvicorn
    try:
        spec = importlib.util.spec_from_file_location("ring1_dashboard_server", SERVER_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


class _ScriptExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self._in_script = False
        self.scripts: list[str] = []
        self._buf: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() == "script":
            self._in_script = True
            self._buf = []

    def handle_endtag(self, tag):
        if tag.lower() == "script" and self._in_script:
            self.scripts.append("".join(self._buf))
            self._in_script = False

    def handle_data(self, data):
        if self._in_script:
            self._buf.append(data)


class TestDashboardServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_server_module()
        cls.source = SERVER_PATH.read_text(encoding="utf-8")

    def test_default_bind_host_is_loopback(self):
        tree = ast.parse(self.source)
        found = []
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
                and len(node.args) >= 2
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "DASH_HOST"
                and isinstance(node.args[1], ast.Constant)
            ):
                found.append(node.args[1].value)
        self.assertEqual(found, ["127.0.0.1"], f"DASH_HOST default must be 127.0.0.1, got {found}")

    def test_api_state_closes_summary_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary_path = pathlib.Path(tmp) / "pilot_summary.json"
            summary_path.write_text(json.dumps({"model": "test-model"}), encoding="utf-8")
            old_pilot = os.environ.get("SURGEON_PILOT_DIR")
            os.environ["SURGEON_PILOT_DIR"] = tmp
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ResourceWarning)
                    resp = self.mod.api_state()
                    gc.collect()
                self.assertEqual(resp.content["summary"], {"model": "test-model"})
                res_warns = [w for w in caught if issubclass(w.category, ResourceWarning)]
                self.assertEqual(
                    res_warns, [],
                    f"api_state leaked open file handle: {[str(w.message) for w in res_warns]}",
                )
            finally:
                if old_pilot is None:
                    os.environ.pop("SURGEON_PILOT_DIR", None)
                else:
                    os.environ["SURGEON_PILOT_DIR"] = old_pilot

    def test_render_examples_escapes_html(self):
        html = self.mod.HTML_PAGE
        parser = _ScriptExtractor()
        parser.feed(html)
        self.assertTrue(parser.scripts, "missing <script> block in HTML_PAGE")
        script = "\n".join(parser.scripts)

        # Static check: no raw unescaped ${e.<field>} interpolation in renderExamples
        fn_m = re.search(r"function renderExamples\(\)\s*\{(.*?)\n\}", script, re.S)
        self.assertIsNotNone(fn_m, "missing renderExamples()")
        fn_body = fn_m.group(1)
        self.assertIn("escapeHtml", fn_body, "renderExamples must escape untrusted fields with escapeHtml")

        # Dynamic JS check when node is available
        node = shutil.which("node")
        if node:
            # Strip trailing auto-refresh calls so we can drive renderExamples() directly
            trimmed = re.sub(r"refresh\(\);\s*setInterval\(refresh,\s*5000\);\s*$", "", script)
            xss_tag = '<img src=x onerror="alert(1)">'
            xss_script = "</pre><script>alert(2)</script>"
            harness = f"""
const elems = {{
  exCount: {{ textContent: "" }},
  exGrid: {{ innerHTML: "" }},
}};
const document = {{
  getElementById: (id) => elems[id] || {{ textContent: "", innerHTML: "", href: "" }},
  querySelectorAll: () => [],
}};
{trimmed}
STATE = {{
  examples: [{{
    scenario_id: {json.dumps(xss_tag)},
    split: {json.dumps(xss_tag)},
    category: "pf_patchable",
    passed: true,
    vm_verified: true,
    latency_ms: {json.dumps(xss_tag)},
    reward: {json.dumps(xss_tag)},
    expected_action: {json.dumps(xss_tag)},
    pred_action: {json.dumps(xss_tag)},
    disasm_patch: {json.dumps(xss_tag)},
    student_target: {json.dumps(xss_script)},
    tier: {json.dumps(xss_tag)},
    detail: {json.dumps(xss_tag)},
    boot_id: "<script>alert(3)</script>",
    uptime: {json.dumps(xss_tag)},
    prompt: {json.dumps(xss_script)},
    teacher_reasoning: {json.dumps(xss_script)},
  }}],
}};
ACTIVE_CAT = "ALL";
renderExamples();
process.stdout.write(elems.exGrid.innerHTML);
"""
            out = subprocess.check_output([node, "-e", harness], text=True)
            self.assertNotIn("<img ", out, "unescaped <img> tag injected into exGrid.innerHTML")
            self.assertNotIn("<script>", out, "unescaped <script> tag injected into exGrid.innerHTML")
            self.assertIn("&lt;img ", out, "expected HTML-escaped <img> payload in output")
            self.assertIn("&lt;script&gt;", out, "expected HTML-escaped <script> payload in output")


if __name__ == "__main__":
    unittest.main()
