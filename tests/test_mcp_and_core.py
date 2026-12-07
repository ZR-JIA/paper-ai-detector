"""Portable end-to-end tests for CLI, Web API, homoglyph guard, and stdio MCP server."""

import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import unittest
from http.server import HTTPServer
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from paper_ai_detector import homoglyph_guard
from paper_ai_detector.web_app import Handler

SCRIPT = ROOT / "paper_ai_detector" / "mcp_server.py"
PARITY = ROOT / "examples" / "sample_parity.txt"

SHORT = (
    "The first sensor recorded a brief pulse. Samples contained seven stable isotopes. "
    "The team measured dissolved oxygen at six sites."
)
CADENCE = (
    "The comprehensive analytical framework provides a systematic approach to evaluating the "
    "underlying factors that influence the observed outcomes across multiple operational contexts. "
    "The resulting methodological perspective facilitates a detailed examination of the relevant "
    "considerations that contribute to the development of effective strategies and practical applications. "
) * 15
REVISED = (
    "Six wells recovered. Chloride fell from 18 to 9 milligrams per liter. "
    "Pumping stopped on Tuesday, and the upstream control well held at 7 milligrams per liter through October. "
    "Field crews repeated every gauge reading at dawn. "
) * 8


def _wire(msg):
    return (json.dumps(msg, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


class PortableReleaseTests(unittest.TestCase):
    def test_homoglyph_math_and_attacks(self):
        for clean in (
            "In Equation 4, Xτ denotes the path while Δ¹C and Δ²C measure adjacent-block jumps.",
            "Fluxes span 14.81 million km² at 25 μm resolution with σx = 0.42 and αi = 1.2.",
            "Units such as Mg ha⁻¹ and 10⁻³ m³ s⁻¹ appear alongside β0 and τs.",
        ):
            res = homoglyph_guard.audit(clean)
            self.assertFalse(res["obfuscation_alert"], (clean, res))
            self.assertEqual(res["homoglyph_count"], 0)
        for attack in (
            "Thе mоdel rеsults shоw strоng pеrformance.",
            "This is оf high value in practice.",
            "This methοd improves αnalysis across papers.",
            "We apply this tο evaluate results.",
            "This ｍｏｄｅｌ uses standard data.",
            "This mo\u200bdel hides characters.",
        ):
            res = homoglyph_guard.audit(attack)
            self.assertTrue(res["obfuscation_alert"], (attack, res))

    def test_mcp_stdio_all_four_tools(self):
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
        started = time.perf_counter()
        proc = subprocess.Popen(
            [sys.executable, "-B", "-u", str(SCRIPT)],
            cwd=str(ROOT),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            def send(obj):
                proc.stdin.write(_wire(obj))
                proc.stdin.flush()

            def recv():
                line = proc.stdout.readline()
                if not line:
                    self.fail(proc.stderr.read().decode("utf-8", "replace"))
                return json.loads(line.decode("utf-8"))

            send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}})
            init = recv()
            self.assertEqual(init["result"]["serverInfo"]["name"], "paper_ai_detector")
            send({"jsonrpc": "2.0", "method": "notifications/initialized"})
            send({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
            listing = recv()
            self.assertLess(time.perf_counter() - started, 3.0)
            names = {t["name"] for t in listing["result"]["tools"]}
            self.assertEqual(names, {
                "scan_paper_ai_risk", "localize_high_ai_segments",
                "compare_revision_ai_risk", "batch_scan_papers",
            })

            send({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
                "name": "scan_paper_ai_risk",
                "arguments": {"file_path": str(PARITY), "discipline": "CompAI", "window_mode": "min_reliable"},
            }})
            scan_res = json.loads(recv()["result"]["content"][0]["text"])
            self.assertEqual(scan_res["document_level"]["routed_ai_prob"], 0.7989975984226928)

            send({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
                "name": "localize_high_ai_segments",
                "arguments": {"text": CADENCE, "window_mode": "fine"},
            }})
            loc_res = json.loads(recv()["result"]["content"][0]["text"])
            self.assertEqual(loc_res["window_config"]["window_sents"], 10)

            send({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
                "name": "compare_revision_ai_risk",
                "arguments": {"before_text": CADENCE, "after_text": REVISED, "window_mode": "fine"},
            }})
            cmp_res = json.loads(recv()["result"]["content"][0]["text"])
            self.assertIn(cmp_res["verdict"], {"IMPROVED", "MIXED", "UNCHANGED", "REGRESSED"})

            send({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {
                "name": "batch_scan_papers",
                "arguments": {"input_dir": str(ROOT / "examples")},
            }})
            batch_res = json.loads(recv()["result"]["content"][0]["text"])
            self.assertGreaterEqual(batch_res["n_files_scanned"], 1)
            self.assertEqual(batch_res["n_errors"], 0)

            send({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {
                "name": "scan_paper_ai_risk",
                "arguments": {"text": SHORT},
            }})
            short_res = json.loads(recv()["result"]["content"][0]["text"])
            self.assertEqual(short_res["document_level"]["status"], "INSUFFICIENT_LENGTH")

            proc.stdin.close()
            self.assertEqual(proc.wait(timeout=5), 0)
        finally:
            if proc.poll() is None:
                proc.kill()

    def test_web_api_loopback(self):
        server = HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_port
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(json.loads(resp.read().decode("utf-8"))["status"], "ok")
            body = json.dumps({"text": REVISED, "filename": "unused.txt", "file_base64": ""}).encode("utf-8")
            req = Request(f"http://127.0.0.1:{port}/api/scan", data=body, headers={"Content-Type": "application/json"})
            with urlopen(req, timeout=15) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["result"]["document_level"]["status"], "OK")
                self.assertIn("<svg", data["html"])
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    unittest.main(verbosity=2)
