"""Tests for the loopback fixture server (stdlib only; runs under unittest or pytest)."""
from __future__ import annotations

import http.client
import json
import re
import threading
import unittest

from arena_bot import server as lab_server

GOOD = {"variant": "maze", "steps": 5, "score": 1, "alive": True,
        "running": True, "lastKey": "ArrowUp", "keys": 3}


class ServerTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.srv = lab_server.make_server(port=0, quiet=True)
        self.host, self.port = self.srv.server_address[:2]
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self.thread.join(timeout=5)

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=5)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            data = resp.read()
            return resp, data
        finally:
            conn.close()

    def post_json(self, obj, path="/metrics"):
        body = json.dumps(obj).encode()
        return self.request("POST", path, body, {"Content-Type": "application/json"})

    # -- binding ---------------------------------------------------------------
    def test_binds_loopback_only(self):
        self.assertEqual(self.host, "127.0.0.1")
        self.assertEqual(lab_server.DEFAULT_HOST, "127.0.0.1")
        self.assertEqual(lab_server.DEFAULT_PORT, 8765)

    def test_rejects_non_loopback_hosts(self):
        for host in ("0.0.0.0", "192.168.1.10", "example.com", "", "::", "::1"):
            with self.subTest(host=host), self.assertRaises(ValueError):
                lab_server.make_server(host, 0, quiet=True)

    # -- GET / -----------------------------------------------------------------
    def test_index_html(self):
        resp, data = self.request("GET", "/")
        self.assertEqual(resp.status, 200)
        self.assertTrue(resp.getheader("Content-Type").startswith("text/html"))
        self.assertEqual(int(resp.getheader("Content-Length")), len(data))
        self.assertIn("default-src 'none'", resp.getheader("Content-Security-Policy"))
        self.assertEqual(data, lab_server.HTML_PATH.read_bytes())
        html = data.decode("utf-8")
        self.assertIn("Snake Vision Lab — local test fixture", html)
        self.assertRegex(html, r'<canvas id="board" width="480" height="480"')
        self.assertIn("aria-label=", html)
        self.assertIn("width: 480px; height: 480px", html)

    def test_index_query_string_ok(self):
        resp, _ = self.request("GET", "/?mode=flow")
        self.assertEqual(resp.status, 200)

    def test_head_index(self):
        resp, data = self.request("HEAD", "/")
        self.assertEqual(resp.status, 200)
        self.assertEqual(data, b"")
        self.assertEqual(int(resp.getheader("Content-Length")),
                         len(lab_server.HTML_PATH.read_bytes()))

    def test_html_has_no_external_resources(self):
        html = lab_server.HTML_PATH.read_text("utf-8")
        self.assertNotRegex(html, r"(?i)\b(?:https?:|wss?:)?//[a-z0-9]")
        self.assertNotRegex(html, r"(?i)<(?:link|img|iframe|object|embed)\b")
        self.assertNotRegex(html, r"(?i)<script[^>]*\bsrc=")
        self.assertNotRegex(html, r"(?i)iqos")

    def test_html_palette_matches_lab(self):
        html = lab_server.HTML_PATH.read_text("utf-8")
        m = re.search(r"const PALETTE = (\{.*?\});", html)
        self.assertIsNotNone(m)
        try:
            from arena_bot.lab import PALETTE
        except ImportError as exc:  # PIL/numpy not installed
            self.skipTest(f"lab.py deps missing: {exc}")
        self.assertEqual(json.loads(m.group(1)), PALETTE)

    def test_html_magenta_only_on_locator_dots(self):
        html = lab_server.HTML_PATH.read_text("utf-8").lower()
        self.assertEqual(html.count("#ff00ff"), 1)
        self.assertIn(".dot { position: absolute", html)
        for corner in ("tl", "tr", "bl", "br"):
            self.assertIn(f'class="dot {corner}"', html)

    # -- /metrics --------------------------------------------------------------
    def test_metrics_initially_empty(self):
        resp, data = self.request("GET", "/metrics")
        self.assertEqual(resp.status, 200)
        self.assertTrue(resp.getheader("Content-Type").startswith("application/json"))
        self.assertEqual(int(resp.getheader("Content-Length")), len(data))
        self.assertEqual(json.loads(data), {"latest": None, "count": 0})

    def test_metrics_roundtrip(self):
        resp, data = self.post_json(GOOD)
        self.assertEqual(resp.status, 200)
        self.assertEqual(json.loads(data), {"ok": True})
        second = dict(GOOD, steps=10, lastKey=None, variant="flow")
        self.assertEqual(self.post_json(second)[0].status, 200)
        resp, data = self.request("GET", "/metrics")
        self.assertEqual(json.loads(data), {"latest": second, "count": 2})

    def test_metrics_extra_fields_dropped(self):
        self.post_json(dict(GOOD, cmd="steer"))
        _, data = self.request("GET", "/metrics")
        self.assertEqual(json.loads(data)["latest"], GOOD)

    def test_metrics_rejects_bad_payloads(self):
        bad = [
            [1, 2, 3],
            {k: v for k, v in GOOD.items() if k != "keys"},
            dict(GOOD, steps="5"),
            dict(GOOD, steps=True),
            dict(GOOD, alive=1),
            dict(GOOD, keys=-1),
            dict(GOOD, variant="arena"),
            dict(GOOD, lastKey="x" * 100),
        ]
        for obj in bad:
            with self.subTest(obj=obj):
                resp, data = self.post_json(obj)
                self.assertEqual(resp.status, 400)
                self.assertIn("error", json.loads(data))
        resp, _ = self.request("POST", "/metrics", b"{not json",
                               {"Content-Type": "application/json"})
        self.assertEqual(resp.status, 400)
        _, data = self.request("GET", "/metrics")
        self.assertEqual(json.loads(data)["count"], 0)

    def test_metrics_requires_json_content_type(self):
        resp, _ = self.request("POST", "/metrics", json.dumps(GOOD).encode(),
                               {"Content-Type": "text/plain"})
        self.assertEqual(resp.status, 415)

    def test_metrics_body_too_large(self):
        body = b"{" + b" " * (lab_server.MAX_BODY + 10) + b"}"
        resp, _ = self.request("POST", "/metrics", body, {"Content-Type": "application/json"})
        self.assertEqual(resp.status, 413)

    # -- methods / paths -------------------------------------------------------
    def test_unknown_path_404(self):
        for method in ("GET", "POST", "PUT"):
            with self.subTest(method=method):
                resp, data = self.request(method, "/steer", b"{}",
                                          {"Content-Type": "application/json"})
                self.assertEqual(resp.status, 404)
                self.assertEqual(int(resp.getheader("Content-Length")), len(data))

    def test_method_not_allowed(self):
        cases = [("POST", "/", "GET, HEAD"), ("PUT", "/", "GET, HEAD"),
                 ("DELETE", "/metrics", "GET, HEAD, POST"),
                 ("PATCH", "/metrics", "GET, HEAD, POST"),
                 ("OPTIONS", "/", "GET, HEAD")]
        for method, path, allow in cases:
            with self.subTest(method=method, path=path):
                resp, data = self.request(method, path, b"{}",
                                          {"Content-Type": "application/json"})
                self.assertEqual(resp.status, 405)
                self.assertEqual(resp.getheader("Allow"), allow)
                self.assertEqual(json.loads(data), {"error": "method not allowed"})


class ValidateMetricsTest(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(lab_server.validate_metrics(GOOD), GOOD)

    def test_cli_rejects_non_loopback(self):
        # main() would serve forever on success; only exercise the loopback guard.
        with self.assertRaises(SystemExit):
            lab_server.main(["--host", "0.0.0.0", "--port", "0"])


if __name__ == "__main__":
    unittest.main()
