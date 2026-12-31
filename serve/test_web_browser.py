"""Opt-in headless-Chromium smoke tests for the real serve/web assets.

The default unittest discovery skips these tests.  CI sets ABYSS_WEB_SMOKE=1 and
ABYSS_BROWSER_BIN to require them.  Every run uses a loopback fake server and a
new browser profile; there are no third-party Python or browser dependencies.
"""
from __future__ import annotations

import html
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "serve" / "web"
PREFIX = "/smoke-prefix/"
ENABLED = os.environ.get("ABYSS_WEB_SMOKE") == "1"
XSS = '<img src=x onerror="window.__smokeXss=1">'


def browser_path() -> str | None:
    configured = os.environ.get("ABYSS_BROWSER_BIN")
    if configured:
        return configured
    for name in ("google-chrome-stable", "google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return found
    return None


BROWSER = browser_path()


def sse(value) -> bytes:
    data = "[DONE]" if value == "[DONE]" else json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return f"data: {data}\n\n".encode("utf-8")


def delta(text: str, job: str | None = None) -> dict:
    value = {"choices": [{"delta": {"content": text}}]}
    if job:
        value["id"] = job
    return value


class FakeWebServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, scenario: str, smoke_js: str):
        super().__init__(("127.0.0.1", 0), FakeWebHandler)
        self.scenario = scenario
        self.smoke_js = smoke_js
        self.requests = []
        self.outside_prefix = []
        self.completions = 0
        self.completion_bodies = []
        self.resume_from = []
        self.resume_ids = []
        self.jobs = set()
        self.cancel_ids = []
        self.cancel_event = threading.Event()
        self.done_event = threading.Event()
        self.lock = threading.Lock()


class FakeWebHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    disable_nagle_algorithm = True

    def log_message(self, *args):
        pass

    def _json(self, status: int, value) -> None:
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def _bytes(self, body: bytes, content_type: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def _stream(self, parts: list[bytes], delay: float = 0) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        for part in parts:
            try:
                self.wfile.write(part)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return
            if delay:
                time.sleep(delay)

    def _index(self) -> None:
        source = (WEB / "index.html").read_text(encoding="utf-8")
        needle = '<script src="web/app.js"></script>'
        if source.count(needle) != 1:
            raise AssertionError("the web app's script seam moved")
        smoke = (needle + "\n<script>\n" + self.server.smoke_js + "\n</script>"
                 + '\n<img src="__smoke-ready" alt="" style="display:none">')
        source = source.replace(needle, smoke, 1)
        self._bytes(source.encode("utf-8"), "text/html; charset=utf-8")

    def _static(self, relative: str) -> None:
        if relative.startswith("web/"):
            name, base = relative[4:], WEB
            types = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                     ".svg": "image/svg+xml", ".webmanifest": "application/manifest+json"}
        elif relative.startswith("fonts/"):
            name, base = relative[6:], WEB / "fonts"
            types = {".woff2": "font/woff2"}
        else:
            self._json(404, {"error": {"message": "not found"}})
            return
        file = base / name
        if (not name or "/" in name or "\\" in name or file.suffix not in types or
                file.name == "index.html" or not file.is_file()):
            self._json(404, {"error": {"message": "not found"}})
            return
        self._bytes(file.read_bytes(), types[file.suffix])

    def do_GET(self) -> None:
        self.server.requests.append(("GET", self.path))
        path = urlsplit(self.path).path
        if not path.startswith(PREFIX):
            self.server.outside_prefix.append(self.path)
            self._json(404, {"error": {"message": "outside the smoke prefix"}})
            return
        relative = path[len(PREFIX):]
        if not relative:
            self._index()
        elif relative == "__smoke-ready":
            self.server.done_event.wait(40)
            self._bytes(b'<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"></svg>', "image/svg+xml")
        elif relative == "health":
            self._json(200, {"model": "smoke-model", "images": False, "max_context": 32768,
                             "version": "0", "defaults": {}, "mcp_tools": False, "status": "ready"})
        elif relative == "v1/strata/stream":
            self._resume()
        elif relative in {"metrics", "mcp", "api/update"}:
            self._json(404, {"error": {"message": "not needed by this smoke test"}})
        else:
            self._static(relative)

    def do_POST(self) -> None:
        self.server.requests.append(("POST", self.path))
        path = urlsplit(self.path).path
        if not path.startswith(PREFIX):
            self.server.outside_prefix.append(self.path)
            self._json(404, {"error": {"message": "outside the smoke prefix"}})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
        except (ValueError, OSError):
            self._json(400, {"error": {"message": "bad request"}})
            return
        relative = path[len(PREFIX):]
        if relative == "__smoke-done":
            self.server.done_event.set()
            self._json(200, {"ok": True})
            return
        if relative == "v1/strata/cancel":
            try:
                job = json.loads(body or b"{}").get("id")
            except json.JSONDecodeError:
                job = None
            self.server.cancel_ids.append(job)
            self.server.cancel_event.set()
            self._json(200, {"ok": True})
            return
        if relative != "v1/chat/completions":
            self._json(404, {"error": {"message": "not found"}})
            return
        try:
            body = json.loads(body or b"{}")
        except (json.JSONDecodeError, UnicodeDecodeError):
            self.server.completion_bodies.append({"__invalid_json__": body.decode("utf-8", "replace")})
            self._json(400, {"error": {"message": "invalid JSON request"}})
            return
        self.server.completion_bodies.append(body)
        if (not isinstance(body, dict) or body.get("model") != "smoke-model"
                or not isinstance(body.get("messages"), list) or not body["messages"]):
            self._json(400, {"error": {"message": "invalid smoke completion request"}})
            return
        if body.get("stream") is not True:
            # Mirror the server's non-streaming path: a plain JSON message, never SSE.
            self._json(200, {"id": "job-nonstream", "choices": [{"message": {"role": "assistant",
                                                                               "content": "non-streamed response"}}]})
            return
        with self.server.lock:
            self.server.completions += 1
            number = self.server.completions
        self._completion(number, body)

    def _completion(self, number: int, body: dict) -> None:
        scenario = self.server.scenario
        if scenario == "stream":
            payload = b"".join((
                sse(delta("Aé😀", "job-stream")),
                sse(delta(" " + XSS + " [bad](javascript:window.__smokeXss=1)")),
                sse({"usage": {"prompt_tokens": 1, "completion_tokens": 4,
                               "prompt_tokens_details": {"cached_tokens": 0}}}),
                sse("[DONE]"),
            ))
            # One-byte writes split JSON, SSE newlines, and both UTF-8 sequences across reads.
            self._stream([payload[i:i + 1] for i in range(len(payload))], delay=0.001)
        elif scenario == "cancel_retry" and number == 1:
            self._stream([sse(delta("partial", "job-cancel"))])
            self.server.cancel_event.wait(5)
        elif scenario == "cancel_retry":
            self._stream([sse(delta("retried", "job-retry")), sse("[DONE]")])
        elif scenario == "disconnect":
            if body.get("strata_resume") is True:
                self.server.jobs.add("job-disconnect")
            self._stream([sse(delta("before", "job-disconnect"))])  # no [DONE]: the connection dropped
        elif scenario == "errors" and number == 1:
            self._json(500, {"error": {"message": "fake HTTP failure"}})
        elif scenario == "errors":
            self._stream([sse({"id": "job-error", "error": {"message": "fake stream failure"}})])
        elif scenario == "prefix":
            self._stream([sse(delta("prefix ok", "job-prefix")), sse("[DONE]")])
        else:
            self._json(500, {"error": {"message": "unexpected fake-server state"}})

    def _resume(self) -> None:
        query = parse_qs(urlsplit(self.path).query)
        self.server.resume_from.append(query.get("from", [None])[0])
        self.server.resume_ids.append(query.get("id", [None])[0])
        if query.get("id", [None])[0] not in self.server.jobs:
            self._json(404, {"error": {"message": "no resumable answer"}})
            return
        if len(self.server.resume_from) == 1:
            self._json(503, {"error": {"message": "fake retry"}})
            return
        self._stream([sse(delta(" after")), sse("[DONE]")])


COMMON_JS = r'''
(() => {
  "use strict";
  const checks = [];
  const check = (condition, label) => {
    if (!condition) throw new Error(label);
    checks.push(label);
  };
  const waitFor = async (condition, label) => {
    const start = Date.now();
    while (!condition()) {
      if (Date.now() - start > 15000) throw new Error("timeout: " + label);
      await new Promise((resolve) => setTimeout(resolve, 20));
    }
  };
  const finish = (error) => {
    const out = document.createElement("pre");
    out.id = "web-smoke-result";
    out.textContent = JSON.stringify({ok: !error, checks, error: error ? String(error.stack || error) : null});
    document.body.appendChild(out);
    fetch("__smoke-done", {method: "POST"}).catch(() => {});
  };
  // __DRIVER__
  (async () => {
    try {
      await waitFor(() => health.model === "smoke-model", "application start");
      await drive();
      finish(null);
    } catch (error) {
      finish(error);
    }
  })();
})();
'''


DRIVERS = {
    "stream": r'''
async function drive() {
  const xss = "<img src=x onerror=\"window.__smokeXss=1\">";
  $("input").value = xss;
  await send();
  const message = messages[messages.length - 1];
  const expected = "Aé😀 " + xss + " [bad](javascript:window.__smokeXss=1)";
  check(message.text === expected, "split SSE and UTF-8 chunks reassembled");
  check(!message.error, "stream finished without an error");
  const user = $("chat").querySelector(".st-msg--user .st-bubble");
  const assistant = $("chat").lastElementChild.querySelector(".st-bubble");
  check(user.textContent === xss, "user markup stayed literal");
  check(assistant.textContent.includes(xss), "assistant markup stayed literal");
  check(!assistant.querySelector("img, script, iframe"), "active HTML was not rendered");
  check(!document.querySelector("a[href^=\"javascript:\"]"), "unsafe links were not rendered");
  check(window.__smokeXss === undefined, "message markup did not execute");
}
''',
    "cancel_retry": r'''
async function drive() {
  $("input").value = "cancel";
  const pending = send();
  await waitFor(() => busy && busy.job === "job-cancel", "cancel stream started");
  stopAnswer();
  await pending;
  check(messages[messages.length - 1].stopped === true, "cancel marked the answer stopped");
  regenerate();
  await waitFor(() => !busy && messages[messages.length - 1].text === "retried", "retry finished");
  check(!messages[messages.length - 1].error, "retry finished without an error");
}
''',
    "disconnect": r'''
async function drive() {
  $("input").value = "disconnect";
  await send();
  const message = messages[messages.length - 1];
  check(message.text === "before after", "disconnect resumed after the last received chunk");
  check(!message.error, "reconnect finished without an error");
  check(!busy, "reconnect released the busy state");
}
''',
    "errors": r'''
async function drive() {
  $("input").value = "http";
  await send();
  check(messages[messages.length - 1].error === "fake HTTP failure", "HTTP error reached the message");
  regenerate();
  await waitFor(() => !busy && messages[messages.length - 1].error === "fake stream failure",
                "stream error finished");
  check(messages[messages.length - 1].error === "fake stream failure", "SSE error reached the message");
}
''',
    "prefix": r'''
async function drive() {
  check(location.pathname === "/smoke-prefix/", "application loaded below the path prefix");
  $("input").value = "prefix";
  await send();
  check(messages[messages.length - 1].text === "prefix ok", "prefixed API stream completed");
}
''',
}


@unittest.skipUnless(ENABLED, "opt-in: set ABYSS_WEB_SMOKE=1 and ABYSS_BROWSER_BIN")
class WebBrowserSmoke(unittest.TestCase):
    def setUp(self):
        if not BROWSER:
            self.fail("ABYSS_WEB_SMOKE=1 requires Chromium/Chrome or ABYSS_BROWSER_BIN")

    def run_smoke(self, scenario: str):
        # Keep the driver inside the runner closure so it shares check() and waitFor().
        smoke_js = COMMON_JS.replace("  // __DRIVER__", DRIVERS[scenario])
        expected_messages = {
            "stream": [{"role": "user", "content": XSS}],
            "cancel_retry": [{"role": "user", "content": "cancel"}],
            "disconnect": [{"role": "user", "content": "disconnect"}],
            "errors": [{"role": "user", "content": "http"}],
            "prefix": [{"role": "user", "content": "prefix"}],
        }
        expected_requests = {"stream": 1, "cancel_retry": 2, "disconnect": 1, "errors": 2, "prefix": 1}
        short_root = "/tmp" if os.name != "nt" and Path("/tmp").is_dir() else None
        with tempfile.TemporaryDirectory(prefix=".web-smoke-", dir=short_root) as temporary:
            server = FakeWebServer(scenario, smoke_js)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            # Pass only the environment a headless browser needs; the caller's profile and tokens stay out.
            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": temporary,
                "TMPDIR": temporary,
                "XDG_CONFIG_HOME": temporary + "/config",
                "XDG_CACHE_HOME": temporary + "/cache",
                "XDG_RUNTIME_DIR": temporary + "/run",
                "LANG": os.environ.get("LANG", "C.UTF-8"),
                "LC_ALL": os.environ.get("LC_ALL", ""),
                "TZ": os.environ.get("TZ", "UTC"),
                "NO_PROXY": "127.0.0.1,localhost",
                "no_proxy": "127.0.0.1,localhost",
            }
            (Path(temporary) / "run").mkdir(mode=0o700)
            # The CI runner's unprivileged browser package may not start its sandbox; the smoke page is local,
            # static and isolated in a disposable profile.  Users running locally can use the same flag only here.
            command = [
                BROWSER, "--headless=new", "--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage",
                "--disable-background-networking", "--disable-component-update", "--disable-default-apps",
                "--disable-extensions", "--disable-sync", "--no-first-run", "--no-default-browser-check",
                "--no-proxy-server", "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
                "--user-data-dir=" + temporary + "/profile", "--dump-dom",
                f"http://127.0.0.1:{server.server_address[1]}{PREFIX}",
            ]
            stderr = ""
            try:
                process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                           encoding="utf-8", errors="replace", env=env, start_new_session=True)
                try:
                    stdout, stderr = process.communicate(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        stdout, stderr = process.communicate(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        stdout, stderr = process.communicate()
                    detail = (stderr or "").strip()[-2000:]
                    self.fail("Chromium smoke test timed out" + (f": {detail}" if detail else ""))
                if process.returncode != 0:
                    detail = (stderr or "").strip()[-2000:]
                    self.fail(f"Chromium exited {process.returncode}" + (f": {detail}" if detail else ""))
            finally:
                server.shutdown()
                server.server_close()
                thread.join(5)
            detail = (stderr or "").strip()[-2000:]
            match = re.search(r'<pre id="web-smoke-result">(.*?)</pre>', stdout or "", re.DOTALL)
            if not match:
                self.fail(f"Chromium exited {process.returncode} without a smoke result" +
                          (f": {detail}" if detail else ""))
            try:
                result = json.loads(html.unescape(match.group(1)))
            except json.JSONDecodeError as error:
                self.fail(f"invalid browser smoke result: {error}" + (f": {detail}" if detail else ""))
            if not result.get("ok"):
                self.fail("browser smoke failed: " + (result.get("error") or "unknown error")[:4000] +
                          (f": {detail}" if detail else ""))
            self.assertEqual(server.outside_prefix, [], "a browser request escaped the path prefix")
            self.assertEqual(len(server.completion_bodies), expected_requests[scenario],
                             "unexpected number of completion requests")
            for body in server.completion_bodies:
                self.assertEqual(body.get("model"), "smoke-model")
                self.assertIs(body.get("stream"), True)
                self.assertIs(body.get("strata_resume"), True)
                self.assertEqual(body.get("messages"), expected_messages[scenario])
            return result, server

    def test_stream_boundaries_and_safe_message_rendering(self):
        result, _ = self.run_smoke("stream")
        self.assertEqual(len(result["checks"]), 7)

    def test_cancel_and_retry(self):
        _, server = self.run_smoke("cancel_retry")
        deadline = time.time() + 2
        while not server.cancel_ids and time.time() < deadline:
            time.sleep(0.01)
        self.assertEqual(server.cancel_ids, ["job-cancel"])
        self.assertEqual(server.completions, 2)

    def test_disconnect_reconnects_from_the_last_chunk(self):
        _, server = self.run_smoke("disconnect")
        self.assertEqual(server.resume_from, ["1", "1"])
        self.assertEqual(server.resume_ids, ["job-disconnect", "job-disconnect"])

    def test_http_and_stream_errors(self):
        _, server = self.run_smoke("errors")
        self.assertEqual(server.completions, 2)

    def test_path_prefix_for_page_assets_and_api(self):
        _, server = self.run_smoke("prefix")
        paths = {urlsplit(path).path for _, path in server.requests}
        required = {PREFIX, PREFIX + "web/app.js", PREFIX + "health", PREFIX + "v1/chat/completions"}
        self.assertLessEqual(required, paths)


if __name__ == "__main__":
    unittest.main()
