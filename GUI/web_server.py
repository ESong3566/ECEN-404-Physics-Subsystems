"""Loopback-only training controls and read-only saved-result delivery.

Run in WSL: venv/bin/python -B -m GUI.web_server --port 8765.
The HTTP layer accepts typed settings, never command strings or executable paths.
"""
from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import mimetypes
from pathlib import Path
import platform
import secrets
import signal
import subprocess
import sys
from urllib.parse import parse_qs, unquote, urlsplit
import webbrowser

from .web_jobs import JobManager, MODELS, ROOT, confined, study_name

MAX_REQUEST_BYTES = 16384
MAX_STATIC_BYTES = 128 * 1024 * 1024
SAVED_EXTENSIONS = {".html", ".js", ".css", ".json", ".csv", ".png", ".svg", ".gif",
                    ".md", ".pdf", ".tex", ".jpg", ".jpeg", ".webp", ".ico"}
ASSETS = {
    "/": "training_demo.html",
    "/training_demo.css": "training_demo.css",
    "/demo_training.js": "demo_training.js",
}


class APIError(Exception):
    def __init__(self, status, message):
        self.status, self.message = status, message


class LocalServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address=("127.0.0.1", 8765), *, manager=None, root=ROOT,
                 results_api=None):
        if address[0] != "127.0.0.1":
            raise ValueError("This server only binds to 127.0.0.1.")
        self.root = Path(root).resolve()
        self.manager = manager or JobManager(self.root)
        self.token = secrets.token_urlsafe(32)
        self.results_api = results_api
        try:
            super().__init__(address, Handler)
        except BaseException:
            self.manager.close()
            raise
        port = self.server_address[1]
        self.allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        self.allowed_origins = {"http://" + host for host in self.allowed_hosts}
        self.url = f"http://127.0.0.1:{port}/"

    def result_functions(self):
        if self.results_api is None:
            from . import live_results
            return live_results
        return self.results_api

    def server_close(self):
        self.manager.close()
        super().server_close()


class Handler(BaseHTTPRequestHandler):
    server_version = "PINNLocal/1"

    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def log_message(self, format, *args):
        # Do not log URL tokens, request bodies or experimental data.
        if len(args) > 1 and str(args[1]).startswith("5"):
            print("Local server request failed", file=sys.stderr)

    def _guard(self, *, mutation=False):
        if not ipaddress.ip_address(self.client_address[0]).is_loopback:
            raise APIError(403, "Only local connections are accepted.")
        if self.headers.get("Host") not in self.server.allowed_hosts:
            raise APIError(403, "Unexpected Host header.")
        origin = self.headers.get("Origin")
        if origin is not None and origin not in self.server.allowed_origins:
            raise APIError(403, "Cross-origin requests are not accepted.")
        if mutation:
            supplied = self.headers.get("X-CSRF-Token", "")
            if not secrets.compare_digest(supplied, self.server.token):
                raise APIError(403, "Missing or invalid request token. Reload the local page.")
            if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
                raise APIError(415, "Use application/json.")
            if self.headers.get("Transfer-Encoding"):
                raise APIError(400, "Chunked request bodies are not accepted.")

    def _json_body(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise APIError(400, "Invalid Content-Length.")
        if not 0 < length <= MAX_REQUEST_BYTES:
            raise APIError(413, "Request body must contain 1–16384 bytes.")
        def nonfinite(value):
            raise ValueError("Nonfinite JSON number: " + value)
        try:
            data = self.rfile.read(length)
            if len(data) != length:
                raise ValueError("Incomplete request")
            return json.loads(data, parse_constant=nonfinite)
        except (ValueError, UnicodeError):
            raise APIError(400, "Invalid JSON request.")

    def _send(self, status, data, content_type="application/json; charset=utf-8"):
        if not isinstance(data, bytes):
            data = json.dumps(data, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(data)

    def _run(self, action):
        try:
            action()
        except APIError as error:
            self._send(error.status, {"error": error.message, "message": error.message})
        except FileExistsError as error:
            self._send(409, {"error": str(error), "message": str(error)})
        except (KeyError, FileNotFoundError) as error:
            self._send(404, {"error": str(error), "message": str(error)})
        except (ValueError, TypeError) as error:
            self._send(400, {"error": str(error), "message": str(error)})
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        except Exception as error:
            print(f"Local server error: {type(error).__name__}: {error}", file=sys.stderr)
            self._send(500, {"error": "Local server error; see its terminal log.",
                             "message": "Local server error; see its terminal log."})

    def do_GET(self):
        self._run(self._get)

    def do_POST(self):
        self._run(self._post)

    def _route(self):
        parsed = urlsplit(self.path)
        if parsed.scheme or parsed.netloc:
            raise APIError(400, "Only local relative URLs are accepted.")
        path = unquote(parsed.path)
        if "\\" in path or "\0" in path or any(p in (".", "..") for p in path.split("/")):
            raise APIError(403, "Invalid path.")
        return path, parse_qs(parsed.query, max_num_fields=12)

    def _results_ready(self, name):
        study_name(name)
        if name in self.server.manager.active_studies():
            raise APIError(409, "Held-out results become available after the active workflow finishes. Training losses are available in Jobs.")

    def _get(self):
        self._guard()
        path, query = self._route()
        manager = self.server.manager
        if path == "/api/bootstrap":
            import os
            self._send(200, {"csrf_token": self.server.token,
                "models": [{"id": key, **value} for key, value in MODELS.items()],
                "shots": manager.shots, "capabilities": {"prediction_backend": "native",
                    "max_workers": min(16, os.cpu_count() or 1), "max_epochs": 100000,
                    "max_hidden": 512, "max_depth": 32, "fold_selection": "all_or_one"},
                "local_only": True, "active_job_limit": 1})
        elif path == "/api/jobs":
            self._send(200, {"jobs": manager.list()})
        elif path.startswith("/api/jobs/") and len(path.split("/")) == 4:
            self._send(200, manager.get(path.split("/")[3]))
        elif path == "/api/studies":
            active = manager.active_studies() | manager.hidden_studies()
            rows = self.server.result_functions().list_studies(self.server.root)
            self._send(200, {"studies": [row for row in rows if
                not any(row.get(key) in active for key in ("study", "name", "id"))]})
        elif path.startswith("/api/studies/") and len(path.split("/")) == 4:
            name = path.split("/")[3]
            self._results_ready(name)
            self._send(200, self.server.result_functions().study_summary(self.server.root, name))
        elif path.startswith("/api/studies/") and path.endswith("/scores") and len(path.split("/")) == 5:
            if query:
                raise ValueError("The score-table endpoint does not accept query parameters.")
            name = path.split("/")[3]
            self._results_ready(name)
            if self.server.results_api is None:
                from .live_scores import study_scores
            else:
                study_scores = self.server.results_api.study_scores
            scores = study_scores(self.server.root, name)
            profile = manager.profile_status(name)
            if profile.get("status") == "profiling":
                scores["cost_status"] = "profiling"
            elif profile.get("status") in {"failed", "cancelled"} and scores.get("cost_status") != "completed":
                scores["cost_status"] = "failed"
                scores["cost_error"] = profile.get("error") or "Cost calculation was cancelled."
            elif profile.get("status") == "completed" and scores.get("cost_status") in {"not_profiled", "profiling"}:
                scores["cost_status"] = "failed"
                scores["cost_error"] = "Cost calculation ended without a complete verified receipt. Retry the calculation."
            if scores.get("cost_status") in {"profiling", "failed"}:
                for row in scores.get("rows", []):
                    if row.get("inference_mflop") is None and row.get("cost_status") in {None, "not_profiled", "profiling"}:
                        row.update(cost_status=scores["cost_status"], cost_error=scores.get("cost_error"))
            self._send(200, scores)
        elif path == "/api/comparison":
            if set(query) != {"studies", "shot"} or any(len(v) != 1 for v in query.values()):
                raise ValueError("Supply one studies list and one shot.")
            studies = query["studies"][0].split(",")
            if not 1 <= len(studies) <= 6 or len(set(studies)) != len(studies):
                raise ValueError("Compare one to six distinct studies.")
            for name in studies:
                self._results_ready(name)
            shot = query["shot"][0]
            if not re_shot(shot):
                raise ValueError("Invalid shot identifier.")
            self._send(200, self.server.result_functions().comparison(self.server.root, studies, shot))
        elif path in ASSETS:
            self._file(confined(self.server.root / "GUI" / ASSETS[path], self.server.root / "GUI"))
        elif path.startswith("/saved/"):
            parts = path.split("/")
            if len(parts) < 4 or not all(parts[2:]):
                raise APIError(404, "Choose an existing saved result file.")
            name = parts[2]
            self._results_ready(name)
            results = confined(self.server.root / "results", self.server.root)
            study = confined(results / name, results)
            file = confined(study.joinpath(*parts[3:]), study)
            if file.suffix.lower() not in SAVED_EXTENSIONS:
                raise APIError(403, "This artifact type is not served by the results website.")
            self._file(file)
        else:
            raise APIError(404, "No such local endpoint.")

    def _file(self, path):
        if not path.is_file():
            raise APIError(404, "Saved file is unavailable; viewing never regenerates it.")
        if path.stat().st_size > MAX_STATIC_BYTES:
            raise APIError(413, "This file exceeds the local viewer's size limit.")
        mime = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        if path.suffix == ".js":
            mime = "text/javascript"
        self._send(200, path.read_bytes(), mime)

    def _post(self):
        self._guard(mutation=True)
        path, query = self._route()
        if query:
            raise ValueError("POST endpoints do not accept query parameters.")
        payload = self._json_body()
        if path == "/api/jobs":
            self._send(201, self.server.manager.create(payload))
        elif path.startswith("/api/jobs/") and path.endswith("/cancel") and len(path.split("/")) == 5:
            if payload != {}:
                raise ValueError("Cancellation requires an empty JSON object.")
            self._send(200, self.server.manager.cancel(path.split("/")[3]))
        elif path.startswith("/api/jobs/") and path.endswith("/hide") and len(path.split("/")) == 5:
            if payload != {}:
                raise ValueError("Removing a run requires an empty JSON object.")
            self._send(200, self.server.manager.hide(path.split("/")[3]))
        elif path.startswith("/api/studies/") and path.endswith("/profile") and len(path.split("/")) == 5:
            if payload != {}:
                raise ValueError("Cost calculation requires an empty JSON object.")
            self._send(202, self.server.manager.profile(path.split("/")[3]))
        else:
            raise APIError(404, "No such local endpoint.")


def re_shot(value):
    import re
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value) is not None


def open_browser(url):
    """Open an HTTP URL on the desktop, using the Windows browser from WSL."""
    try:
        if "microsoft" in platform.release().lower():
            encoded = base64.b64encode(url.encode("utf-8")).decode("ascii")
            # Keep the URL as data, never as executable PowerShell source.
            script = ("$pinnUrl = [Text.Encoding]::UTF8.GetString("
                      f"[Convert]::FromBase64String('{encoded}')); "
                      "Start-Process -FilePath $pinnUrl")
            subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive",
                            "-Command", script], check=True, capture_output=True, timeout=15)
            return True
        return bool(webbrowser.open(url))
    except (OSError, subprocess.SubprocessError, webbrowser.Error):
        return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true", help="Print the local URL without opening a browser")
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("--port must be from 0 to 65535 (0 chooses an available port)")
    server = LocalServer(("127.0.0.1", args.port))
    print(f"Local PINN training and results: {server.url}", flush=True)
    print("Ctrl+C stops the server and its owned training jobs.", flush=True)
    previous_term = signal.getsignal(signal.SIGTERM)
    def stop_server(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop_server)
    try:
        if not args.no_open and not open_browser(server.url):
            print("Automatic browser opening failed; the server will keep running.\n"
                  f"Open this address in your desktop browser: {server.url}", flush=True)
        server.serve_forever(poll_interval=.2)
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, previous_term)
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
