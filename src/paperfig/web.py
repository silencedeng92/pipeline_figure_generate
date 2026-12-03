"""Serve the local paperfig workspace over the loopback interface."""

from __future__ import annotations

import json
import os
import re
import shutil
import webbrowser
from contextlib import contextmanager
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Iterator
from urllib.parse import urlsplit

from .web_jobs import JobConflict, JobStore


_STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
_MEDIA_TYPES = {".png": "image/png", ".svg": "image/svg+xml", ".pdf": "application/pdf"}
_JOB_URL = re.compile(r"/api/jobs/([a-f0-9]{32})(?:/(select|retry|files/([^/]+)))?")
_MAX_BODY_BYTES = 33 * 1024 * 1024
_PAGE_POLICY = (
    "default-src 'self'; img-src 'self' blob: data:; "
    "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
)
_SVG_POLICY = "sandbox; default-src 'none'; img-src data:; style-src 'unsafe-inline'"


class WebServer(ThreadingHTTPServer):
    def __init__(self, port: int, jobs: JobStore) -> None:
        self.jobs = jobs
        super().__init__(("127.0.0.1", port), _Request)


class _Request(BaseHTTPRequestHandler):
    server: WebServer
    timeout = 30

    def _start(
        self, status: HTTPStatus, media_type: str, length: int, *, policy: str = _PAGE_POLICY,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", media_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", policy)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()

    def _send(self, status: HTTPStatus, media_type: str, body: bytes) -> None:
        self._start(status, media_type, len(body))
        self.wfile.write(body)

    def _json(self, status: HTTPStatus, body: dict[str, object]) -> None:
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self._send(status, "application/json; charset=utf-8", encoded)

    def _error(self, status: HTTPStatus, message: str) -> None:
        self._json(status, {"error": message})

    def _allowed_host(self) -> bool:
        port = self.server.server_port
        return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

    def _read_json(self) -> dict[str, object] | None:
        if self.headers.get_content_type() != "application/json" or "Transfer-Encoding" in self.headers:
            self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "请发送 JSON 请求。")
            return None

        length = self.headers.get("Content-Length", "")
        if not re.fullmatch(r"[0-9]{1,10}", length):
            self._error(HTTPStatus.BAD_REQUEST, "请求长度无效。")
            return None
        size = int(length)
        if size > _MAX_BODY_BYTES:
            self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "上传内容过大。参考图合计上限为 24 MiB。")
            return None

        try:
            data = json.loads(self.rfile.read(size).decode("utf-8"))
        except (ValueError, RecursionError):
            self._error(HTTPStatus.BAD_REQUEST, "请求内容不是有效的 JSON。")
            return None
        except TimeoutError:
            self._error(HTTPStatus.REQUEST_TIMEOUT, "请求上传超时。")
            return None
        if not isinstance(data, dict):
            self._error(HTTPStatus.BAD_REQUEST, "请发送 JSON 对象。")
            return None
        return data

    def do_GET(self) -> None:
        if not self._allowed_host():
            self._error(HTTPStatus.FORBIDDEN, "请使用本地工作台地址。")
            return

        path = urlsplit(self.path).path
        match = _JOB_URL.fullmatch(path)
        try:
            if path in _STATIC:
                name, media_type = _STATIC[path]
                asset = files("paperfig").joinpath("web_static", name)
                self._send(HTTPStatus.OK, media_type, asset.read_bytes())
            elif path == "/api/jobs":
                self._json(HTTPStatus.OK, self.server.jobs.list_jobs())
            elif match and match[3]:
                self._send_artifact(self.server.jobs.artifact(match[1], match[3]))
            elif match and match[2] is None:
                self._json(HTTPStatus.OK, self.server.jobs.get_job(match[1]))
            else:
                self._error(HTTPStatus.NOT_FOUND, "页面或任务不存在。")
        except FileNotFoundError:
            self._error(HTTPStatus.NOT_FOUND, "任务或产物不存在。")

    def _send_artifact(self, path: Path) -> None:
        with path.open("rb") as artifact:
            media_type = _MEDIA_TYPES[path.suffix]
            policy = _SVG_POLICY if path.suffix == ".svg" else _PAGE_POLICY
            self._start(HTTPStatus.OK, media_type, os.fstat(artifact.fileno()).st_size, policy=policy)
            shutil.copyfileobj(artifact, self.wfile)

    def do_POST(self) -> None:
        origin = self.headers.get("Origin")
        if not self._allowed_host() or (origin is not None and origin != f"http://{self.headers.get('Host')}"):
            self._error(HTTPStatus.FORBIDDEN, "请从本地工作台提交任务。")
            return

        path = urlsplit(self.path).path
        match = _JOB_URL.fullmatch(path)
        if path != "/api/jobs" and (not match or match[2] not in {"select", "retry"}):
            self._error(HTTPStatus.NOT_FOUND, "任务操作不存在。")
            return
        data = self._read_json()
        if data is None:
            return

        try:
            if match is None:
                job = self.server.jobs.create_job(data)
            elif match[2] == "select":
                job = self.server.jobs.select_candidate(match[1], data.get("candidate"))
            else:
                job = self.server.jobs.retry_job(match[1])
        except FileNotFoundError:
            self._error(HTTPStatus.NOT_FOUND, "任务或产物不存在。")
        except JobConflict as exc:
            self._error(HTTPStatus.CONFLICT, str(exc))
        except ValueError as exc:
            self._error(HTTPStatus.BAD_REQUEST, str(exc))
        else:
            self._json(HTTPStatus.CREATED if match is None else HTTPStatus.ACCEPTED, job)

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        if isinstance(code, int) and code >= HTTPStatus.INTERNAL_SERVER_ERROR:
            super().log_request(code, size)


@contextmanager
def _workspace_lock(root: Path) -> Iterator[None]:
    directory = root / "outputs" / "paperfig-web"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".serve.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("A paperfig web server is already using this workspace.") from exc
        yield


def serve(root: Path, port: int, *, open_browser: bool = True) -> None:
    if not 1 <= port <= 65535:
        raise ValueError("--port must be between 1 and 65535")
    with _workspace_lock(root), WebServer(port, JobStore(root)) as server:
        address = f"http://127.0.0.1:{server.server_port}"
        print(f"paperfig web: {address}", flush=True)
        if open_browser:
            webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return
