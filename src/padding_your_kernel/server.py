"""Loopback-only workbench for the bundled single-kernel cases."""
import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import socket
import sys
from threading import Lock
from urllib.parse import urlsplit

from .live import BusyError, Jobs
from .model import analyze, presets, VERSION

PACKAGE = Path(__file__).resolve().parent
WEB = PACKAGE / "web"
if not WEB.is_dir():
    WEB = PACKAGE.parents[1] / "web"
ASSETS = {"app.js":"text/javascript; charset=utf-8", "style.css":"text/css; charset=utf-8",
          "experiment.css":"text/css; charset=utf-8", "mark.svg":"image/svg+xml"}


def exact_json(value):
    def encode(x):
        if type(x) is int and abs(x) > 2**53 - 1:
            return str(x)
        if isinstance(x, dict):
            return {k:encode(v) for k,v in x.items()}
        if isinstance(x, (tuple,list)):
            return [encode(v) for v in x]
        return x
    return json.dumps(encode(value), ensure_ascii=False, allow_nan=False).replace("<","\\u003c")


def render_page():
    boot = dict(presets=presets(), version=VERSION)
    return (WEB/"index.html").read_text(encoding="utf8").replace("<!-- bootstrap -->",exact_json(boot))


class Server(ThreadingHTTPServer):
    # Each instance owns a different Python interpreter and in-memory job queue.
    allow_reuse_port = False

    def server_bind(self):
        if sys.platform == "win32":
            # SO_REUSEADDR on Windows permits two live listeners on the same port.
            self.allow_reuse_address = False
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def __init__(self, port=8765, jobs=None):
        super().__init__(("127.0.0.1", port), Handler)
        self.jobs = jobs or Jobs()
        self.analysis_lock = Lock()

    def server_close(self):
        super().server_close()
        if hasattr(self, "jobs"):
            self.jobs.close()


class Handler(BaseHTTPRequestHandler):
    def send_content(self, data, media_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type",media_type)
        self.send_header("Content-Length",str(len(data)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, body, status=200):
        self.send_content(exact_json(body).encode(), "application/json; charset=utf-8", status)

    def local(self):
        host = self.headers.get("Host", "").lower()
        port = self.server.server_port
        allowed = {f"{domain}:{port}" for domain in ("127.0.0.1","localhost")}
        if port == 80:
            allowed.update(("127.0.0.1","localhost"))
        origin = self.headers.get("Origin")
        return host in allowed and (origin is None or origin.lower() == "http://"+host)

    def do_GET(self):
        if not self.local():
            return self.send_json({"error":"仅允许本地同源访问。"},403)
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            return self.send_content(render_page().encode(), "text/html; charset=utf-8")
        if path[1:] in ASSETS:
            return self.send_content((WEB/path[1:]).read_bytes(), ASSETS[path[1:]])
        if path == "/api/presets":
            return self.send_json(dict(presets=presets(), version=VERSION))
        if re.fullmatch(r"/api/jobs/[a-f0-9]{24}", path):
            job = self.server.jobs.get(path.rsplit("/",1)[1])
            if job:
                return self.send_json(job)
        self.send_json({"error":"找不到页面或任务，可能已过期。"},404)

    def do_POST(self):
        if not self.local():
            return self.send_json({"error":"仅允许本地同源访问。"},403)
        if self.path not in ("/api/analyze","/api/run","/api/profile"):
            return self.send_json({"error":"未知接口。"},404)
        if self.headers.get_content_type() != "application/json":
            return self.send_json({"error":"需要 JSON 参数。"},415)
        try:
            length = int(self.headers.get("Content-Length","0"))
            if not 0 < length <= 8192:
                raise ValueError("请求大小超出范围。")
            values = json.loads(self.rfile.read(length))
            if self.path in ("/api/run","/api/profile"):
                job = self.server.jobs.start(values, profile_only=self.path == "/api/profile")
                return self.send_json(job,202)
            with self.server.analysis_lock:
                report = analyze(values)
            self.send_json(report)
        except (ValueError, TypeError, RecursionError) as exc:
            self.send_json({"error":str(exc)},400)
        except BusyError as exc:
            self.send_json({"error":str(exc)},409)
        except (ConnectionAbortedError,ConnectionResetError,BrokenPipeError):
            pass
        except Exception as exc:
            self.send_json({"error":"计算失败。"+(str(exc) or type(exc).__name__)},500)


def serve(port=8765):
    try:
        server = Server(port)
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE and getattr(exc, "winerror", None) not in (10013, 10048):
            raise
        raise SystemExit(
            f"无法绑定 127.0.0.1:{port}，端口已占用或受限。"
            "请先关闭旧工作台，或用 --port 0 自动选择空闲端口。"
        ) from exc
    with server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        print(f"Python: {sys.executable}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
