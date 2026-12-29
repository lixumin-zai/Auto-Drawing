"""Lightweight Frontend Static + API Reverse-Proxy Server for Img2Draw Studio.

Allows hosting the web UI on a gateway/edge node (e.g. `4090-prod2:/apps/home/cv/auto-draw` on port 10009)
with zero GPU VRAM overhead while forwarding `/api/*` inference calls to the remote GPU inference node
(e.g. `http://10.225.32.9:10009`).
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import mimetypes
import os
from pathlib import Path
import httpx

STATIC_DIR = Path(__file__).resolve().parent / "static"


def build_handler(backend_url: str, static_dir: Path) -> type[BaseHTTPRequestHandler]:
    backend_base = backend_url.rstrip("/")
    client = httpx.Client(timeout=httpx.Timeout(connect=10.0, read=180.0, write=60.0, pool=10.0))

    class Img2DrawFrontendHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            print(f"[Frontend] {self.address_string()} - {format % args}", flush=True)

        def _send_bytes(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _serve_static(self, rel_path: str) -> None:
            clean = rel_path.lstrip("/").split("?")[0]
            if not clean:
                clean = "index.html"
            target = (static_dir / clean).resolve()
            if not str(target).startswith(str(static_dir.resolve())) or not target.is_file():
                self._send_bytes(404, b"Not Found", "text/plain; charset=utf-8")
                return
            mime, _ = mimetypes.guess_type(str(target))
            ctype = mime or "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                ctype += "; charset=utf-8"
            self._send_bytes(200, target.read_bytes(), ctype)

        def _proxy_api(self, method: str) -> None:
            url = f"{backend_base}{self.path}"
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else None
            fwd_headers = {}
            for k in ("Content-Type", "Accept"):
                v = self.headers.get(k)
                if v:
                    fwd_headers[k] = v
            try:
                resp = client.request(method, url, content=body, headers=fwd_headers)
                ctype = resp.headers.get("content-type", "application/json")
                self._send_bytes(resp.status_code, resp.content, ctype)
            except Exception as exc:
                msg = f'{{"error":"Upstream GPU backend unreachable ({backend_base})","detail":"{exc}"}}'.encode("utf-8")
                self._send_bytes(502, msg, "application/json; charset=utf-8")

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/?"):
                self._serve_static("index.html")
            elif self.path.startswith("/static/"):
                self._serve_static(self.path[len("/static/"):])
            elif self.path.startswith("/api/"):
                self._proxy_api("GET")
            else:
                self._send_bytes(404, b"Not Found", "text/plain; charset=utf-8")

        def do_POST(self) -> None:
            if self.path.startswith("/api/"):
                self._proxy_api("POST")
            else:
                self._send_bytes(404, b"Not Found", "text/plain; charset=utf-8")

    return Img2DrawFrontendHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve Img2Draw Web Frontend + API reverse proxy.")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=10009)
    parser.add_argument(
        "--backend-url",
        type=str,
        default=os.environ.get("IMG2DRAW_BACKEND_URL", "http://10.225.32.9:10009"),
        help="Upstream GPU inference backend URL",
    )
    parser.add_argument("--static-dir", type=str, default=str(STATIC_DIR))
    args = parser.parse_args()

    sdir = Path(args.static_dir).resolve()
    handler = build_handler(args.backend_url, sdir)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(
        f"[Img2Draw Frontend] Listening on http://{args.host}:{args.port} "
        f"(static={sdir} -> backend={args.backend_url})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
