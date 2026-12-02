"""Serve the game playground and stream conversation events over loopback."""

import json
import secrets
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from endless_voices import providers
from endless_voices.view_samples import viewer_data, viewer_html

from .session import PlaySession

ASSETS = Path(__file__).parent


def page(data):
    """Embed scene data as literal JSON in the playground document."""
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    return (ASSETS / "index.html").read_text().replace("__SAMPLE_DATA__", payload)


def available_models(config):
    """Discover provider models and configured local models with downloaded weights."""
    models, errors = [], []
    for provider, representative in (("openai", "gpt-6-luna"), ("anthropic", "claude-sonnet-5-5")):
        try:
            key = providers.load_key(Path(".env"), representative)
            models.extend({"id": model, "provider": provider} for model in
                          providers.list_models(provider, key))
        except (ValueError, OSError) as error:
            errors.append(f"{provider}: {error}")
    for name, path in config.get("local_configs", {}).items():
        cfg = json.loads(Path(path).read_text())
        if (Path(config.get("local_python", "data/local/screen-env/bin/python")).is_file()
                and any(p.is_file() for p in Path(cfg["path"]).glob("*.safetensors"))):
            models.append({"id": name, "provider": "local",
                           "max_input_tokens": cfg["max_input_tokens"]})
    return models, errors


def handler(application, token):
    """Bind the HTTP handler to one application's scenes and authentication token."""
    class Handler(BaseHTTPRequestHandler):
        def send(self, status, content, kind="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def local_request(self):
            origin = f"http://127.0.0.1:{self.server.server_port}"
            return (self.headers.get("Host") == origin.removeprefix("http://")
                    and self.headers.get("Origin", origin) == origin)

        def do_GET(self):
            if not self.local_request():
                self.send(403, b'{}')
            elif self.path == "/":
                self.send(200, page(application.data).encode(), "text/html")
            elif self.path == "/samples":
                data = {k: v for k, v in application.data.items() if k != "live"}
                self.send(200, viewer_html(data).encode(), "text/html")
            elif self.path in {"/app.js", "/style.css"}:
                kind = "text/javascript" if self.path.endswith(".js") else "text/css"
                self.send(200, (ASSETS / self.path[1:]).read_bytes(), kind)
            else:
                self.send(404, b'{}')

        def do_POST(self):
            if (self.path != "/continue" or not self.local_request()
                    or self.headers.get("X-Viewer-Token") != token):
                self.send(403, b'{}')
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1024 * 1024:
                    raise ValueError("Invalid request size")
                request = json.loads(self.rfile.read(length))
            except (ValueError, TypeError) as error:
                self.send(400, json.dumps({"error": str(error)}).encode())
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def emit(event):
                self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode())
                self.wfile.flush()

            try:
                result = application.reply(request, emit)
                emit({"type": "done", **result})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as error:
                try:
                    emit({"type": "error", "message": str(error)})
                except (BrokenPipeError, ConnectionResetError):
                    pass

    return Handler


def serve(manifest, split, runs, config, output, budget, port):
    """Serve interactive play with server-owned conversations and provider keys."""
    if budget is not None and budget <= 0:
        raise ValueError("Spending budget must be positive")
    data, datasets = viewer_data(manifest, split, runs)
    token = secrets.token_urlsafe(32)
    models, errors = available_models(config)
    data["live"] = {"token": token, "models": models, "budget_usd": budget, "errors": errors}
    application = PlaySession(data, datasets, config, output, budget)
    try:
        with HTTPServer(("127.0.0.1", port), handler(application, token)) as server:
            print(f"Open http://127.0.0.1:{server.server_port}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        application.stop_worker()
        if application.database is not None:
            application.database.close()
