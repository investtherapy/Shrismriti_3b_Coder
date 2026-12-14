#!/usr/bin/env python3
"""ShriSmriti real interface — local chat server for the 3B Coder model (stdlib only).

The real interface for the ShriSmriti 3B coding expert. A small local
web server: open http://localhost:8000 in the browser, type plain words,
get finished work.
http://localhost:8000 in a browser, type plain words, and the REAL
agent loop runs the REAL 3B Coder model (llama.cpp) and returns the
result. This is NOT the mockup preview — every answer comes from the
model + loop. Same design and features as the 1B interface
(phase-5/app_server.py + index.html); only the model wiring and the
model-specific values changed.

Run (from the folder where the GGUF, llama-cli, Shrismriti_agent_loop.py,
Shrismriti_run_agent.py, retriever.py, prompt_filter.py,
retriever_index.json and ShriSmriti-Library/ already are — on the phone that
is the ShriSmriti-v4 folder, on the laptop the ShriSmriti-v4 folder):
    python Shrismriti_interface_server.py
Then open http://localhost:8000 in a browser.

Options:
    --port 8000            Port to listen on (default 8000).
    --model ShriSmriti-3B-Coder-Lite-Q4_K_M.gguf
    --index retriever_index.json
    --library ShriSmriti-Library
    --memory memory
    --llama-cli llama-cli   ("llama-cli" on the phone; "llama-cli.exe"
                             on the laptop)
    --context 3072         llama-cli context (default 3072 — the bakery
                             page needs ~2200 tokens: ~700 prompt +
                             1500 generation; 2048 is too small).
    --max-tokens 1500      Default tokens per generation (a full page
                             needs ~1500; 300 cuts it off).
    --max-fix-rounds 0     Default fix rounds (0 = one generation only).

How it works:
- GET / serves index.html (the chat UI, same folder).
- GET /output.<ext> serves a saved generated file (so the user can
  open the page the AI built and see it render in the browser).
- POST /api/chat {"request": "...", "max_tokens": 1500,
  "max_fix_rounds": 2} runs Shrismriti_agent_loop.run() with the llama-cli
  generator and returns {"code", "steps", "tests", "snippets_used",
  "rounds", "identity", "wall_time", "output_file"} as JSON. Identity
  questions are answered directly by the loop (no model call,
  instant). Code requests take minutes (~2.7 tok/s on the phone,
  ~1.5 tok/s on the laptop) — the browser shows a progress indicator
  while it works; the HTTP request blocks until the loop finishes
  (or the browser gives up — use a long fetch timeout in the UI, or
  just wait; the server keeps working).
- Generated code is saved to output.html / output.css / output.js /
  output.py (by detected kind) in the server folder, so it can be
  opened in the browser. The filename is returned as "output_file".

Security: this binds to localhost only (127.0.0.1). It is a local
prototype, not a public server. Do not expose it to the internet.
"""

import argparse
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import Shrismriti_agent_loop as agent_loop  # noqa: E402
import Shrismriti_run_agent as runner  # noqa: E402
from retriever import load_index  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = "ShriSmriti-3B-Coder-Lite-Q4_K_M.gguf"
DEFAULT_INDEX = "retriever_index.json"
DEFAULT_LIBRARY = "ShriSmriti-Library"
DEFAULT_MEMORY = "memory"
DEFAULT_LLAMA_CLI = "llama-completion.exe" if os.name == "nt" else "llama-completion"
DEFAULT_CONTEXT = 3072
DEFAULT_MAX_TOKENS = 1500
DEFAULT_TEMPERATURE = 0.2

# Filenames for saved generated code, by detected kind.
OUTPUT_BY_KIND = {
    "html": "output.html",
    "css": "output.css",
    "js": "output.js",
    "python": "output.py",
}


class ServerState:
    """Loaded once at startup: index, generator."""

    def __init__(self, args):
        self.args = args
        self.model_path = os.path.join(HERE, args.model)
        self.index_path = os.path.join(HERE, args.index)
        self.library_dir = os.path.join(HERE, args.library)
        self.memory_dir = os.path.join(HERE, args.memory)
        os.makedirs(self.memory_dir, exist_ok=True)

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"model not found: {self.model_path}")
        print(f"Model: {args.model} "
              f"({os.path.getsize(self.model_path) / 1e9:.2f} GB)", flush=True)
        print(f"llama-cli: {args.llama_cli} "
              f"(context: {args.context})", flush=True)

        print("Loading retriever index...", flush=True)
        self.index = load_index(self.index_path)
        n_files = len(self.index.get("files", []))
        print(f"Loaded index: {n_files} files "
              f"from {args.index}", flush=True)

        self.generator = runner.make_generator(
            self.model_path, max_tokens=args.max_tokens,
            temperature=DEFAULT_TEMPERATURE, context=args.context,
            llama_cli=args.llama_cli)
        print("Ready.", flush=True)


STATE = None  # Set in main() before the server starts.


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # Quieter logs.
        sys.stderr.write("[%s] %s\n" % (self.address_string(), fmt % args))

    def _send_json(self, obj, status=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path, content_type):
        try:
            with open(path, "rb") as f:
                body = f.read()
        except FileNotFoundError:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        if path in ("/", "/index.html"):
            self._send_file(os.path.join(HERE, "index.html"), "text/html")
            return
        # Saved generated files (output.html / output.css / ...).
        name = path.lstrip("/")
        if name.startswith("output.") and "/" not in name:
            ext = name.rsplit(".", 1)[-1].lower()
            ctype = {"html": "text/html", "css": "text/css",
                     "js": "text/javascript", "py": "text/plain",
                     "txt": "text/plain"}.get(ext, "text/plain")
            self._send_file(os.path.join(HERE, name), ctype)
            return
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/api/chat":
            self._send_json({"error": "unknown endpoint"}, status=404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception as e:
            self._send_json({"error": f"bad request: {e}"}, status=400)
            return
        request = (payload.get("request") or "").strip()
        if not request:
            self._send_json({"error": "empty request"}, status=400)
            return
        max_tokens = int(payload.get("max_tokens")
                         or STATE.args.max_tokens)
        max_fix_rounds = int(payload.get("max_fix_rounds")
                             if payload.get("max_fix_rounds") is not None
                             else STATE.args.max_fix_rounds)
        print(f"Request: {request!r} (max_tokens={max_tokens}, "
              f"max_fix_rounds={max_fix_rounds})", flush=True)
        t0 = time.time()
        try:
            # Rebuild the generator with this request's token budget
            # (the loop's prompt budget depends on max_tokens).
            gen = runner.make_generator(
                STATE.model_path, max_tokens=max_tokens,
                temperature=DEFAULT_TEMPERATURE,
                context=STATE.args.context,
                llama_cli=STATE.args.llama_cli)
            res = agent_loop.run(
                request, None, None, STATE.index,
                STATE.library_dir, STATE.memory_dir,
                max_fix_rounds=max_fix_rounds, generator=gen)
        except Exception as e:
            print(f"Error: {e}", flush=True)
            self._send_json({"error": str(e)}, status=500)
            return
        wall = time.time() - t0
        # Save generated code (not for identity answers) so the user
        # can open it in the browser.
        output_file = None
        if not res.get("identity"):
            kind = None
            if res.get("tests"):
                kind = res["tests"][0].get("kind")
            fname = OUTPUT_BY_KIND.get(kind)
            if fname and res.get("code"):
                out_path = os.path.join(HERE, fname)
                with open(out_path, "w", encoding="utf-8") as f:
                    f.write(res["code"])
                output_file = fname
                print(f"Code saved to {fname}", flush=True)
        # Record the run in self-memory (the loop already does this
        # for non-identity runs via save_run_memory inside run() only
        # when called through Shrismriti_run_agent; here we record it
        # explicitly so the memory file still grows).
        try:
            agent_loop.save_run_memory(
                STATE.memory_dir, request, res, engine="llama.cpp")
        except Exception:
            pass
        self._send_json({
            "code": res.get("code", ""),
            "steps": res.get("steps", []),
            "tests": res.get("tests", []),
            "snippets_used": res.get("snippets_used", []),
            "rounds": res.get("rounds", 0),
            "identity": bool(res.get("identity")),
            "wall_time": round(wall, 1),
            "output_file": output_file,
        })


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="ShriSmriti real interface — local chat server "
                    "(3B coding expert).")
    ap.add_argument("--port", type=int, default=8000,
                    help="Port to listen on (default: 8000).")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="GGUF model file (default: %(default)s).")
    ap.add_argument("--index", default=DEFAULT_INDEX,
                    help="Retriever index (default: %(default)s).")
    ap.add_argument("--library", default=DEFAULT_LIBRARY,
                    help="Library folder (default: %(default)s).")
    ap.add_argument("--memory", default=DEFAULT_MEMORY,
                    help="Self-memory folder (default: %(default)s).")
    ap.add_argument("--llama-cli", default=DEFAULT_LLAMA_CLI,
                    help="llama-cli binary (default: %(default)s).")
    ap.add_argument("--context", type=int, default=DEFAULT_CONTEXT,
                    help="llama-cli context (default: %(default)s).")
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
                    help="Default tokens per generation "
                         "(default: %(default)s).")
    ap.add_argument("--max-fix-rounds", type=int, default=2,
                    help="Default fix rounds (default: 0).")
    args = ap.parse_args(argv)

    global STATE
    STATE = ServerState(args)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"\nShriSmriti is running at http://localhost:{args.port}",
          flush=True)
    print("Open that address in your browser. "
          "Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.", flush=True)
        server.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
