#!/usr/bin/env python
"""Local web page that shows the joint-limit and pose-predictor training live (no bpy).

    .venv/bin/python tools/training_dashboard.py --limits <bundle dir> --predictor <out dir> [--port 8766]

Serves tools/training_dashboard.html and the trainers' `training_live.json` snapshots
(written atomically by tools/train_joint_limits.py and tools/train_pose_predictor.py).
Read-only; nothing is written. Open http://localhost:8766 while a training runs.
"""

import argparse
import http.server
import json
import os
from pathlib import Path

PAGE = Path(__file__).with_name("training_dashboard.html")
LIVE_FILE = "training_live.json"


def make_handler(runs):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/live.json"):
                payload = {}
                for name, directory in runs.items():
                    path = os.path.join(directory, LIVE_FILE)
                    if os.path.exists(path):
                        try:
                            with open(path, "r", encoding="utf-8") as handle:
                                payload[name] = json.load(handle)
                        except (OSError, ValueError):
                            payload[name] = {"stage": "unreadable"}
                    else:
                        payload[name] = {"stage": "waiting", "directory": directory}
                return self._send(200, json.dumps(payload).encode("utf-8"), "application/json")
            if self.path.split("?")[0] in ("/", "/index.html"):
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            self._send(404, b"not found", "text/plain")

        def _send(self, status, body, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limits", help="joint-limit bundle directory being trained")
    parser.add_argument("--predictor", help="pose predictor output directory")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args(argv)
    runs = {name: path for name, path in (("limits", args.limits), ("predictor", args.predictor)) if path}
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(runs))
    print(f"training dashboard: http://localhost:{args.port}  {runs}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
