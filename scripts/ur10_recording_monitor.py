from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
import html
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
import json
import logging
import threading
import time
from typing import Any


@dataclass(frozen=True)
class RecordingStatus:
    phase: str = "starting"
    dataset_root: str = ""
    current_episode: int | None = None
    current_task: str = ""
    saved_episodes_total: int = 0
    saved_episodes_this_run: int = 0
    pending_saves: int = 0
    teleop_only: bool = False
    target_new_episodes: int | None = None
    target_total_episodes: int | None = None
    episode_elapsed_s: float = 0.0
    episode_limit_s: float | None = None
    camera_counts: dict[str, int] | None = None
    action_count: int = 0
    last_alignment: dict[str, int] | None = None
    last_message: str = ""
    updated_at_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["camera_counts"] = dict(self.camera_counts or {})
        data["last_alignment"] = dict(self.last_alignment or {})
        return data


def format_status_line(status: RecordingStatus) -> str:
    if status.teleop_only:
        return f"[monitor] phase={status.phase} mode=teleop msg={status.last_message}"
    episode = "-" if status.current_episode is None else str(status.current_episode)
    if status.target_total_episodes is not None:
        target = str(status.target_total_episodes)
        saved = f"{status.saved_episodes_total}/{target}"
        remaining = str(max(status.target_total_episodes - status.saved_episodes_total, 0))
    else:
        target = "-" if status.target_new_episodes is None else str(status.target_new_episodes)
        saved = f"{status.saved_episodes_total}+{status.saved_episodes_this_run}/{target}"
        remaining = (
            "-"
            if status.target_new_episodes is None
            else str(max(status.target_new_episodes - status.saved_episodes_this_run, 0))
        )
    limit = "-" if status.episode_limit_s is None else f"{status.episode_limit_s:.1f}"
    cameras = " ".join(f"{name}={count}" for name, count in sorted((status.camera_counts or {}).items()))
    alignment = ""
    if status.last_alignment:
        alignment = (
            " align="
            f"{status.last_alignment.get('accepted', 0)}/{status.last_alignment.get('master_considered', 0)}"
            f" cam_drop={status.last_alignment.get('dropped_camera_lag', 0)}"
            f" act_drop={status.last_alignment.get('dropped_action_lag', 0)}"
        )
    message = f" msg={status.last_message}" if status.last_message else ""
    camera_text = f" {cameras}" if cameras else ""
    if status.pending_saves:
        camera_text += f" pending_saves={status.pending_saves}"
    task = f" task={status.current_task}" if status.current_task else ""
    return (
        "[monitor] "
        f"phase={status.phase} episode={episode} "
        f"{task} "
        f"saved={saved} remaining={remaining} "
        f"elapsed={status.episode_elapsed_s:.1f}/{limit}s "
        f"actions={status.action_count}{camera_text}{alignment}{message}"
    )


def render_status_html(status: RecordingStatus) -> str:
    status_json = json.dumps(status.to_dict(), sort_keys=True)
    escaped_json = html.escape(status_json)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>UR10 Recording Monitor</title>
  <style>
    body {{ margin: 0; font-family: system-ui, sans-serif; background: #101418; color: #f4f7fb; }}
    main {{ max-width: 960px; margin: 0 auto; padding: 24px; }}
    h1 {{ font-size: 24px; margin: 0 0 18px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }}
    .panel {{ background: #18212b; border: 1px solid #2b3948; border-radius: 8px; padding: 14px; }}
    .label {{ color: #8da2b7; font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }}
    .value {{ font-size: 28px; font-weight: 700; margin-top: 4px; }}
    .task-panel {{ grid-column: 1 / -1; }}
    .task-value {{ font-size: 20px; font-weight: 600; line-height: 1.35; margin-top: 4px; }}
    pre {{ white-space: pre-wrap; background: #0c1116; border: 1px solid #2b3948; border-radius: 8px; padding: 14px; }}
  </style>
</head>
<body>
  <main>
    <h1>UR10 Recording Monitor</h1>
    <div class="grid">
      <div class="panel"><div class="label">Phase</div><div class="value" id="phase">-</div></div>
      <div class="panel"><div class="label">Current Episode</div><div class="value" id="episode">-</div></div>
      <div class="panel task-panel"><div class="label">Current Task</div><div class="task-value" id="task">-</div></div>
      <div class="panel"><div class="label">Saved</div><div class="value" id="saved">-</div></div>
      <div class="panel"><div class="label">Remaining</div><div class="value" id="remaining">-</div></div>
      <div class="panel"><div class="label">Elapsed</div><div class="value" id="elapsed">-</div></div>
      <div class="panel"><div class="label">Actions</div><div class="value" id="actions">-</div></div>
      <div class="panel"><div class="label">Cameras</div><div class="value" id="cameras">-</div></div>
    </div>
    <pre id="raw">{escaped_json}</pre>
    <script id="initial-status" type="application/json">{status_json}</script>
  </main>
  <script>
    async function refresh() {{
      const response = await fetch('/status.json', {{cache: 'no-store'}});
      const data = await response.json();
      document.getElementById('phase').textContent = data.phase || '-';
      document.getElementById('episode').textContent = data.current_episode ?? '-';
      document.getElementById('task').textContent = data.current_task || '-';
      const totalTarget = data.target_total_episodes;
      document.getElementById('saved').textContent = totalTarget == null
        ? `${{data.saved_episodes_total}}+${{data.saved_episodes_this_run}}/${{data.target_new_episodes ?? '-'}}`
        : `${{data.saved_episodes_total}}/${{totalTarget}}`;
      document.getElementById('remaining').textContent = totalTarget == null
        ? (data.target_new_episodes == null ? '-' : Math.max(data.target_new_episodes - data.saved_episodes_this_run, 0))
        : Math.max(totalTarget - data.saved_episodes_total, 0);
      document.getElementById('elapsed').textContent =
        `${{Number(data.episode_elapsed_s || 0).toFixed(1)}}/${{data.episode_limit_s ?? '-'}}s`;
      document.getElementById('actions').textContent = data.action_count ?? 0;
      document.getElementById('cameras').textContent =
        Object.entries(data.camera_counts || {{}}).map(([k, v]) => `${{k}}=${{v}}`).join(' ') || '-';
      document.getElementById('raw').textContent = JSON.stringify(data, null, 2);
    }}
    setInterval(refresh, 1000);
    refresh();
  </script>
</body>
</html>"""


class RecordingMonitor:
    def __init__(
        self,
        *,
        enabled: bool = True,
        host: str = "127.0.0.1",
        port: int = 8765,
        terminal: bool = True,
        interval_s: float = 1.0,
    ) -> None:
        self.enabled = enabled
        self.host = host
        self.port = port
        self.terminal = terminal
        self.interval_s = interval_s
        self._lock = threading.Lock()
        self._status = RecordingStatus(updated_at_s=time.time())
        self._stop_event = threading.Event()
        self._terminal_thread: threading.Thread | None = None
        self._server_thread: threading.Thread | None = None
        self._server: ThreadingHTTPServer | None = None

    def update(self, **kwargs: Any) -> None:
        with self._lock:
            data = self._status.to_dict()
            data.update(kwargs)
            data["updated_at_s"] = time.time()
            self._status = RecordingStatus(**data)

    def update_capture_counts(self, *, camera_counts: dict[str, int], action_count: int) -> None:
        self.update(camera_counts=dict(camera_counts), action_count=int(action_count))

    def snapshot(self) -> RecordingStatus:
        with self._lock:
            return self._status

    def start(self) -> None:
        if not self.enabled:
            return
        self._stop_event.clear()
        if self.terminal and self._terminal_thread is None:
            self._terminal_thread = threading.Thread(
                target=self._terminal_loop, name="recording-monitor-terminal", daemon=True
            )
            self._terminal_thread.start()
        self._start_http_server()

    def stop(self) -> None:
        self._stop_event.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._terminal_thread is not None:
            self._terminal_thread.join(timeout=2.0)
            self._terminal_thread = None
        if self._server_thread is not None:
            self._server_thread.join(timeout=2.0)
            self._server_thread = None

    def _terminal_loop(self) -> None:
        while not self._stop_event.is_set():
            print(format_status_line(self.snapshot()), flush=True)
            self._stop_event.wait(self.interval_s)

    def _start_http_server(self) -> None:
        monitor = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler requires this method name.
                if self.path == "/status.json":
                    body = json.dumps(monitor.snapshot().to_dict(), indent=2).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                body = render_status_html(monitor.snapshot()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        try:
            self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        except OSError as exc:
            logging.warning("Recording monitor web server disabled: %s", exc)
            return

        url_host = "127.0.0.1" if self.host in {"", "0.0.0.0"} else self.host
        logging.info("Recording monitor: http://%s:%s", url_host, self.port)
        print(f"[monitor] web=http://{url_host}:{self.port}", flush=True)
        self._server_thread = threading.Thread(
            target=self._server.serve_forever,
            name="recording-monitor-http",
            daemon=True,
        )
        self._server_thread.start()


def build_monitor_from_config(config: dict[str, Any] | None) -> RecordingMonitor:
    config = dict(config or {})
    return RecordingMonitor(
        enabled=bool(config.get("enabled", True)),
        host=str(config.get("host", "127.0.0.1")),
        port=int(config.get("port", 8765)),
        terminal=bool(config.get("terminal", True)),
    )
