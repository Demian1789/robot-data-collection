#!/usr/bin/env python3
"""Preview the four UR10 task-3 cameras in a browser, without robot access."""
# ruff: noqa: E402, RUF001

from __future__ import annotations

import argparse
from contextlib import suppress
from datetime import datetime
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
import sys
import threading
import time
from urllib.parse import urlsplit
import webbrowser

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rm65_camera_errors import CameraStreamError
from scripts.rm65_camera_process import SHAPE
from scripts.rm65_camera_process import SLOTS
from scripts.rm65_camera_process import ProcessCameras

DEFAULT_CAMERAS = {
    "third": "243322071744",
    "side_left": "152122078389",
    "side_right": "261222076549",
    "wrist": "013222073886",
}
TITLES = {
    "third": "主第三视角",
    "side_left": "左侧第三视角",
    "side_right": "右侧第三视角",
    "wrist": "UR10 腕部视角",
}


class PreviewCameras(ProcessCameras):
    """Read only the newest ring slot: preview never accumulates an episode."""

    def __init__(self, serials, *, fps=30):
        super().__init__(serials, capture=None, max_bytes=0, fps=fps)
        self.images = {}

    def _drain(self):
        for name, channel in self.channels.items():
            if not channel["lock"].acquire(timeout=0.02):
                raise CameraStreamError(f"{name}: preview frame buffer lock timeout")
            try:
                head = channel["head"].value
                if not head:
                    continue
                slot = (head - 1) % SLOTS
                stamp = channel["stamps"][slot]
                self.latest[name] = stamp
                previous = self.images.get(name)
                if previous is None or previous[0] != head:
                    self.images[name] = (head, stamp, channel["frames"][slot].copy())
                channel["cursor"] = head
            finally:
                channel["lock"].release()


class PreviewState:
    def __init__(self, serials):
        self.serials = dict(serials)
        self.lock = threading.Lock()
        self.frames = {}
        self.error = None
        self.stop_requested = threading.Event()

    def publish(self, images):
        for name, (count, stamp, rgb) in images.items():
            with self.lock:
                if name in self.frames and self.frames[name][0] == count:
                    continue
            buffer = io.BytesIO()
            Image.fromarray(rgb).save(buffer, format="JPEG", quality=80)
            with self.lock:
                self.frames[name] = (count, stamp, buffer.getvalue())

    def status(self, now=None):
        now = time.perf_counter() if now is None else now
        with self.lock:
            views = []
            for name, serial in self.serials.items():
                item = self.frames.get(name)
                age = max(0.0, now - item[1]) if item else None
                views.append(
                    {
                        "name": name,
                        "title": TITLES[name],
                        "serial": serial,
                        "frames": item[0] if item else 0,
                        "age_ms": round(age * 1000, 1) if age is not None else None,
                        "fresh": self.error is None and age is not None and age < 0.5,
                    }
                )
            return {"error": self.error, "views": views, "ready": len(views) == 4 and all(v["fresh"] for v in views)}

    def jpeg(self, name):
        with self.lock:
            item = self.frames.get(name)
            return item[2] if item else None


class CameraSession:
    def __init__(self, cameras):
        self.cameras = cameras

    def __enter__(self):
        try:
            self.cameras.connect()
        except BaseException:
            self.cameras.close()
            raise
        return self.cameras

    def __exit__(self, *exc):
        self.cameras.close()


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>UR10 任务三 · 四路相机</title><style>
*{box-sizing:border-box}body{margin:0;background:#111722;color:#e9eef5;font:16px system-ui,sans-serif}
header{padding:18px 22px}h1{font-size:23px;margin:0 0 8px}p{margin:6px 0;color:#b7c5d5}
button{padding:9px 14px;border:0;border-radius:7px;background:#e9eef5;color:#202b3a;cursor:pointer}
#status{font-weight:650;color:#f3c969}.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px;padding:0 20px 20px}
section{background:#202b3a;border:2px solid #495669;border-radius:10px;overflow:hidden}
section.good{border-color:#46bd90}section.bad{border-color:#eb7777}
.label{padding:10px 12px;display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap}
.detail{font-size:13px;color:#b7c5d5}img{display:block;width:100%;aspect-ratio:4/3;object-fit:contain;background:#070b10}
@media(max-width:750px){.grid{grid-template-columns:1fr}} </style>
<header><h1>UR10 任务三 · 四路相机预览</h1>
<p>请确认三路外部视角和腕部视角。此页面只预览，不录制任务数据。</p>
<p id="status">正在读取四路画面…</p><button id="stop">停止预览并释放相机</button></header><main class="grid" id="grid"></main>
<script>
const roles=[['third','主第三视角'],['side_left','左侧第三视角'],['side_right','右侧第三视角'],['wrist','UR10 腕部视角']];
const grid=document.getElementById('grid');
let stopped=false;
document.getElementById('stop').onclick=async()=>{
 stopped=true;document.getElementById('stop').disabled=true;
 try{const r=await fetch('/api/stop',{method:'POST'});if(!r.ok)throw Error('HTTP '+r.status);
  document.getElementById('status').textContent='已请求停止，正在释放四路相机。';
 }catch(e){document.getElementById('status').textContent='无法发送停止请求，请在启动终端按 Ctrl+C。';}
 document.querySelectorAll('section').forEach(p=>p.className='bad');
};
for(const [name,title] of roles){
 const panel=document.createElement('section');panel.id=name;
 const label=document.createElement('div');label.className='label';
 const heading=document.createElement('strong');heading.textContent=title;
 const detail=document.createElement('span');detail.className='detail';detail.textContent='等待画面';
 label.append(heading,detail);const img=document.createElement('img');img.alt=title;panel.append(label,img);grid.append(panel);
 function next(){if(!stopped)img.src='/frame/'+name+'.jpg?t='+Date.now()}
 img.onload=()=>setTimeout(next,100);img.onerror=()=>setTimeout(next,1000);next();
}
async function status(){
 if(stopped)return;
 try{
  const response=await fetch('/api/status',{cache:'no-store'});if(!response.ok)throw Error('HTTP '+response.status);
  const data=await response.json();
  if(stopped)return;
  document.getElementById('status').textContent=data.error?'相机错误：'+data.error:(data.ready?'4 / 4 路画面正常更新':'画面未就绪或已停止更新，请检查标红视角');
  for(const view of data.views){const panel=document.getElementById(view.name);panel.className=view.fresh?'good':'bad';
   panel.querySelector('.detail').textContent=view.serial+' · '+view.frames+' 帧 · '+(view.age_ms===null?'无图像':view.age_ms+' ms');}
 }catch(e){stopped=true;document.getElementById('status').textContent='预览连接已断开，画面已停止更新。请检查终端。';
  document.querySelectorAll('section').forEach(p=>p.className='bad');}
 if(!stopped)setTimeout(status,500);
}status();
</script></html>"""


def handler_for(state):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):  # noqa: N802
            if urlsplit(self.path).path != "/api/stop":
                self.send_error(404)
                return
            state.stop_requested.set()
            payload = b'{"stopping": true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            with suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(payload)

        def do_GET(self):  # noqa: N802
            path = urlsplit(self.path).path
            if path == "/":
                payload, mime, status = PAGE.encode(), "text/html; charset=utf-8", 200
            elif path == "/api/status":
                payload, mime, status = (
                    json.dumps(state.status(), ensure_ascii=False).encode(),
                    "application/json; charset=utf-8",
                    200,
                )
            elif path.startswith("/frame/") and path.endswith(".jpg"):
                name = path[len("/frame/") : -4]
                payload = state.jpeg(name) if name in state.serials else None
                if payload is None:
                    self.send_error(503 if name in state.serials else 404)
                    return
                mime, status = "image/jpeg", 200
            else:
                self.send_error(404)
                return
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            with suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(payload)

    return Handler


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name, serial in DEFAULT_CAMERAS.items():
        p.add_argument(f"--{name.replace('_', '-')}-serial", default=serial)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8767)
    p.add_argument("--fps", type=int, choices=(15, 30), default=30)
    p.add_argument("--preview-fps", type=float, default=10.0)
    p.add_argument("--open-browser", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="open all four streams, check briefly, then release devices")
    mode.add_argument(
        "--check-config", action="store_true", help="show roles/serials without opening devices or network ports"
    )
    p.add_argument("--check-seconds", type=float, default=5.0)
    p.add_argument("--snapshot-dir", type=Path, help="with --check, save four PNGs and camera_report.json")
    args = p.parse_args(argv)
    serials = {name: str(getattr(args, name + "_serial")).strip() for name in DEFAULT_CAMERAS}
    if any(not serial for serial in serials.values()) or len(set(serials.values())) != 4:
        p.error("four distinct, non-empty camera serials are required")
    if not 1 <= args.port <= 65535 or not 0 < args.preview_fps <= 30 or not 0 < args.check_seconds <= 60:
        p.error("port must be 1..65535, preview-fps 0..30, and check-seconds 0..60 (exclusive of zero)")
    if args.snapshot_dir and not args.check:
        p.error("--snapshot-dir requires --check")
    return args, serials


def check_streams(cameras, state, args):
    cameras.check()
    initial = {name: image[0] for name, image in cameras.images.items()}
    started = time.perf_counter()
    while time.perf_counter() - started < args.check_seconds:
        cameras.check()
        time.sleep(0.02)
    state.publish(cameras.images)
    report = state.status()
    elapsed = time.perf_counter() - started
    report.update(
        checked_at=datetime.now().astimezone().isoformat(),
        width=SHAPE[1],
        height=SHAPE[0],
        requested_fps=args.fps,
        checked_seconds=round(elapsed, 3),
    )
    for view in report["views"]:
        view["observed_fps"] = round((view["frames"] - initial[view["name"]]) / elapsed, 2)
        if view["frames"] <= initial[view["name"]]:
            raise CameraStreamError(f"{view['name']}: frame counter did not advance")
    if not report["ready"]:
        raise CameraStreamError("not all four cameras are producing fresh frames")
    if args.snapshot_dir:
        target = args.snapshot_dir.resolve()
        target.mkdir(parents=True, exist_ok=True)
        for name, (_, _, rgb) in cameras.images.items():
            Image.fromarray(rgb).save(target / (name + ".png"))
        (target / "camera_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(f"四路截图和检查结果：{target}", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main(argv=None):
    args, serials = parse_args(argv)
    print("任务三四路相机：" + json.dumps(serials, ensure_ascii=False), flush=True)
    if args.check_config:
        print("配置有效；此模式未连接设备。", flush=True)
        return 0
    cameras, state = PreviewCameras(serials, fps=args.fps), PreviewState(serials)
    server = None
    stop = threading.Event()
    worker = None
    try:
        if not args.check:
            server = ThreadingHTTPServer((args.host, args.port), handler_for(state))
            server.timeout = 0.2
        with CameraSession(cameras):
            if args.check:
                check_streams(cameras, state, args)
                return 0
            state.publish(cameras.images)

            def update():
                try:
                    while not stop.is_set():
                        cameras.check()
                        state.publish(cameras.images)
                        stop.wait(1.0 / args.preview_fps)
                except Exception as exc:
                    with state.lock:
                        state.error = str(exc)
                    stop.set()

            worker = threading.Thread(target=update, name="four-camera-preview", daemon=True)
            worker.start()
            url = f"http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}/"
            print(f"四路相机已打开：{url}\n按 Ctrl+C 退出并释放全部相机。", flush=True)
            try:
                if args.open_browser:
                    try:
                        opened = webbrowser.open(url, new=2)
                        if not opened:
                            print(f"请手动在桌面浏览器打开：{url}", flush=True)
                    except Exception as exc:
                        print(f"浏览器未自动打开（{exc}），请手动打开：{url}", flush=True)
                while not stop.is_set() and not state.stop_requested.is_set():
                    server.handle_request()
            finally:
                stop.set()
                worker.join(2)
            if state.error:
                raise CameraStreamError(state.error)
        print("四路相机已释放。", flush=True)
    except KeyboardInterrupt:
        print("\n预览已停止。", flush=True)
    except Exception as exc:
        print(f"相机预览失败：{exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        stop.set()
        if worker is not None:
            worker.join(2)
        if server is not None:
            server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
