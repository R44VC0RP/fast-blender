#!/usr/bin/env python3
"""
Zero-dependency stdlib CLI client (and importable helper) for blender_daemon.py.

Compatible with macOS /usr/bin/python3 (3.9+) and Blender's bundled Python (3.13+).

Subcommands:
  start         Launch a detached headless Blender daemon and wait for ping
  ping          Check daemon liveness and basic info
  status        Show loaded scene, device, memory (RSS), and render counters
  load          Load a .blend file and reapply Cycles device + persistent data
  warm          Run a tiny throwaway render to pre-warm PSOs, BVH, textures, OIDN
  render        Render a frame while streaming live per-sample progress events
  retone        Zero-render color-management re-save from cached linear float EXR
  set-camera    Switch active camera and/or set location, rotation, look-at, lens
  set-exposure  Update scene.view_settings (exposure, gamma, look, view_transform)
  set-frame     Move the scene to a frame/subframe (scene.frame_set)
  set-render    Update persistent render knobs (samples, res, denoise, border)
  exec          Execute Python snippet inside the daemon (exec_py)
  stop          Cleanly shut down the daemon and unlink its socket
  bench-seq     Compare N cold Blender CLI renders vs N warm daemon iterative tweaks
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
DEFAULT_DAEMON_SCRIPT = SCRIPT_DIR / "blender_daemon.py"
DEFAULT_SOCKET = os.environ.get("BLENDER_DAEMON_SOCKET", "/tmp/blender-daemon.sock")
DEFAULT_LOG = os.environ.get("BLENDER_DAEMON_LOG", "/tmp/blender-daemon.log")
DEFAULT_BLENDER = os.environ.get(
    "BLENDER_BIN",
    str(SCRIPT_DIR.parent / "build/custom/bin/Blender.app/Contents/MacOS/Blender"),
)
VALID_DEVICES = ("METAL", "METAL+CPU", "CPU")
VALID_METALRT = ("AUTO", "ON", "OFF")
VALID_FORMATS = ("PNG", "OPEN_EXR", "JPEG", "WEBP")


class DaemonError(RuntimeError):
    """Raised when the daemon returns ok=false or cannot be reached."""

    def __init__(self, message: str, remote_traceback: str = "", response: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.remote_traceback = remote_traceback
        self.response = response or {}


def _check_socket_path_length(sock_path: str) -> None:
    limit = 104 if sys.platform == "darwin" else 108
    raw = os.fsencode(sock_path)
    if len(raw) >= limit:
        raise ValueError(
            f"Unix socket path too long ({len(raw)} bytes >= {limit} limit on {sys.platform}): {sock_path}"
        )


def _human_bytes(num_bytes: Optional[int]) -> str:
    if num_bytes is None:
        return "-"
    val = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(val) < 1024.0 or unit == "GiB":
            return f"{int(val)} B" if unit == "B" else f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{num_bytes} B"


def _fmt_s(val: Optional[float], decimals: int = 3) -> str:
    if val is None or not math.isfinite(float(val)):
        return "-"
    return f"{float(val):.{decimals}f}s"


def _tail_file(path: pathlib.Path, max_lines: int = 40) -> str:
    if not path.is_file():
        return ""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max_lines:])
    except OSError:
        return ""


def _find_running_blender_processes(exclude_pids: Sequence[int] = ()) -> List[Dict[str, str]]:
    """Detect active Blender executables to guard against accidental GPU contention."""
    skip = set(exclude_pids) | {os.getpid(), os.getppid()}
    found: List[Dict[str, str]] = []
    try:
        out = subprocess.check_output(
            ["ps", "-axo", "pid=,stat=,pcpu=,pmem=,comm=,args="],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
        )
    except Exception:
        return found
    for line in out.splitlines():
        parts = line.strip().split(None, 5)
        if len(parts) < 5:
            continue
        pid_s, stat_s, pcpu, pmem, comm = parts[:5]
        args_s = parts[5] if len(parts) > 5 else comm
        try:
            pid = int(pid_s)
        except ValueError:
            continue
        if pid in skip:
            continue
        base_comm = os.path.basename(comm).lower()
        first_tok = args_s.split()[0] if args_s.split() else ""
        first_base = os.path.basename(first_tok).lower()
        if base_comm in ("blender", "blender-bin") or first_base in ("blender", "blender-bin"):
            found.append({
                "pid": pid_s,
                "stat": stat_s,
                "cpu_pct": pcpu,
                "mem_pct": pmem,
                "cmd": args_s[:140],
            })
    return found


# ---------------------------------------------------------------------------
# Importable JSON-RPC Unix socket client
# ---------------------------------------------------------------------------

class BlenderDaemonClient:
    """Thin newline-delimited JSON-RPC client for blender_daemon.py."""

    def __init__(self, socket_path: str = DEFAULT_SOCKET, timeout: float = 600.0) -> None:
        self.socket_path = os.path.abspath(os.path.expanduser(socket_path))
        self.timeout = float(timeout)
        self._next_id = 1

    def call(
        self,
        method: str,
        params: Optional[Dict[str, Any]] = None,
        *,
        timeout: Optional[float] = None,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
        raise_on_error: bool = True,
    ) -> Dict[str, Any]:
        _check_socket_path_length(self.socket_path)
        req_id = self._next_id
        self._next_id += 1
        payload: Dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params or {},
        }
        wire = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout if timeout is None else float(timeout))
        try:
            try:
                sock.connect(self.socket_path)
            except OSError as exc:
                raise DaemonError(f"Failed to connect to daemon socket {self.socket_path}: {exc}") from exc

            sock.sendall(wire)
            buf = bytearray()
            while True:
                chunk = sock.recv(65536)
                if not chunk:
                    raise DaemonError(
                        f"Daemon closed connection before sending response for {method!r}"
                    )
                buf.extend(chunk)
                while True:
                    nl = buf.find(b"\n")
                    if nl < 0:
                        break
                    raw_line = bytes(buf[:nl]).decode("utf-8", errors="replace").strip()
                    del buf[: nl + 1]
                    if not raw_line:
                        continue
                    try:
                        msg = json.loads(raw_line)
                    except json.JSONDecodeError as exc:
                        raise DaemonError(f"Invalid JSON from daemon: {exc}: {raw_line[:200]}") from exc
                    if not isinstance(msg, dict):
                        raise DaemonError(f"Unexpected non-object message from daemon: {msg!r}")

                    if "event" in msg and "ok" not in msg:
                        if on_event is not None:
                            on_event(msg)
                        continue

                    if raise_on_error and not msg.get("ok", False):
                        raise DaemonError(
                            str(msg.get("error", "Unknown daemon error")),
                            remote_traceback=str(msg.get("traceback", "")),
                            response=msg,
                        )
                    return msg
        finally:
            try:
                sock.close()
            except OSError:
                pass


def _default_progress_printer(json_events: bool = False) -> Callable[[Dict[str, Any]], None]:
    def _on_event(ev: Dict[str, Any]) -> None:
        if json_events:
            print(json.dumps(ev, separators=(",", ":")), file=sys.stderr, flush=True)
            return
        name = ev.get("event", "")
        elapsed = ev.get("elapsed_s")
        prefix = f"[{elapsed:6.2f}s]" if isinstance(elapsed, (int, float)) else "[  --  ]"
        tag = f" ({ev['tag']})" if ev.get("tag") else ""
        if name == "progress":
            sample = ev.get("sample")
            total = ev.get("total_samples")
            rem = ev.get("remaining")
            if sample is not None and total is not None:
                rem_part = f" rem={rem}" if rem else ""
                print(f"{prefix}{tag} sample {sample}/{total}{rem_part} | {ev.get('stats', '')}", file=sys.stderr, flush=True)
            else:
                print(f"{prefix}{tag} {ev.get('stats', '')}", file=sys.stderr, flush=True)
        elif name in ("render.init", "render.complete", "render.cancel"):
            print(f"{prefix}{tag} {name}", file=sys.stderr, flush=True)
    return _on_event


def _parse_border(text: str, crop: Optional[bool] = None) -> Dict[str, Any]:
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 4:
        raise ValueError("border must be 4 comma-separated floats: min_x,min_y,max_x,max_y")
    min_x, min_y, max_x, max_y = (float(p) for p in parts)
    d: Dict[str, Any] = {
        "min_x": min_x,
        "min_y": min_y,
        "max_x": max_x,
        "max_y": max_y,
    }
    if crop is not None:
        d["crop"] = bool(crop)
    return d


def _parse_resolutions(text: str) -> List[Any]:
    items: List[Any] = []
    for raw in text.split(","):
        tok = raw.strip().lower()
        if not tok:
            continue
        if "x" in tok:
            w_s, h_s = tok.split("x", 1)
            items.append([int(w_s), int(h_s)])
        elif tok.endswith("%"):
            items.append(int(tok[:-1]))
        else:
            items.append(int(tok))
    if not items:
        raise ValueError("resolutions list is empty")
    return items


def _launch_daemon_process(
    *,
    blender_bin: str,
    daemon_script: pathlib.Path,
    socket_path: str,
    log_path: str,
    blend: Optional[str] = None,
    device: str = "METAL",
    metalrt: Optional[str] = None,
    warm_up: bool = True,
    allow_exec: bool = True,
    stdout_events: bool = False,
    progress_interval: Optional[float] = None,
    cache_dir: Optional[str] = None,
    wait_s: float = 60.0,
) -> Tuple[int, Dict[str, Any], float]:
    """Spawn a detached Blender daemon and wait until ping succeeds."""
    _check_socket_path_length(socket_path)
    blender_p = pathlib.Path(os.path.abspath(os.path.expanduser(blender_bin)))
    if not blender_p.is_file():
        raise FileNotFoundError(f"Blender binary not found: {blender_p}")
    if not daemon_script.is_file():
        raise FileNotFoundError(f"Daemon script not found: {daemon_script}")

    # Quick check if a live daemon is already responding on this socket
    probe_client = BlenderDaemonClient(socket_path=socket_path, timeout=1.0)
    try:
        info = probe_client.call("ping", timeout=1.0)
        raise DaemonError(
            f"A daemon is already running on {socket_path} (pid={info.get('pid')}, blend={info.get('loaded_blend')})"
        )
    except DaemonError as exc:
        if "already running" in str(exc):
            raise

    cmd: List[str] = [
        str(blender_p),
        "--background",
        "--factory-startup",
        "--python",
        str(daemon_script),
        "--",
        "--socket",
        socket_path,
        "--device",
        device.upper(),
    ]
    if blend:
        blend_abs = os.path.abspath(os.path.expanduser(blend))
        if not os.path.isfile(blend_abs):
            raise FileNotFoundError(f".blend file not found: {blend_abs}")
        cmd.extend(["--blend", blend_abs])
    if metalrt:
        cmd.extend(["--metalrt", metalrt.upper()])
    if warm_up:
        cmd.append("--warm-up")
    if not allow_exec:
        cmd.append("--no-exec")
    if stdout_events:
        cmd.append("--stdout-events")
    if progress_interval is not None:
        cmd.extend(["--progress-interval", str(progress_interval)])
    if cache_dir:
        cmd.extend(["--cache-dir", os.path.abspath(os.path.expanduser(cache_dir))])

    log_p = pathlib.Path(os.path.abspath(os.path.expanduser(log_path)))
    log_p.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    with log_p.open("wb") as log_fh:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )

    deadline = t0 + max(1.0, float(wait_s))
    last_err = ""
    while time.perf_counter() < deadline:
        rc = proc.poll()
        if rc is not None:
            tail = _tail_file(log_p, 40)
            raise DaemonError(
                f"Blender daemon exited prematurely with code {rc} (log: {log_p})"
                + (f"\n--- log tail ---\n{tail}" if tail else "")
            )
        if os.path.exists(socket_path):
            try:
                ping_resp = probe_client.call("ping", timeout=2.0)
                return proc.pid, ping_resp, time.perf_counter() - t0
            except DaemonError as exc:
                last_err = str(exc)
        time.sleep(0.1)

    # Timed out: terminate the spawned process cleanly
    try:
        proc.terminate()
    except OSError:
        pass
    tail = _tail_file(log_p, 40)
    raise DaemonError(
        f"Timed out after {wait_s:.1f}s waiting for daemon on {socket_path} (last error: {last_err}; log: {log_p})"
        + (f"\n--- log tail ---\n{tail}" if tail else "")
    )


def _emit_json(obj: Any) -> None:
    print(json.dumps(obj, indent=2))


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------

def handle_start(args: argparse.Namespace) -> int:
    pid, ping_resp, start_s = _launch_daemon_process(
        blender_bin=args.blender,
        daemon_script=pathlib.Path(args.daemon_script),
        socket_path=args.socket,
        log_path=args.log,
        blend=args.blend,
        device=args.device,
        metalrt=args.metalrt,
        warm_up=args.warm_up,
        allow_exec=args.allow_exec,
        stdout_events=args.stdout_events,
        progress_interval=args.progress_interval,
        cache_dir=args.cache_dir,
        wait_s=args.wait,
    )

    warm_resp = None
    if args.warm:
        client = BlenderDaemonClient(socket_path=args.socket, timeout=args.timeout)
        on_ev = None if args.quiet else _default_progress_printer(args.json_events)
        warm_resp = client.call("warm", {}, on_event=on_ev)

    out: Dict[str, Any] = {
        "ok": True,
        "pid": pid,
        "socket": os.path.abspath(os.path.expanduser(args.socket)),
        "log": os.path.abspath(os.path.expanduser(args.log)),
        "start_s": round(start_s, 4),
        "ping": ping_resp,
    }
    if warm_resp is not None:
        out["warm"] = warm_resp

    if args.json:
        _emit_json(out)
    else:
        print(
            f"started pid={pid} in {start_s:.2f}s | socket={out['socket']} "
            f"| device={ping_resp.get('device')} | blend={ping_resp.get('loaded_blend') or '<default>'} "
            f"| log={out['log']}"
        )
        if warm_resp is not None:
            print(f"warmed in {warm_resp.get('warm_s', 0.0):.3f}s | rss={warm_resp.get('rss_mib')} MiB")
    return 0


def handle_ping(args: argparse.Namespace) -> int:
    client = BlenderDaemonClient(args.socket, timeout=min(args.timeout, 30.0))
    resp = client.call("ping")
    if args.json:
        _emit_json(resp)
    else:
        print(
            f"ok pid={resp.get('pid')} | blender={resp.get('blender_version')} "
            f"| device={resp.get('device')} | blend={resp.get('loaded_blend') or '<none>'} "
            f"| uptime={_fmt_s(resp.get('uptime_s'), 1)}"
        )
    return 0


def handle_status(args: argparse.Namespace) -> int:
    client = BlenderDaemonClient(args.socket, timeout=min(args.timeout, 30.0))
    resp = client.call("status")
    if args.json:
        _emit_json(resp)
    else:
        eff = resp.get("effective_res") or [resp.get("res_x"), resp.get("res_y")]
        lines = [
            f"pid:             {resp.get('pid')} (uptime {_fmt_s(resp.get('uptime_s'), 1)}, busy={resp.get('busy')}, warmed={resp.get('warmed')})",
            f"blender:         {resp.get('blender_version')} ({resp.get('build_hash')})",
            f"blend:           {resp.get('loaded_blend') or '<default>'} (scene={resp.get('scene')})",
            f"frame:           {resp.get('frame')} (range {resp.get('frame_start')}..{resp.get('frame_end')})",
            f"camera:          {resp.get('camera')} (all: {', '.join(resp.get('cameras') or []) or 'none'})",
            f"resolution:      {resp.get('res_x')}x{resp.get('res_y')} @ {resp.get('res_pct')}% -> {eff[0]}x{eff[1]}",
            f"samples:         {resp.get('samples')} (adaptive={resp.get('use_adaptive_sampling')}, thr={resp.get('adaptive_threshold')}, denoise={resp.get('use_denoising')})",
            f"color:           {resp.get('view_transform')} / {resp.get('look')} | exposure={resp.get('exposure')} gamma={resp.get('gamma')}",
            f"device:          {resp.get('device')} | persistent_data={resp.get('persistent_data')} | allow_exec={resp.get('allow_exec')}",
            f"memory:          RSS {resp.get('rss_mib')} MiB (peak {resp.get('peak_rss_mib')} MiB) | renders={resp.get('render_count')}",
            f"cached_exr:      {resp.get('cached_exr') or '<none>'} ({_human_bytes(resp.get('cached_exr_bytes'))})",
        ]
        print("\n".join(lines))
    return 0


def handle_load(args: argparse.Namespace) -> int:
    params: Dict[str, Any] = {"blend": os.path.abspath(os.path.expanduser(args.blend))}
    if args.device:
        params["device"] = args.device
    if args.no_persistent_data:
        params["use_persistent_data"] = False
    client = BlenderDaemonClient(args.socket, timeout=args.timeout)
    resp = client.call("load", params)
    if args.json:
        _emit_json(resp)
    else:
        eff = resp.get("effective_res") or [resp.get("res_x"), resp.get("res_y")]
        print(
            f"loaded {resp.get('blend')} in {_fmt_s(resp.get('load_s'))} "
            f"| scene={resp.get('scene')} | frames={resp.get('frame_start')}..{resp.get('frame_end')} (cur={resp.get('frame')}) "
            f"| res={eff[0]}x{eff[1]} | samples={resp.get('samples')} "
            f"| cameras={resp.get('cameras')} | rss={resp.get('rss_mib')} MiB"
        )
    return 0


def handle_warm(args: argparse.Namespace) -> int:
    params: Dict[str, Any] = {
        "samples": args.samples,
        "res_scale": args.res_scale,
        "denoise": not args.no_denoise,
    }
    if args.res_pct is not None:
        params["res_pct"] = args.res_pct
    if args.resolutions:
        params["resolutions"] = _parse_resolutions(args.resolutions)
    if args.progress_interval is not None:
        params["progress_interval_s"] = args.progress_interval

    client = BlenderDaemonClient(args.socket, timeout=args.timeout)
    on_ev = None if args.quiet else _default_progress_printer(args.json_events)
    resp = client.call("warm", params, on_event=on_ev)
    if args.json:
        _emit_json(resp)
    else:
        passes = resp.get("passes") or []
        pass_desc = ", ".join(
            f"{p['effective_res'][0]}x{p['effective_res'][1]}={_fmt_s(p['seconds'])}" for p in passes
        )
        print(
            f"warmed in {_fmt_s(resp.get('warm_s'))} ({pass_desc}) "
            f"| rss={resp.get('rss_mib')} MiB (peak {resp.get('peak_rss_mib')} MiB)"
        )
    return 0


def handle_render(args: argparse.Namespace) -> int:
    out_path = args.out or args.out_pos
    params: Dict[str, Any] = {
        "keep_float_exr": not args.no_keep_float_exr,
    }
    if out_path:
        params["out_path"] = os.path.abspath(os.path.expanduser(out_path))
    if args.format:
        params["format"] = args.format
    if args.color_depth:
        params["color_depth"] = args.color_depth
    if args.exr_codec:
        params["exr_codec"] = args.exr_codec
    if args.compression is not None:
        params["compression"] = args.compression
    if args.quality is not None:
        params["quality"] = args.quality
    if args.preview_png:
        params["preview_png"] = os.path.abspath(os.path.expanduser(args.preview_png))
    if args.frame is not None:
        params["frame"] = args.frame
    if args.subframe is not None:
        params["subframe"] = args.subframe
    if args.camera:
        params["camera"] = args.camera
    if args.samples is not None:
        params["samples"] = args.samples
    if args.time_limit is not None:
        params["time_limit"] = args.time_limit
    if args.res_x is not None:
        params["res_x"] = args.res_x
    if args.res_y is not None:
        params["res_y"] = args.res_y
    if args.res_pct is not None:
        params["res_pct"] = args.res_pct
    if args.denoise is not None:
        params["denoise"] = args.denoise
    if args.motion_blur is not None:
        params["motion_blur"] = args.motion_blur
    if args.adaptive_threshold is not None:
        params["adaptive_threshold"] = args.adaptive_threshold
    if args.no_border:
        params["border"] = False
    elif args.border:
        params["border"] = _parse_border(args.border, crop=args.crop)
    if args.exposure is not None:
        params["exposure"] = args.exposure
    if args.gamma is not None:
        params["gamma"] = args.gamma
    if args.look is not None:
        params["look"] = args.look
    if args.view_transform is not None:
        params["view_transform"] = args.view_transform
    if args.tag is not None:
        params["tag"] = args.tag
    if args.progress_interval is not None:
        params["progress_interval_s"] = args.progress_interval

    client = BlenderDaemonClient(args.socket, timeout=args.timeout)
    on_ev = None if args.quiet else _default_progress_printer(args.json_events)
    resp = client.call("render", params, on_event=on_ev)
    if args.json:
        _emit_json(resp)
    else:
        eff = resp.get("effective_res") or ["?", "?"]
        tfs = _fmt_s(resp.get("to_first_sample_s"))
        print(
            f"rendered {resp.get('out_path') or resp.get('cached_exr')} ({_human_bytes(resp.get('bytes'))}) "
            f"| {eff[0]}x{eff[1]} @ {resp.get('samples')} spp | fra={resp.get('frame')} "
            f"| total={_fmt_s(resp.get('total_s'))} render={_fmt_s(resp.get('render_s'))} "
            f"save={_fmt_s(resp.get('save_s'))} first_sample={tfs} | rss={resp.get('rss_mib')} MiB"
        )
    return 0


def handle_retone(args: argparse.Namespace) -> int:
    out_path = args.out or args.out_pos
    if not out_path:
        raise ValueError("retone requires an output path (--out PATH or positional PATH)")
    params: Dict[str, Any] = {
        "out_path": os.path.abspath(os.path.expanduser(out_path)),
        "apply": bool(args.apply),
    }
    if args.exposure is not None:
        params["exposure"] = args.exposure
    if args.gamma is not None:
        params["gamma"] = args.gamma
    if args.look is not None:
        params["look"] = args.look
    if args.view_transform is not None:
        params["view_transform"] = args.view_transform
    if args.source_exr:
        params["source_exr"] = os.path.abspath(os.path.expanduser(args.source_exr))
    if args.format:
        params["format"] = args.format
    if args.color_depth:
        params["color_depth"] = args.color_depth
    if args.compression is not None:
        params["compression"] = args.compression
    if args.quality is not None:
        params["quality"] = args.quality

    client = BlenderDaemonClient(args.socket, timeout=args.timeout)
    resp = client.call("retone", params)
    if args.json:
        _emit_json(resp)
    else:
        print(
            f"retoned {resp.get('out_path')} ({_human_bytes(resp.get('bytes'))}) in {_fmt_s(resp.get('retone_s'))} "
            f"| {resp.get('view_transform')} / {resp.get('look')} "
            f"| exposure={resp.get('exposure')} gamma={resp.get('gamma')} "
            f"| source={resp.get('source')}"
        )
    return 0


def handle_set_camera(args: argparse.Namespace) -> int:
    params: Dict[str, Any] = {}
    if args.name is not None:
        params["name"] = args.name
    if args.location is not None:
        params["location"] = list(args.location)
    if args.rotation is not None:
        params["rotation_euler"] = list(args.rotation)
        if args.degrees:
            params["rotation_degrees"] = True
    if args.look_at is not None:
        params["look_at"] = list(args.look_at)
        if args.up:
            params["up"] = args.up
    if args.lens is not None:
        params["lens"] = args.lens
    if args.sensor_width is not None:
        params["sensor_width"] = args.sensor_width
    if args.clip_start is not None:
        params["clip_start"] = args.clip_start
    if args.clip_end is not None:
        params["clip_end"] = args.clip_end

    client = BlenderDaemonClient(args.socket, timeout=min(args.timeout, 30.0))
    resp = client.call("set_camera", params)
    if args.json:
        _emit_json(resp)
    else:
        print(
            f"camera={resp.get('name')} | loc={resp.get('location')} "
            f"| rot_deg={resp.get('rotation_euler_deg')} | lens={resp.get('lens')}mm"
        )
    return 0


def handle_set_exposure(args: argparse.Namespace) -> int:
    params: Dict[str, Any] = {}
    if args.exposure is not None:
        params["exposure"] = args.exposure
    if args.gamma is not None:
        params["gamma"] = args.gamma
    if args.look is not None:
        params["look"] = args.look
    if args.view_transform is not None:
        params["view_transform"] = args.view_transform

    client = BlenderDaemonClient(args.socket, timeout=min(args.timeout, 30.0))
    resp = client.call("set_exposure", params)
    if args.json:
        _emit_json(resp)
    else:
        print(
            f"color={resp.get('view_transform')} / {resp.get('look')} "
            f"| exposure={resp.get('exposure')} gamma={resp.get('gamma')}"
        )
    return 0


def handle_set_frame(args: argparse.Namespace) -> int:
    params: Dict[str, Any] = {"frame": args.frame}
    if args.subframe is not None:
        params["subframe"] = args.subframe
    client = BlenderDaemonClient(args.socket, timeout=min(args.timeout, 60.0))
    resp = client.call("set_frame", params)
    if args.json:
        _emit_json(resp)
    else:
        print(f"frame={resp.get('frame')} (subframe={resp.get('subframe')})")
    return 0


def handle_set_render(args: argparse.Namespace) -> int:
    params: Dict[str, Any] = {}
    if args.samples is not None:
        params["samples"] = args.samples
    if args.time_limit is not None:
        params["time_limit"] = args.time_limit
    if args.res_x is not None:
        params["res_x"] = args.res_x
    if args.res_y is not None:
        params["res_y"] = args.res_y
    if args.res_pct is not None:
        params["res_pct"] = args.res_pct
    if args.denoise is not None:
        params["denoise"] = args.denoise
    if args.denoiser is not None:
        params["denoiser"] = args.denoiser
    if args.motion_blur is not None:
        params["motion_blur"] = args.motion_blur
    if args.adaptive_sampling is not None:
        params["adaptive_sampling"] = args.adaptive_sampling
    if args.adaptive_threshold is not None:
        params["adaptive_threshold"] = args.adaptive_threshold
    if args.no_border:
        params["border"] = False
    elif args.border:
        params["border"] = _parse_border(args.border, crop=args.crop)

    client = BlenderDaemonClient(args.socket, timeout=min(args.timeout, 30.0))
    resp = client.call("set_render", params)
    if args.json:
        _emit_json(resp)
    else:
        eff = resp.get("effective_res") or ["?", "?"]
        print(
            f"res={eff[0]}x{eff[1]} ({resp.get('res_x')}x{resp.get('res_y')} @ {resp.get('res_pct')}%) "
            f"| samples={resp.get('samples')} | denoise={resp.get('denoise')} "
            f"| motion_blur={resp.get('motion_blur')} | border={resp.get('use_border')}"
        )
    return 0


def handle_exec(args: argparse.Namespace) -> int:
    if args.file:
        code = pathlib.Path(os.path.expanduser(args.file)).read_text(encoding="utf-8")
    elif args.stdin:
        code = sys.stdin.read()
    elif args.code:
        code = args.code
    else:
        raise ValueError("exec requires inline CODE, --file PATH, or --stdin")

    client = BlenderDaemonClient(args.socket, timeout=args.timeout)
    resp = client.call("exec_py", {"code": code})
    if args.json:
        _emit_json(resp)
    else:
        if resp.get("stdout"):
            sys.stdout.write(resp["stdout"])
            if not resp["stdout"].endswith("\n"):
                sys.stdout.write("\n")
        if resp.get("stderr"):
            sys.stderr.write(resp["stderr"])
            if not resp["stderr"].endswith("\n"):
                sys.stderr.write("\n")
        if resp.get("result") is not None:
            print(json.dumps(resp["result"], indent=2))
    return 0


def handle_stop(args: argparse.Namespace) -> int:
    sock_abs = os.path.abspath(os.path.expanduser(args.socket))
    client = BlenderDaemonClient(sock_abs, timeout=min(args.timeout, 15.0))
    resp = client.call("shutdown")
    pid = resp.get("pid")

    # Wait briefly for socket file cleanup / process exit
    deadline = time.perf_counter() + max(0.5, float(args.wait))
    while time.perf_counter() < deadline:
        if not os.path.exists(sock_abs):
            break
        time.sleep(0.05)

    if args.force and isinstance(pid, int) and pid > 1:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            pass
        except PermissionError:
            pass
        else:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass

    if args.json:
        _emit_json(resp)
    else:
        print(
            f"stopped pid={pid} | uptime={_fmt_s(resp.get('uptime_s'), 1)} "
            f"| renders={resp.get('render_count')}"
        )
    return 0


# ---------------------------------------------------------------------------
# bench-seq: cold Blender CLI vs warm daemon iterative tweak comparison
# ---------------------------------------------------------------------------

_COLD_HOOK_SOURCE = r'''
import json
import os
import time
import bpy

def configure_device(scene, req):
    req = req.strip().upper()
    if "cycles" not in bpy.context.preferences.addons:
        bpy.ops.preferences.addon_enable(module="cycles")
    scene.render.engine = "CYCLES"
    cprefs = bpy.context.preferences.addons["cycles"].preferences
    if req == "CPU":
        scene.cycles.device = "CPU"
        cprefs.compute_device_type = "NONE"
        return
    use_cpu = req.endswith("+CPU")
    gpu_type = req.split("+")[0]
    scene.cycles.device = "GPU"
    cprefs.compute_device_type = gpu_type
    if hasattr(cprefs, "refresh_devices"):
        cprefs.refresh_devices()
    elif hasattr(cprefs, "get_devices"):
        cprefs.get_devices()
    devs = list(cprefs.get_devices_for_type(gpu_type)) if hasattr(cprefs, "get_devices_for_type") else list(cprefs.devices)
    for d in cprefs.devices:
        d.use = False
    for d in devs:
        if d.type == gpu_type:
            d.use = True
        elif d.type == "CPU":
            d.use = bool(use_cpu)
    if use_cpu:
        for d in cprefs.devices:
            if d.type == "CPU":
                d.use = True

def main():
    t0 = time.perf_counter()
    scene = bpy.context.scene
    configure_device(scene, os.environ["BSEQ_DEVICE"])
    if os.environ.get("BSEQ_SAMPLES"):
        scene.cycles.samples = max(1, int(os.environ["BSEQ_SAMPLES"]))
        if hasattr(scene.cycles, "time_limit") and scene.cycles.time_limit > 0:
            scene.cycles.time_limit = 0.0
    if os.environ.get("BSEQ_RES_PCT"):
        scene.render.resolution_percentage = max(1, int(os.environ["BSEQ_RES_PCT"]))
    if os.environ.get("BSEQ_DENOISE") in ("0", "1") and hasattr(scene.cycles, "use_denoising"):
        scene.cycles.use_denoising = (os.environ["BSEQ_DENOISE"] == "1")
    if os.environ.get("BSEQ_CAM_DX"):
        scene.camera.location.x += float(os.environ["BSEQ_CAM_DX"])
    if os.environ.get("BSEQ_EXPOSURE"):
        scene.view_settings.exposure = float(os.environ["BSEQ_EXPOSURE"])
    if os.environ.get("BSEQ_FRAME"):
        scene.frame_set(int(os.environ["BSEQ_FRAME"]))

    out_path = os.environ["BSEQ_OUT"]
    fmt = os.environ.get("BSEQ_FORMAT", "PNG").upper()
    ims = scene.render.image_settings
    if hasattr(ims, "media_type"):
        ims.media_type = "IMAGE"
    if hasattr(ims, "color_management"):
        ims.color_management = "FOLLOW_SCENE"
    ims.file_format = fmt
    ims.color_mode = "RGBA"
    if fmt == "OPEN_EXR":
        ims.color_depth = "32"
        if hasattr(ims, "exr_codec"):
            ims.exr_codec = "ZIP"
    else:
        ims.color_depth = "8"
        if hasattr(ims, "compression"):
            ims.compression = 15
    scene.render.use_file_extension = False
    scene.render.use_overwrite = True
    scene.render.filepath = out_path

    tr0 = time.perf_counter()
    bpy.ops.render.render(write_still=False)
    tr1 = time.perf_counter()
    rr = bpy.data.images["Render Result"]
    rr.save_render(out_path, scene=scene)
    ts1 = time.perf_counter()
    print("BSEQ_META:" + json.dumps({
        "setup_s": round(tr0 - t0, 6),
        "render_s": round(tr1 - tr0, 6),
        "save_s": round(ts1 - tr1, 6),
    }), flush=True)

if __name__ == "__main__":
    main()
'''


def _build_bench_steps(mode: str, iters: int, base_frame: int, base_exposure: float) -> List[Dict[str, Any]]:
    steps: List[Dict[str, Any]] = []
    for i in range(iters):
        if mode == "camera":
            steps.append({"iter": i, "kind": "camera", "cam_dx": round(i * 0.05, 4)})
        elif mode == "exposure":
            exp = round(base_exposure + (i - (iters - 1) / 2.0) * 0.3, 4)
            steps.append({"iter": i, "kind": "exposure", "exposure": exp})
        elif mode == "frame":
            steps.append({"iter": i, "kind": "frame", "frame": base_frame + i})
        elif mode == "mixed":
            if i == 0 or i % 2 == 1:
                steps.append({"iter": i, "kind": "camera", "cam_dx": round(((i + 1) // 2) * 0.05, 4)})
            else:
                exp = round(base_exposure + (i // 2) * 0.25, 4)
                steps.append({"iter": i, "kind": "exposure", "exposure": exp})
        else:
            raise ValueError(f"Unknown bench-seq mode: {mode!r}")
    return steps


def handle_bench_seq(args: argparse.Namespace) -> int:
    blend_abs = os.path.abspath(os.path.expanduser(args.blend))
    if not os.path.isfile(blend_abs):
        raise FileNotFoundError(f".blend file not found: {blend_abs}")
    blender_abs = os.path.abspath(os.path.expanduser(args.blender))
    if not os.path.isfile(blender_abs):
        raise FileNotFoundError(f"Blender binary not found: {blender_abs}")

    if not args.allow_contention:
        active = _find_running_blender_processes()
        if active:
            summary = "; ".join(f"pid={p['pid']} cpu={p['cpu_pct']}% {p['cmd']}" for p in active)
            raise DaemonError(
                f"Active Blender process(es) detected ({summary}). "
                "Wait until the GPU is idle or pass --allow-contention to override."
            )

    iters = max(1, int(args.iters))
    fmt = args.format.upper()
    ext = ".exr" if fmt == "OPEN_EXR" else ".png"

    owned_out_dir = False
    if args.out_dir:
        out_root = pathlib.Path(os.path.abspath(os.path.expanduser(args.out_dir)))
        out_root.mkdir(parents=True, exist_ok=True)
    else:
        out_root = pathlib.Path(tempfile.mkdtemp(prefix="blender-bench-seq-"))
        owned_out_dir = not args.keep_outputs

    report: Dict[str, Any] = {
        "ok": True,
        "blend": blend_abs,
        "blender": blender_abs,
        "device": args.device,
        "mode": args.mode,
        "iters": iters,
        "samples": args.samples,
        "res_pct": args.res_pct,
        "format": fmt,
        "warm_up_flag": bool(args.warm_up),
        "cold": None,
        "warm": None,
        "comparison": {},
    }

    temp_sock_dir: Optional[pathlib.Path] = None
    daemon_started = False
    sock_path = args.socket

    try:
        # Inspect base frame / exposure / camera once if warm runs first, otherwise default 1 / 0.0
        base_frame = 1
        base_exposure = 0.0
        base_cam_loc: Optional[List[float]] = None

        # Run warm phase first if not skipped so we can read true native frame/exposure cleanly
        if not args.skip_warm:
            if not args.reuse_daemon:
                # Keep socket path short (<104 bytes on macOS)
                temp_sock_dir = pathlib.Path(tempfile.mkdtemp(prefix="bseq-", dir="/tmp"))
                sock_path = str(temp_sock_dir / "d.sock")
                log_path = str(out_root / "daemon.log")
                if not args.json:
                    print(f"[warm] starting daemon on {sock_path}...", file=sys.stderr, flush=True)
                _pid, _ping, start_s = _launch_daemon_process(
                    blender_bin=blender_abs,
                    daemon_script=pathlib.Path(args.daemon_script),
                    socket_path=sock_path,
                    log_path=log_path,
                    blend=blend_abs,
                    device=args.device,
                    warm_up=args.warm_up,
                    wait_s=args.wait,
                )
                daemon_started = True
            else:
                start_s = 0.0

            client = BlenderDaemonClient(sock_path, timeout=args.timeout)
            st = client.call("status")
            base_frame = int(st.get("frame", 1))
            base_exposure = float(st.get("exposure", 0.0))
            cam_info = client.call("set_camera", {})
            base_cam_loc = list(cam_info["location"])

            warm_s = 0.0
            if not args.no_prewarm:
                if not args.json:
                    print("[warm] running pre-warm...", file=sys.stderr, flush=True)
                wr = client.call(
                    "warm",
                    {
                        "samples": 1,
                        "res_scale": args.warm_res_scale,
                        "denoise": (True if args.denoise is None else bool(args.denoise)),
                    },
                )
                warm_s = float(wr["warm_s"])

            steps = _build_bench_steps(args.mode, iters, base_frame, base_exposure)
            warm_runs: List[Dict[str, Any]] = []
            t_warm_seq0 = time.perf_counter()
            has_cached_for_retone = False

            for step in steps:
                idx = step["iter"]
                out_file = str(out_root / f"warm_{idx:03d}{ext}")
                ti0 = time.perf_counter()
                used_retone = False
                render_s = 0.0
                save_s = 0.0
                tfs_s: Optional[float] = None

                if step["kind"] == "camera":
                    assert base_cam_loc is not None
                    client.call("set_camera", {
                        "location": [base_cam_loc[0] + step["cam_dx"], base_cam_loc[1], base_cam_loc[2]]
                    })
                elif step["kind"] == "frame":
                    client.call("set_frame", {"frame": step["frame"]})

                if step["kind"] == "exposure" and has_cached_for_retone and not args.exposure_rerender:
                    rr = client.call("retone", {
                        "out_path": out_file,
                        "format": fmt,
                        "exposure": step["exposure"],
                    })
                    used_retone = True
                    save_s = float(rr["retone_s"])
                else:
                    rparams: Dict[str, Any] = {
                        "out_path": out_file,
                        "format": fmt,
                        "keep_float_exr": True,
                    }
                    if args.samples is not None:
                        rparams["samples"] = args.samples
                    if args.res_pct is not None:
                        rparams["res_pct"] = args.res_pct
                    if args.denoise is not None:
                        rparams["denoise"] = args.denoise
                    if step["kind"] == "exposure":
                        rparams["exposure"] = step["exposure"]
                    rr = client.call("render", rparams)
                    has_cached_for_retone = True
                    render_s = float(rr["render_s"])
                    save_s = float(rr["save_s"])
                    tfs_s = rr.get("to_first_sample_s")

                wall_s = time.perf_counter() - ti0
                row = {
                    "iter": idx,
                    "kind": step["kind"],
                    "op": "retone" if used_retone else "render",
                    "wall_s": round(wall_s, 6),
                    "render_s": round(render_s, 6),
                    "save_s": round(save_s, 6),
                    "to_first_sample_s": tfs_s,
                    "rss_mib": rr.get("rss_mib"),
                }
                warm_runs.append(row)
                if not args.json:
                    print(
                        f"  [warm {idx + 1}/{iters}] {row['op']:6s} ({row['kind']}) "
                        f"wall={wall_s:.3f}s render={render_s:.3f}s save={save_s:.3f}s "
                        f"first_sample={_fmt_s(tfs_s)}",
                        file=sys.stderr,
                        flush=True,
                    )

            seq_s = time.perf_counter() - t_warm_seq0
            walls = [r["wall_s"] for r in warm_runs]
            tfs_vals = [r["to_first_sample_s"] for r in warm_runs if r["to_first_sample_s"] is not None]
            report["warm"] = {
                "start_s": round(start_s, 6),
                "warm_s": round(warm_s, 6),
                "iters_total_s": round(seq_s, 6),
                "grand_total_s": round(start_s + warm_s + seq_s, 6),
                "iter_median_s": round(statistics.median(walls), 6),
                "iter_mean_s": round(statistics.fmean(walls), 6),
                "to_first_sample_median_s": round(statistics.median(tfs_vals), 6) if tfs_vals else None,
                "runs": warm_runs,
            }

            if daemon_started:
                try:
                    client.call("shutdown", timeout=15.0)
                except DaemonError:
                    pass
                daemon_started = False
                # Give GPU/process a brief moment to fully exit before cold runs
                time.sleep(0.5)
        else:
            steps = _build_bench_steps(args.mode, iters, base_frame, base_exposure)

        if not args.skip_cold:
            hook_path = out_root / "_cold_hook.py"
            hook_path.write_text(_COLD_HOOK_SOURCE, encoding="utf-8")
            cold_runs: List[Dict[str, Any]] = []
            t_cold_all0 = time.perf_counter()

            for step in steps:
                idx = step["iter"]
                out_file = str(out_root / f"cold_{idx:03d}{ext}")
                env = os.environ.copy()
                env["BSEQ_DEVICE"] = args.device
                env["BSEQ_OUT"] = out_file
                env["BSEQ_FORMAT"] = fmt
                if args.samples is not None:
                    env["BSEQ_SAMPLES"] = str(args.samples)
                if args.res_pct is not None:
                    env["BSEQ_RES_PCT"] = str(args.res_pct)
                if args.denoise is not None:
                    env["BSEQ_DENOISE"] = "1" if args.denoise else "0"
                if step["kind"] == "camera":
                    env["BSEQ_CAM_DX"] = str(step["cam_dx"])
                elif step["kind"] == "exposure":
                    env["BSEQ_EXPOSURE"] = str(step["exposure"])
                elif step["kind"] == "frame":
                    env["BSEQ_FRAME"] = str(step["frame"])

                cmd = [
                    blender_abs,
                    "--background",
                    "--factory-startup",
                    blend_abs,
                    "--python",
                    str(hook_path),
                ]
                if args.warm_up:
                    cmd.extend(["--", "--warm-up"])

                ti0 = time.perf_counter()
                proc = subprocess.run(
                    cmd,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=args.timeout,
                    check=False,
                )
                wall_s = time.perf_counter() - ti0
                if proc.returncode != 0:
                    tail = "\n".join(proc.stdout.splitlines()[-30:])
                    raise DaemonError(
                        f"Cold Blender run {idx} failed (rc={proc.returncode}):\n{tail}"
                    )
                meta: Dict[str, Any] = {}
                for ln in proc.stdout.splitlines():
                    if ln.startswith("BSEQ_META:"):
                        try:
                            meta = json.loads(ln[len("BSEQ_META:"):])
                        except json.JSONDecodeError:
                            pass
                row = {
                    "iter": idx,
                    "kind": step["kind"],
                    "wall_s": round(wall_s, 6),
                    "setup_s": meta.get("setup_s"),
                    "render_s": meta.get("render_s"),
                    "save_s": meta.get("save_s"),
                }
                cold_runs.append(row)
                if not args.json:
                    print(
                        f"  [cold {idx + 1}/{iters}] ({row['kind']}) "
                        f"wall={wall_s:.3f}s setup={_fmt_s(row['setup_s'])} "
                        f"render={_fmt_s(row['render_s'])} save={_fmt_s(row['save_s'])}",
                        file=sys.stderr,
                        flush=True,
                    )

            cold_total = time.perf_counter() - t_cold_all0
            cwalls = [r["wall_s"] for r in cold_runs]
            report["cold"] = {
                "total_s": round(cold_total, 6),
                "iter_median_s": round(statistics.median(cwalls), 6),
                "iter_mean_s": round(statistics.fmean(cwalls), 6),
                "runs": cold_runs,
            }

        if report["cold"] and report["warm"]:
            c_tot = report["cold"]["total_s"]
            w_tot = report["warm"]["grand_total_s"]
            w_seq = report["warm"]["iters_total_s"]
            c_med = report["cold"]["iter_median_s"]
            w_med = report["warm"]["iter_median_s"]
            report["comparison"] = {
                "end_to_end_speedup": round(c_tot / w_tot, 3) if w_tot > 0 else None,
                "steady_state_seq_speedup": round(c_tot / w_seq, 3) if w_seq > 0 else None,
                "per_iter_median_speedup": round(c_med / w_med, 3) if w_med > 0 else None,
                "saved_end_to_end_s": round(c_tot - w_tot, 3),
                "saved_per_iter_median_s": round(c_med - w_med, 3),
            }

        if args.json_out:
            jp = pathlib.Path(os.path.abspath(os.path.expanduser(args.json_out)))
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        if args.json:
            _emit_json(report)
        else:
            print(f"\n=== bench-seq summary: {os.path.basename(blend_abs)} ({args.mode}, n={iters}, {args.device}) ===")
            if report["cold"]:
                c = report["cold"]
                print(
                    f"  Cold CLI   : total={c['total_s']:.3f}s | iter median={c['iter_median_s']:.3f}s "
                    f"| mean={c['iter_mean_s']:.3f}s"
                )
            if report["warm"]:
                w = report["warm"]
                print(
                    f"  Warm daemon: start={w['start_s']:.3f}s + warm={w['warm_s']:.3f}s + iters={w['iters_total_s']:.3f}s "
                    f"= {w['grand_total_s']:.3f}s | iter median={w['iter_median_s']:.3f}s "
                    f"| first_sample median={_fmt_s(w['to_first_sample_median_s'])}"
                )
            if report["comparison"]:
                cmp = report["comparison"]
                print(
                    f"  Speedup    : end-to-end {cmp['end_to_end_speedup']}x (saved {cmp['saved_end_to_end_s']:.2f}s) "
                    f"| steady-state per-iter {cmp['per_iter_median_speedup']}x (saved {cmp['saved_per_iter_median_s']:.2f}s/iter)"
                )
    finally:
        if daemon_started:
            try:
                BlenderDaemonClient(sock_path, timeout=10.0).call("shutdown")
            except DaemonError:
                pass
        if temp_sock_dir and temp_sock_dir.is_dir():
            shutil.rmtree(temp_sock_dir, ignore_errors=True)
        if owned_out_dir and out_root.is_dir():
            shutil.rmtree(out_root, ignore_errors=True)

    return 0


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def _add_bool_pair(
    parser: argparse.ArgumentParser,
    flag: str,
    dest: str,
    help_true: str,
    help_false: str,
) -> None:
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument(f"--{flag}", dest=dest, action="store_true", default=None, help=help_true)
    grp.add_argument(f"--no-{flag}", dest=dest, action="store_false", default=None, help=help_false)


def build_arg_parser() -> argparse.ArgumentParser:
    # Shared parent lets --socket / --timeout / --json work before OR after the subcommand
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--socket",
        default=argparse.SUPPRESS,
        help=f"Unix socket path (default: {DEFAULT_SOCKET})",
    )
    common.add_argument(
        "--timeout",
        type=float,
        default=argparse.SUPPRESS,
        help="Socket read timeout in seconds (default: 600)",
    )
    common.add_argument(
        "--json",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Print final response as JSON",
    )

    root = argparse.ArgumentParser(
        prog="client.py",
        description="CLI client for the persistent headless Blender Cycles render daemon.",
    )
    root.add_argument(
        "--socket",
        default=DEFAULT_SOCKET,
        help=f"Unix socket path (default: {DEFAULT_SOCKET}, or $BLENDER_DAEMON_SOCKET)",
    )
    root.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="Socket read timeout in seconds (default: 600)",
    )
    root.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Print final response as JSON",
    )

    sub = root.add_subparsers(dest="command", required=True, metavar="COMMAND")

    # start
    p_start = sub.add_parser("start", parents=[common], help="Launch detached Blender daemon and wait for ping")
    p_start.add_argument("--blend", default=None, help="Optional .blend file to open on startup")
    p_start.add_argument("--blender", default=DEFAULT_BLENDER, help=f"Path to Blender binary (default: {DEFAULT_BLENDER})")
    p_start.add_argument("--daemon-script", default=str(DEFAULT_DAEMON_SCRIPT), help="Path to blender_daemon.py")
    p_start.add_argument("--device", default="METAL", choices=list(VALID_DEVICES), help="Cycles device mode (default: METAL)")
    p_start.add_argument("--metalrt", default=None, choices=list(VALID_METALRT), help="Optional MetalRT preference override")
    p_start.add_argument("--log", default=DEFAULT_LOG, help=f"Daemon stdout/stderr log file (default: {DEFAULT_LOG})")
    p_start.add_argument("--wait", type=float, default=60.0, help="Seconds to wait for daemon ping (default: 60)")
    p_start.add_argument("--warm-up", dest="warm_up", action="store_true", default=True, help="Pass --warm-up so Metal PSO specialization blocks (default: on)")
    p_start.add_argument("--no-warm-up", dest="warm_up", action="store_false", help="Do not pass --warm-up to Blender")
    p_start.add_argument("--allow-exec", dest="allow_exec", action="store_true", default=True, help="Allow exec_py RPC command (default: on)")
    p_start.add_argument("--no-exec", dest="allow_exec", action="store_false", help="Disable exec_py RPC command")
    p_start.add_argument("--stdout-events", action="store_true", help="Mirror streamed events to daemon log/stdout")
    p_start.add_argument("--progress-interval", type=float, default=None, help="Throttle interval (s) for progress events")
    p_start.add_argument("--cache-dir", default=None, help="Directory for daemon temporary cached EXR")
    p_start.add_argument("--warm", action="store_true", help="Immediately invoke warm after startup")
    p_start.add_argument("--json-events", action="store_true", help="Print streamed warm progress events as NDJSON to stderr")
    p_start.add_argument("--quiet", action="store_true", help="Suppress streamed progress lines")
    p_start.set_defaults(func=handle_start)

    # ping
    p_ping = sub.add_parser("ping", parents=[common], help="Check daemon liveness and basic info")
    p_ping.set_defaults(func=handle_ping)

    # status
    p_status = sub.add_parser("status", parents=[common], help="Show scene, device, memory, and render counters")
    p_status.set_defaults(func=handle_status)

    # load
    p_load = sub.add_parser("load", parents=[common], help="Open a .blend file inside the daemon")
    p_load.add_argument("blend", help="Path to .blend file")
    p_load.add_argument("--device", default=None, choices=list(VALID_DEVICES), help="Optional Cycles device mode override")
    p_load.add_argument("--no-persistent-data", action="store_true", help="Disable scene.render.use_persistent_data")
    p_load.set_defaults(func=handle_load)

    # warm
    p_warm = sub.add_parser("warm", parents=[common], help="Run a tiny throwaway render to pre-warm GPU pipelines and OIDN")
    p_warm.add_argument("--samples", type=int, default=1, help="Samples for warm pass (default: 1)")
    p_warm.add_argument("--res-scale", type=float, default=0.125, help="Resolution scale factor (default: 0.125)")
    p_warm.add_argument("--res-pct", type=int, default=None, help="Explicit resolution_percentage (overrides --res-scale)")
    p_warm.add_argument("--resolutions", default=None, help="Comma-separated WxH or pct%% list, e.g. 640x360,1920x1080")
    p_warm.add_argument("--no-denoise", action="store_true", help="Skip OIDN denoiser warm-up")
    p_warm.add_argument("--progress-interval", type=float, default=None, help="Throttle interval (s) for progress events")
    p_warm.add_argument("--json-events", action="store_true", help="Emit progress events as NDJSON to stderr")
    p_warm.add_argument("--quiet", action="store_true", help="Suppress streamed progress lines")
    p_warm.set_defaults(func=handle_warm)

    # render
    p_ren = sub.add_parser("render", parents=[common], help="Render with live streamed progress and optional EXR caching")
    p_ren.add_argument("out_pos", nargs="?", default=None, metavar="OUT_PATH", help="Output file path (alternative to --out)")
    p_ren.add_argument("-o", "--out", default=None, help="Output file path (.png, .exr, .jpg, .webp)")
    p_ren.add_argument("--format", default=None, choices=list(VALID_FORMATS), help="Output image format (inferred from extension if omitted)")
    p_ren.add_argument("--color-depth", default=None, choices=["8", "16", "32"], help="Bit depth (PNG: 8|16, OPEN_EXR: 16|32)")
    p_ren.add_argument("--exr-codec", default=None, help="OpenEXR codec (default: ZIP)")
    p_ren.add_argument("--compression", type=int, default=None, help="PNG compression 0..100 (default: 15)")
    p_ren.add_argument("--quality", type=int, default=None, help="JPEG/WEBP quality 0..100 (default: 90)")
    p_ren.add_argument("--preview-png", default=None, help="Also save an 8-bit display-transformed preview PNG")
    p_ren.add_argument("--frame", type=int, default=None, help="Temporary frame override")
    p_ren.add_argument("--subframe", type=float, default=None, help="Temporary subframe override")
    p_ren.add_argument("--camera", default=None, help="Temporary active camera override")
    p_ren.add_argument("--samples", type=int, default=None, help="Temporary sample count override")
    p_ren.add_argument("--time-limit", type=float, default=None, help="Temporary Cycles time_limit (s) override")
    p_ren.add_argument("--res-x", type=int, default=None, help="Temporary resolution_x override")
    p_ren.add_argument("--res-y", type=int, default=None, help="Temporary resolution_y override")
    p_ren.add_argument("--res-pct", type=int, default=None, help="Temporary resolution_percentage override")
    _add_bool_pair(p_ren, "denoise", "denoise", "Enable denoising for this render", "Disable denoising for this render")
    _add_bool_pair(p_ren, "motion-blur", "motion_blur", "Enable motion blur for this render", "Disable motion blur for this render")
    p_ren.add_argument("--adaptive-threshold", type=float, default=None, help="Temporary adaptive sampling threshold")
    p_ren.add_argument("--border", default=None, help="Temporary render border: min_x,min_y,max_x,max_y (0..1)")
    p_ren.add_argument("--no-border", action="store_true", help="Disable render border for this render")
    p_ren.add_argument("--crop", action="store_true", default=None, help="Crop output to border region")
    p_ren.add_argument("--exposure", type=float, default=None, help="Temporary display exposure override")
    p_ren.add_argument("--gamma", type=float, default=None, help="Temporary display gamma override")
    p_ren.add_argument("--look", default=None, help="Temporary OCIO look override")
    p_ren.add_argument("--view-transform", default=None, help="Temporary OCIO view_transform override")
    p_ren.add_argument("--no-keep-float-exr", action="store_true", help="Skip caching 32-bit float EXR for later retone")
    p_ren.add_argument("--tag", default=None, help="Optional request tag echoed in progress events")
    p_ren.add_argument("--progress-interval", type=float, default=None, help="Throttle interval (s) for progress events")
    p_ren.add_argument("--json-events", action="store_true", help="Emit progress events as NDJSON to stderr")
    p_ren.add_argument("--quiet", action="store_true", help="Suppress streamed progress lines")
    p_ren.set_defaults(func=handle_render)

    # retone
    p_rt = sub.add_parser("retone", parents=[common], help="Zero-render color-management re-save from cached float EXR")
    p_rt.add_argument("out_pos", nargs="?", default=None, metavar="OUT_PATH", help="Output file path (alternative to --out)")
    p_rt.add_argument("-o", "--out", default=None, help="Output image path")
    p_rt.add_argument("--exposure", type=float, default=None, help="View exposure (stops)")
    p_rt.add_argument("--gamma", type=float, default=None, help="View gamma")
    p_rt.add_argument("--look", default=None, help="OCIO look name")
    p_rt.add_argument("--view-transform", default=None, help="OCIO view_transform name")
    p_rt.add_argument("--source-exr", default=None, help="Explicit linear float EXR path instead of daemon's cached EXR")
    p_rt.add_argument("--format", default=None, choices=list(VALID_FORMATS), help="Output format (inferred from extension if omitted)")
    p_rt.add_argument("--color-depth", default=None, choices=["8", "16", "32"], help="Output bit depth")
    p_rt.add_argument("--compression", type=int, default=None, help="PNG compression 0..100")
    p_rt.add_argument("--quality", type=int, default=None, help="JPEG/WEBP quality 0..100")
    p_rt.add_argument("--apply", action="store_true", help="Persist updated view_settings on the scene (default: restore)")
    p_rt.set_defaults(func=handle_retone)

    # set-camera
    p_cam = sub.add_parser("set-camera", parents=[common], help="Select and/or transform the active camera")
    p_cam.add_argument("--name", default=None, help="Camera object name to make active")
    p_cam.add_argument("--location", nargs=3, type=float, metavar=("X", "Y", "Z"), help="Camera world location")
    p_cam.add_argument("--rotation", nargs=3, type=float, metavar=("RX", "RY", "RZ"), help="Camera Euler rotation (radians, or --degrees)")
    p_cam.add_argument("--degrees", action="store_true", help="Interpret --rotation values as degrees")
    p_cam.add_argument("--look-at", nargs=3, type=float, metavar=("X", "Y", "Z"), help="Aim camera -Z axis at target point")
    p_cam.add_argument("--up", default="Y", choices=["X", "Y", "Z"], help="Up axis for --look-at (default: Y)")
    p_cam.add_argument("--lens", type=float, default=None, help="Focal length in mm")
    p_cam.add_argument("--sensor-width", type=float, default=None, help="Sensor width in mm")
    p_cam.add_argument("--clip-start", type=float, default=None, help="Near clip distance")
    p_cam.add_argument("--clip-end", type=float, default=None, help="Far clip distance")
    p_cam.set_defaults(func=handle_set_camera)

    # set-exposure
    p_exp = sub.add_parser("set-exposure", parents=[common], help="Update scene.view_settings color management")
    p_exp.add_argument("--exposure", type=float, default=None, help="Display exposure (stops)")
    p_exp.add_argument("--gamma", type=float, default=None, help="Display gamma")
    p_exp.add_argument("--look", default=None, help="OCIO look name")
    p_exp.add_argument("--view-transform", default=None, help="OCIO view_transform name")
    p_exp.set_defaults(func=handle_set_exposure)

    # set-frame
    p_fr = sub.add_parser("set-frame", parents=[common], help="Set current scene frame (scene.frame_set)")
    p_fr.add_argument("frame", type=int, help="Frame number")
    p_fr.add_argument("--subframe", type=float, default=None, help="Optional subframe offset [0, 1)")
    p_fr.set_defaults(func=handle_set_frame)

    # set-render
    p_sr = sub.add_parser("set-render", parents=[common], help="Update persistent Cycles render knobs")
    p_sr.add_argument("--samples", type=int, default=None, help="Cycles sample count")
    p_sr.add_argument("--time-limit", type=float, default=None, help="Cycles time limit (seconds, 0 = off)")
    p_sr.add_argument("--res-x", type=int, default=None, help="Resolution X")
    p_sr.add_argument("--res-y", type=int, default=None, help="Resolution Y")
    p_sr.add_argument("--res-pct", type=int, default=None, help="Resolution percentage")
    _add_bool_pair(p_sr, "denoise", "denoise", "Enable Cycles denoising", "Disable Cycles denoising")
    p_sr.add_argument("--denoiser", default=None, help="Denoiser identifier (e.g. OPENIMAGEDENOISE)")
    _add_bool_pair(p_sr, "motion-blur", "motion_blur", "Enable motion blur", "Disable motion blur")
    _add_bool_pair(p_sr, "adaptive-sampling", "adaptive_sampling", "Enable adaptive sampling", "Disable adaptive sampling")
    p_sr.add_argument("--adaptive-threshold", type=float, default=None, help="Adaptive sampling noise threshold")
    p_sr.add_argument("--border", default=None, help="Render border: min_x,min_y,max_x,max_y (0..1)")
    p_sr.add_argument("--no-border", action="store_true", help="Disable render border")
    p_sr.add_argument("--crop", action="store_true", default=None, help="Crop output to border region")
    p_sr.set_defaults(func=handle_set_render)

    # exec
    p_ex = sub.add_parser("exec", parents=[common], help="Execute Python code inside the daemon (exec_py)")
    p_ex.add_argument("code", nargs="?", default=None, help="Inline Python snippet (set `result = ...` to return a value)")
    p_ex.add_argument("-f", "--file", default=None, help="Read Python code from file")
    p_ex.add_argument("--stdin", action="store_true", help="Read Python code from stdin")
    p_ex.set_defaults(func=handle_exec)

    # stop
    p_stop = sub.add_parser("stop", parents=[common], help="Shut down the daemon cleanly")
    p_stop.add_argument("--wait", type=float, default=5.0, help="Seconds to wait for socket cleanup (default: 5)")
    p_stop.add_argument("--force", action="store_true", help="Send SIGTERM if process is still alive after wait")
    p_stop.set_defaults(func=handle_stop)

    # bench-seq
    p_bs = sub.add_parser(
        "bench-seq",
        parents=[common],
        help="Compare N cold Blender CLI launches vs N warm daemon iterative tweaks",
    )
    p_bs.add_argument("blend", help="Path to .blend file to benchmark")
    p_bs.add_argument("--iters", type=int, default=5, help="Number of sequential tweak iterations (default: 5)")
    p_bs.add_argument(
        "--mode",
        default="camera",
        choices=["camera", "exposure", "frame", "mixed"],
        help="Tweak sequence pattern (default: camera)",
    )
    p_bs.add_argument("--samples", type=int, default=16, help="Samples per render (default: 16)")
    p_bs.add_argument("--res-pct", type=int, default=50, help="Resolution percentage (default: 50)")
    p_bs.add_argument("--format", default="PNG", choices=["PNG", "OPEN_EXR"], help="Output image format (default: PNG)")
    _add_bool_pair(p_bs, "denoise", "denoise", "Force denoising on", "Force denoising off")
    p_bs.add_argument("--device", default="METAL", choices=list(VALID_DEVICES), help="Cycles device mode (default: METAL)")
    p_bs.add_argument("--blender", default=DEFAULT_BLENDER, help=f"Path to Blender binary (default: {DEFAULT_BLENDER})")
    p_bs.add_argument("--daemon-script", default=str(DEFAULT_DAEMON_SCRIPT), help="Path to blender_daemon.py")
    p_bs.add_argument("--out-dir", default=None, help="Directory for benchmark renders/logs (default: temp dir)")
    p_bs.add_argument("--keep-outputs", action="store_true", help="Keep temp output directory after completion")
    p_bs.add_argument("--warm-up", dest="warm_up", action="store_true", default=True, help="Pass --warm-up to both cold and warm runs (default: on)")
    p_bs.add_argument("--no-warm-up", dest="warm_up", action="store_false", help="Do not pass --warm-up")
    p_bs.add_argument("--no-prewarm", action="store_true", help="Skip the daemon warm RPC before timed iterations")
    p_bs.add_argument("--warm-res-scale", type=float, default=0.125, help="res_scale for daemon warm RPC (default: 0.125)")
    p_bs.add_argument("--exposure-rerender", action="store_true", help="Force full Cycles render on exposure tweaks instead of zero-render retone")
    p_bs.add_argument("--reuse-daemon", action="store_true", help="Use an already-running daemon at --socket instead of launching an isolated one")
    p_bs.add_argument("--skip-cold", action="store_true", help="Skip cold CLI runs")
    p_bs.add_argument("--skip-warm", action="store_true", help="Skip warm daemon runs")
    p_bs.add_argument("--wait", type=float, default=60.0, help="Seconds to wait for daemon startup (default: 60)")
    p_bs.add_argument("--allow-contention", action="store_true", help="Run even if another Blender process is active")
    p_bs.add_argument("--json-out", default=None, help="Optional path to write full JSON benchmark report")
    p_bs.set_defaults(func=handle_bench_seq)

    return root


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except DaemonError as exc:
        if getattr(args, "json", False):
            payload = exc.response if exc.response else {"ok": False, "error": str(exc)}
            _emit_json(payload)
        else:
            print(f"error: {exc}", file=sys.stderr)
            if exc.remote_traceback:
                print(exc.remote_traceback.rstrip(), file=sys.stderr)
        return 1
    except Exception as exc:
        if getattr(args, "json", False):
            _emit_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        else:
            print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
