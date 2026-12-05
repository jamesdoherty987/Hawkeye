"""
LIVE dual-cam preview over TCP (Pi → laptop).

Why: CIFS JPEG file rewrites are slow (~8–12 fps). A length-prefixed TCP
push of the same small JPEGs usually hits 15–25 fps on Ethernet.

Clips / DETECT_ON / event folders stay on the share. This is HUD only —
detection never reads the stream.

Protocol (little traffic, easy to debug):
  magic[4]=HKPV  ver=u8  flags=u8  status_len=u16  len_l=u32  len_r=u32
  status_json[status_len]  jpeg_l[len_l]  jpeg_r[len_r]
"""

from __future__ import annotations

import json
import socket
import struct
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

MAGIC = b"HKPV"
VERSION = 1
FLAG_HAS_STATUS = 0x01
HEADER = struct.Struct("!4sBBHII")  # magic, ver, flags, status_len, len_l, len_r
DEFAULT_PORT = 8765
ENDPOINT_NAME = "preview_stream.json"  # also event_package.STREAM_ENDPOINT_NAME


def guess_lan_ip() -> str:
    """Best-effort local IPv4 the laptop can dial (not 127.0.0.1)."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
        finally:
            s.close()
    except OSError:
        pass
    try:
        return socket.gethostbyname(socket.gethostname())
    except OSError:
        return "0.0.0.0"


def write_endpoint(events_dir: Path, *, host: str, port: int) -> None:
    events_dir = Path(events_dir)
    events_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "host": host,
        "port": int(port),
        "t": time.time(),
        "proto": "HKPV",
        "ver": VERSION,
    }
    path = events_dir / ENDPOINT_NAME
    tmp = path.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(path)
    except OSError:
        try:
            path.write_text(json.dumps(payload), encoding="utf-8")
        except OSError:
            pass


def read_endpoint(events_dir: Path, *, max_age_s: float = 120.0) -> dict | None:
    path = Path(events_dir) / ENDPOINT_NAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        t = float(data.get("t") or 0.0)
        if max_age_s > 0 and t > 0 and (time.time() - t) > max_age_s:
            return None
        host = str(data.get("host") or "").strip()
        port = int(data.get("port") or 0)
        if not host or port <= 0:
            return None
        return {"host": host, "port": port, "t": t}
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def encode_pair(
    frame_l: np.ndarray,
    frame_r: np.ndarray,
    *,
    max_h: int = 240,
    quality: int = 35,
) -> tuple[bytes, bytes]:
    def _one(img: np.ndarray) -> bytes:
        h, w = img.shape[:2]
        if h > max_h:
            scale = max_h / float(h)
            img = cv2.resize(
                img, (max(1, int(w * scale)), max_h),
                interpolation=cv2.INTER_AREA,
            )
        ok, buf = cv2.imencode(
            ".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
        )
        return buf.tobytes() if ok else b""

    return _one(frame_l), _one(frame_r)


def _pack(jpeg_l: bytes, jpeg_r: bytes, status: dict | None) -> bytes:
    status_b = b""
    flags = 0
    if status:
        status_b = json.dumps(status, separators=(",", ":")).encode("utf-8")
        flags |= FLAG_HAS_STATUS
    return HEADER.pack(
        MAGIC, VERSION, flags, len(status_b), len(jpeg_l), len(jpeg_r),
    ) + status_b + jpeg_l + jpeg_r


def _recv_exact(sock: socket.socket, n: int) -> bytes | None:
    chunks: list[bytes] = []
    got = 0
    while got < n:
        try:
            part = sock.recv(n - got)
        except OSError:
            return None
        if not part:
            return None
        chunks.append(part)
        got += len(part)
    return b"".join(chunks)


def _read_frame(sock: socket.socket) -> tuple[bytes, bytes, dict | None] | None:
    hdr = _recv_exact(sock, HEADER.size)
    if hdr is None:
        return None
    magic, ver, flags, status_len, len_l, len_r = HEADER.unpack(hdr)
    if magic != MAGIC or ver != VERSION:
        return None
    if status_len > 64_000 or len_l > 4_000_000 or len_r > 4_000_000:
        return None
    body = _recv_exact(sock, status_len + len_l + len_r)
    if body is None:
        return None
    status: dict | None = None
    off = 0
    if status_len and (flags & FLAG_HAS_STATUS):
        try:
            status = json.loads(body[:status_len].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            status = None
        off = status_len
    jpeg_l = body[off:off + len_l]
    jpeg_r = body[off + len_l:off + len_l + len_r]
    if not jpeg_l or not jpeg_r:
        return None
    return jpeg_l, jpeg_r, status


class PreviewServer:
    """Pi-side: latest dual JPEG broadcast to any laptop that connects."""

    def __init__(self, port: int = DEFAULT_PORT, host: str = "0.0.0.0"):
        self.port = int(port)
        self.host = host
        self._lock = threading.Lock()
        self._payload: bytes | None = None
        self._seq = 0
        self._clients = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.advertised_ip = guess_lan_ip()

    @property
    def client_count(self) -> int:
        return int(self._clients)

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._serve, daemon=True, name="hk-preview-srv")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        # Nudge accept() to wake
        try:
            s = socket.create_connection(("127.0.0.1", self.port), timeout=0.2)
            s.close()
        except OSError:
            pass

    def publish(
        self,
        jpeg_l: bytes,
        jpeg_r: bytes,
        status: dict | None = None,
    ) -> None:
        if not jpeg_l or not jpeg_r:
            return
        payload = _pack(jpeg_l, jpeg_r, status)
        with self._lock:
            self._payload = payload
            self._seq += 1

    def publish_frames(
        self,
        frame_l: np.ndarray,
        frame_r: np.ndarray,
        *,
        max_h: int = 240,
        quality: int = 35,
        status: dict | None = None,
    ) -> None:
        jl, jr = encode_pair(frame_l, frame_r, max_h=max_h, quality=quality)
        self.publish(jl, jr, status)

    def _serve(self) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            srv.bind((self.host, self.port))
            srv.listen(4)
            srv.settimeout(1.0)
        except OSError as exc:
            print(f"  ✗ LIVE stream bind failed on :{self.port}: {exc}")
            return
        print(f"  ✓ LIVE TCP stream on {self.advertised_ip}:{self.port}")
        while not self._stop.is_set():
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(
                target=self._client, args=(conn, addr),
                daemon=True, name="hk-preview-cli",
            ).start()
        try:
            srv.close()
        except OSError:
            pass

    def _client(self, conn: socket.socket, addr) -> None:
        self._clients += 1
        last_seq = -1
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(2.0)
            print(f"  · LIVE stream client {addr[0]}:{addr[1]}")
            while not self._stop.is_set():
                with self._lock:
                    payload = self._payload
                    seq = self._seq
                if payload is None or seq == last_seq:
                    time.sleep(0.008)
                    continue
                last_seq = seq
                try:
                    conn.sendall(payload)
                except OSError:
                    break
        finally:
            self._clients = max(0, self._clients - 1)
            try:
                conn.close()
            except OSError:
                pass


class PreviewClient:
    """Laptop-side: keep the newest decoded L/R pair (+ optional status)."""

    def __init__(self, host: str, port: int = DEFAULT_PORT):
        self.host = host
        self.port = int(port)
        self._lock = threading.Lock()
        self._l: np.ndarray | None = None
        self._r: np.ndarray | None = None
        self._status: dict[str, Any] | None = None
        self._t = 0.0
        self._connected = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.frames = 0

    @property
    def connected(self) -> bool:
        return self._connected

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="hk-preview-rx")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def latest(
        self, *, max_age_s: float = 2.0,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        with self._lock:
            if self._l is None or self._r is None:
                return None
            if max_age_s > 0 and (time.time() - self._t) > max_age_s:
                return None
            return self._l, self._r

    def latest_status(self, *, max_age_s: float = 2.5) -> dict[str, Any] | None:
        with self._lock:
            if self._status is None:
                return None
            if max_age_s > 0 and (time.time() - self._t) > max_age_s:
                return None
            return dict(self._status)

    def _run(self) -> None:
        backoff = 0.4
        while not self._stop.is_set():
            sock = None
            try:
                sock = socket.create_connection((self.host, self.port), timeout=2.0)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.settimeout(3.0)
                self._connected = True
                backoff = 0.4
                print(f"  ✓ LIVE stream connected → {self.host}:{self.port}")
                while not self._stop.is_set():
                    got = _read_frame(sock)
                    if got is None:
                        break
                    jpeg_l, jpeg_r, status = got
                    img_l = cv2.imdecode(
                        np.frombuffer(jpeg_l, dtype=np.uint8), cv2.IMREAD_COLOR,
                    )
                    img_r = cv2.imdecode(
                        np.frombuffer(jpeg_r, dtype=np.uint8), cv2.IMREAD_COLOR,
                    )
                    if img_l is None or img_r is None:
                        continue
                    with self._lock:
                        self._l = img_l
                        self._r = img_r
                        if status is not None:
                            self._status = status
                        self._t = time.time()
                        self.frames += 1
            except OSError:
                self._connected = False
            finally:
                self._connected = False
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
            if self._stop.is_set():
                break
            time.sleep(backoff)
            backoff = min(3.0, backoff * 1.5)
