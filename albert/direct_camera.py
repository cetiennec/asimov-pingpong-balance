"""Albert's head camera read straight from V4L2 on the Pi, instead of through Asimov Edge and LiveKit.

Albert's camera is a USB UVC camera (292A-AR0230, /dev/video0) streaming MJPEG 1280x720 at 30 fps. Edge decodes each frame in
Python, re-encodes it for LiveKit, and the SDK decodes it again: ~115 ms from capture to Python, ~21 fps, no capture time
(the SDK's Frame.timestamp_ns is stamped on reception, measured 2026-12-02). Read directly: 30 fps, the kernel's capture
timestamp per frame (CLOCK_MONOTONIC, the clock of time.monotonic and of menlo-sdk's received_at), one JPEG decode.

Only one process can stream the device: Edge must run without its camera (ASIMOV_EDGE_ARGS += --no-camera, set through
asimovctl like udp-state-host). Needs linuxpy and simplejpeg in this venv (the versions Edge uses: 0.25.0, 1.9.0).

    python -m albert.direct_camera            # 10 s: fps, kernel stamp -> dequeue, decode time
"""
from __future__ import annotations

import select
import threading
import time

import numpy as np

WIDTH, HEIGHT, FPS = 1280, 720, 30


class DirectFrame:
    """Like menlo-sdk's camera Frame for what run_policy uses: received_at, captured_at (kernel stamp), to_numpy() (RGB, decoded
    on first use), age_s, sequence, timestamp_ns."""

    def __init__(self, jpeg: bytes, captured_at: float, received_at: float, sequence: int):
        self.jpeg, self.captured_at, self.received_at, self.sequence = jpeg, captured_at, received_at, sequence
        self.timestamp_ns = int(captured_at * 1e9)
        self.width, self.height = WIDTH, HEIGHT
        self._img = None

    def to_numpy(self):
        if self._img is None:
            import simplejpeg
            self._img = simplejpeg.decode_jpeg(self.jpeg, colorspace="RGB")
        return self._img

    @property
    def age_s(self):
        return time.monotonic() - self.received_at


class DirectCamera:
    """Background thread keeping the newest frame (no decode there). latest() -> DirectFrame or None."""

    def __init__(self, device=0, width=WIDTH, height=HEIGHT, fps=FPS):
        from linuxpy.video.device import BufferType, Device
        self._dev = Device.from_id(int(device)) if str(device).isdigit() else Device(str(device))
        self._dev.open()
        try:
            self._dev.set_format(BufferType.VIDEO_CAPTURE, width, height, "MJPG")
            fmt = self._dev.get_format(BufferType.VIDEO_CAPTURE)
            if "MJP" not in fmt.pixel_format.name.upper() or (fmt.width, fmt.height) != (width, height):
                raise RuntimeError(f"camera gave {fmt.width}x{fmt.height} {fmt.pixel_format.name}, not {width}x{height} MJPG")
            self._dev.set_fps(BufferType.VIDEO_CAPTURE, fps)
            self.fps = float(self._dev.get_fps(BufferType.VIDEO_CAPTURE))
            self._frames = iter(self._dev)
        except BaseException:
            self._dev.close()
            raise
        self._latest, self._stop, self.n = None, threading.Event(), 0
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)  # wait_new(): the detector wakes as soon as a frame arrives
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _loop(self):
        try:
            while not self._stop.is_set():
                if not select.select((self._dev,), (), (), 0.5)[0]:
                    continue
                fr = next(self._frames)
                now = time.monotonic()
                self.n += 1
                f = DirectFrame(bytes(fr), fr.timestamp, now, fr.frame_nb)
                with self._cond:
                    self._latest = f
                    self._cond.notify_all()
        finally:
            self._dev.close()

    def latest(self):
        with self._lock:
            return self._latest

    def wait_new(self, after=None, timeout=0.1):
        """The newest frame whose received_at is not `after` (the last one used), waiting up to timeout s for it; else None."""
        with self._cond:
            self._cond.wait_for(lambda: self._latest is not None and self._latest.received_at != after, timeout)
            f = self._latest
        return f if f is not None and f.received_at != after else None

    def close(self):
        self._stop.set()
        self._t.join(timeout=2)


if __name__ == "__main__":
    cam = DirectCamera()
    print(f"/dev/video0 {WIDTH}x{HEIGHT} MJPG @{cam.fps:g} fps; reading 10 s")
    rows, last, t0 = [], None, time.monotonic()
    while time.monotonic() - t0 < 10.5:
        f = cam.latest()
        if f is not None and f is not last:
            last = f
            td = time.perf_counter(); f.to_numpy(); dec = time.perf_counter() - td
            rows.append((f.captured_at, f.received_at, time.monotonic(), dec, f.sequence))
        time.sleep(0.002)
    cam.close()
    R = np.array(rows[5:])
    print(f"{len(R)} frames, {1 / np.median(np.diff(R[:, 0])):.1f} fps by kernel stamp, {np.sum(np.diff(R[:, 4]) > 1)} skipped by this loop")
    for name, d in (("kernel stamp -> dequeued", R[:, 1] - R[:, 0]), ("kernel stamp -> decoded", R[:, 2] - R[:, 0]), ("decode", R[:, 3])):
        print(f"  {name}: median {1e3 * np.median(d):.1f} ms, p10-p90 {1e3 * np.percentile(d, 10):.1f}..{1e3 * np.percentile(d, 90):.1f} ms")
    print("  (the kernel stamp is when the frame's first USB packet arrived; the exposure is before it, by up to a frame or "
          "so: run_policy --direct-camera takes it off with --direct-cam-offset)")
