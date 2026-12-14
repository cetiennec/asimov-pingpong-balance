"""Orbbec Gemini 335 on Albert's head: the two infrared cameras as a global-shutter stereo pair, read on the Pi.

The 335 sits in the brow (asimov-1 part ASV1_700_04C_G335, on a USB 3 port of the Pi 5). Only the left and right infrared
images are used: 640x480 Y8 at 90 fps (the largest size at 90 fps in firmware 1.4.60), dot projector off, manual exposure.
They come rectified (same intrinsics, no distortion, right camera 50.4 mm along the left one's +x), so a ball is on the same
row in both images and its depth is f * B / disparity. Each frame carries its exposure time on the host clock (the SDK's
global timestamp): measured 2026-12-14, 89.9 fps with no gap, both images stamped alike, ~8 ms from exposure to Python.

The SDK runs on its V4L2 backend: the albert user is in the video group, so no udev rules or root are needed (its default
libusb backend fails with "openUsbDevice failed" without Orbbec's udev rules). pyorbbecsdk2 is installed with --no-deps
(albert/setup_pi.sh): its dependencies are for its examples, and its opencv-python needs libGL, which the Pi does not have.

    python -m albert.gemini_camera                         # 5 s: fps, latency, brightness; saves logs/gemini_view.png
    python -m albert.gemini_camera --exposure 3000 --gain 64
    python -m albert.gemini_camera --ball --seconds 20    # hold the ball in front of the camera: its distance, 5 times a second
"""
from __future__ import annotations

import argparse
import atexit
import threading
import time

from pathlib import Path

import numpy as np

CALIB_FILE_GEMINI = Path(__file__).resolve().parent / "camera_calibration_gemini.json"  # left IR pose in the head, lens
WIDTH, HEIGHT, FPS = 640, 480, 90
EXPOSURE_US, GAIN = 1000, None  # 1 ms: ~3 mm of blur at 3 m/s. Needs light the IR cameras see (halogen, sunlight; LEDs barely)


class GeminiFrame:
    """One stereo pair, with what run_policy's detector uses: captured_at (exposure, time.monotonic clock), received_at,
    to_numpy() (the left image), sequence, timestamp_ns, age_s. L, R: uint8 (H, W)."""

    def __init__(self, L, R, captured_at, received_at, sequence):
        self.L, self.R, self.captured_at, self.received_at, self.sequence = L, R, captured_at, received_at, sequence
        self.timestamp_ns = int(captured_at * 1e9)
        self.height, self.width = L.shape

    def to_numpy(self):
        return self.L

    @property
    def age_s(self):
        return time.monotonic() - self.received_at


def _ob():
    import pyorbbecsdk as ob
    return ob


class GeminiCamera:
    """Background thread keeping the newest stereo pair. latest() -> GeminiFrame or None; wait_new(after) for the detector."""

    def __init__(self, exposure_us=EXPOSURE_US, gain=GAIN, laser=False, width=WIDTH, height=HEIGHT, fps=FPS):
        ob = _ob()
        self.ob = ob
        ctx = ob.Context()
        try:
            ctx.set_logger_level(ob.OBLogLevel.ERROR)
        except Exception:  # noqa: BLE001 - only the SDK's console chatter
            pass
        ctx.set_uvc_backend_type(ob.OBUvcBackendType.V4L2)
        devs = ctx.query_devices()
        if devs.get_count() < 1:
            raise RuntimeError("no Orbbec camera found (lsusb should list 2bc5:0800 on a 5000M port)")
        self.dev = dev = devs.get_device_by_index(0)
        info = dev.get_device_info()
        self.name, self.serial, self.firmware = info.get_name(), info.get_serial_number(), info.get_firmware_version()
        self.connection = info.get_connection_type()
        self.set_ir(exposure_us, gain, laser)
        self.pipe = ob.Pipeline(dev)
        cfg = ob.Config()
        profs = []
        for st in (ob.OBSensorType.LEFT_IR_SENSOR, ob.OBSensorType.RIGHT_IR_SENSOR):
            p = self.pipe.get_stream_profile_list(st).get_video_stream_profile(width, height, ob.OBFormat.Y8, fps)
            cfg.enable_stream(p); profs.append(p)
        il, ir = profs[0].get_intrinsic(), profs[1].get_intrinsic()
        e = profs[0].get_extrinsic_to(profs[1])
        self.fx, self.fy, self.cx, self.cy = float(il.fx), float(il.fy), float(il.cx), float(il.cy)
        self.baseline = float(-e.transform[0]) / 1000.0  # right camera at +B along the left one's x (rectified pair)
        rect = np.allclose(np.array(e.rot).reshape(3, 3), np.eye(3), atol=1e-4) and abs(e.transform[1]) < 0.5 and abs(e.transform[2]) < 0.5
        if not rect or abs(il.fx - ir.fx) > 1e-3 or abs(il.cy - ir.cy) > 1e-3:
            raise RuntimeError("the infrared pair is not rectified (rotation or intrinsics differ): stereo here assumes it is")
        self.width, self.height, self.fps = width, height, fps
        self._latest, self._stop, self.n, self.n_unpaired = None, threading.Event(), 0, 0
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self.pipe.start(cfg)
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        atexit.register(self.close)  # stop the SDK's pipeline before the interpreter ends ("terminate called ..." otherwise)

    def set_ir(self, exposure_us=None, gain=None, laser=None):
        """Manual infrared exposure (us) and gain; laser False: dot projector off (its dots would clutter the ball search)."""
        ob, dev = self.ob, self.dev
        P = ob.OBPropertyID
        if laser is not None:
            dev.set_int_property(P.OB_PROP_LASER_CONTROL_INT, 1 if laser else 0)
        if exposure_us is not None:
            dev.set_bool_property(P.OB_PROP_IR_AUTO_EXPOSURE_BOOL, False)
            dev.set_int_property(P.OB_PROP_IR_EXPOSURE_INT, int(exposure_us))
        if gain is not None:
            dev.set_int_property(P.OB_PROP_IR_GAIN_INT, int(gain))
        self.exposure_us = dev.get_int_property(P.OB_PROP_IR_EXPOSURE_INT)
        self.gain = dev.get_int_property(P.OB_PROP_IR_GAIN_INT)

    def lens(self):
        """The left camera's intrinsics in albert.ball_camera's lens format (CameraModel(lens=...))."""
        return dict(fx=self.fx, fy=self.fy, cx=self.cx, cy=self.cy, dist=[0.0] * 5, width=self.width, height=self.height)

    def _loop(self):
        ob = self.ob
        h, w = self.height, self.width
        while not self._stop.is_set():
            fs = self.pipe.wait_for_frames(100)
            if fs is None:
                continue
            L = fs.get_frame(ob.OBFrameType.LEFT_IR_FRAME)
            R = fs.get_frame(ob.OBFrameType.RIGHT_IR_FRAME)
            if L is None or R is None:
                self.n_unpaired += 1
                continue
            now, wall = time.monotonic(), time.time()
            t_exp = L.get_global_timestamp_us() * 1e-6  # exposure, host wall clock -> the monotonic clock of the robot state
            cap = t_exp - (wall - now) if t_exp > 0 else now - 0.008
            li = np.frombuffer(L.get_data(), np.uint8).reshape(h, w).copy()
            ri = np.frombuffer(R.get_data(), np.uint8).reshape(h, w).copy()
            self.n += 1
            f = GeminiFrame(li, ri, cap, now, int(L.get_index()) if hasattr(L, "get_index") else self.n)
            with self._cond:
                self._latest = f
                self._cond.notify_all()
        self.pipe.stop()

    def latest(self):
        with self._lock:
            return self._latest

    def wait_new(self, after=None, timeout=0.1):
        """The newest pair whose received_at is not `after` (the last one used), waiting up to timeout s; else None."""
        with self._cond:
            self._cond.wait_for(lambda: self._latest is not None and self._latest.received_at != after, timeout)
            f = self._latest
        return f if f is not None and f.received_at != after else None

    def close(self):
        self._stop.set()
        self._t.join(timeout=2)


def stretch(img):
    """For viewing a dark infrared image: 0..99.5th percentile -> 0..255."""
    img = img.astype(np.float32)
    return np.clip(img * 255.0 / max(np.percentile(img, 99.5), 1.0), 0, 255).astype(np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=float, default=5.0)
    p.add_argument("--exposure", type=int, default=EXPOSURE_US, help="us")
    p.add_argument("--gain", type=int, default=None)
    p.add_argument("--laser", action="store_true", help="dot projector on (off for the ball)")
    p.add_argument("--save", default="logs/gemini_view.png", help="last pair, left | right, contrast-stretched ('' : none)")
    p.add_argument("--ball", action="store_true", help="find the ball (whole image) and print its distance from the camera")
    p.add_argument("--polarity", type=int, default=1, choices=(1, -1), help="--ball: brighter (1) / darker (-1) than around it")
    a = p.parse_args()
    cam = GeminiCamera(a.exposure, a.gain, a.laser)
    print(f"{cam.name} {cam.serial}, firmware {cam.firmware}, {cam.connection}; {cam.width}x{cam.height} @ {cam.fps} fps, "
          f"f = {cam.fx:.1f} px, centre ({cam.cx:.1f}, {cam.cy:.1f}), baseline {1000 * cam.baseline:.2f} mm; "
          f"exposure {cam.exposure_us} us, gain {cam.gain}")
    if a.ball:
        from albert.ball_camera import CameraModel
        from albert.stereo_ball import detect_stereo
        model = CameraModel(cam.width, cam.height, lens=cam.lens())
        n_found = n_tot = 0
        t_print, ms = 0.0, []
    rows, last, t0 = [], None, time.monotonic()
    while time.monotonic() - t0 < a.seconds + 0.5:
        f = cam.wait_new(None if last is None else last.received_at, 0.2)
        if f is not None:
            last = f
            rows.append((f.captured_at, f.received_at, time.monotonic(), float(f.L.mean()), float(np.percentile(f.L, 99))))
            if a.ball:
                td = time.perf_counter()
                res = detect_stereo(f, model, cam.baseline, None, polarity=a.polarity)
                ms.append(1e3 * (time.perf_counter() - td)); n_tot += 1; n_found += res is not None
                if time.monotonic() - t_print > 0.2:
                    t_print = time.monotonic()
                    if res is None:
                        print("  no ball", flush=True)
                    else:
                        x, y, r = res["det"]; pc = res["p_cam"]
                        print(f"  ball at ({x:5.1f}, {y:5.1f}) px, radius {r:4.1f} px, disparity {x - res['xr']:5.1f} px: "
                              f"{100 * np.linalg.norm(pc):5.1f} cm from the camera (by size: {100 * cam.fx * 0.02 / r:5.1f} cm)",
                              flush=True)
    cam.close()
    if len(rows) < 20:
        raise SystemExit(f"only {len(rows)} frames")
    A = np.array(rows[10:])
    d = np.diff(A[:, 0])
    print(f"{len(A)} pairs: {1 / np.median(d):.1f} fps by exposure time, {int(np.sum(d > 1.5 * np.median(d)))} gaps, "
          f"{cam.n_unpaired} unpaired")
    print(f"exposure -> received: median {1e3 * np.median(A[:, 1] - A[:, 0]):.1f} ms, p95 {1e3 * np.percentile(A[:, 1] - A[:, 0], 95):.1f} ms")
    print(f"left image grey level: mean {A[:, 3].mean():.1f}, 99th percentile {A[:, 4].mean():.0f} (of 255)")
    if a.ball:
        print(f"ball found in {n_found} of {n_tot} pairs; detection {np.median(ms):.1f} ms median, {np.percentile(ms, 95):.1f} p95")
    if a.save:
        import os
        from PIL import Image
        os.makedirs(os.path.dirname(a.save) or ".", exist_ok=True)
        Image.fromarray(np.hstack([stretch(last.L), stretch(last.R)])).save(a.save)
        print(f"saved {a.save} (contrast-stretched)")


if __name__ == "__main__":
    main()
