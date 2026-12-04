"""Where the bounce-mode detector spends its time, step by step, on the machine it runs on (Albert's Pi: 35-55 ms a frame in B4/B8).

record (Mac): a short `run_policy --sim --bounce` run whose detector calls (detect_roi, refine_ball: the frame, the region of
interest, the hints) are saved, so the Pi replays the same work without a simulator or the robot:
    python -m tools.profile_detector record --out logs/detector_calls.npz --frames 120
bench (Pi, no joint control: albert/onboard.sh tools.profile_detector bench ...): replays them, times each call kind, then
cProfile's top functions (which numpy / scipy.ndimage steps), and the JPEG decode at full and half size:
    python -m tools.profile_detector bench --calls logs/detector_calls.npz
The replay is the detector alone: on the robot the 50 Hz control loop shares the CPU, so this is a lower bound.
"""
from __future__ import annotations

import argparse
import cProfile
import pickle
import pstats
import sys
import time

import numpy as np


def record(a):
    import albert.run_policy as rp
    frames, calls, ids = [], [], {}

    def wrap(name, fn):
        def w(img, *args, **kw):
            if len(frames) < a.frames or id(img) in ids:
                if id(img) not in ids:
                    ids.clear()  # one frame at a time: run_policy's img object is new each frame
                    ids[id(img)] = len(frames)
                    frames.append(np.array(img, copy=True))
                calls.append((ids[id(img)], name, args, kw))
            return fn(img, *args, **kw)
        return w

    rp.detect_roi = wrap("detect_roi", rp.detect_roi)
    rp.refine_ball = wrap("refine_ball", rp.refine_ball)
    sys.argv = ["run_policy", "--sim", "--bounce", "0.03", "0.03", "--hand", "--duration", str(a.duration)] + a.extra
    try:
        rp.main()
    except SystemExit:
        pass
    np.savez_compressed(a.out, frames=np.stack(frames), calls=np.frombuffer(pickle.dumps(calls), np.uint8))
    print(f"{len(frames)} frames, {len(calls)} detector calls -> {a.out}")


def bench(a):
    import albert.ball_camera as bc
    d = np.load(a.calls)
    frames, calls = d["frames"], pickle.loads(d["calls"].tobytes())
    fns = {"detect_roi": bc.detect_roi, "refine_ball": bc.refine_ball}
    print(f"{len(frames)} frames {frames.shape[2]}x{frames.shape[1]}, {len(calls)} calls")

    def replay():
        per = {}
        per_frame = np.zeros(len(frames))
        for fi, name, args, kw in calls:
            kind = name if name == "refine_ball" else ("detect_roi air" if kw.get("on_blade") is False else "detect_roi blade")
            t = time.perf_counter()
            fns[name](frames[fi], *args, **kw)
            dt = time.perf_counter() - t
            per.setdefault(kind, []).append(dt)
            per_frame[fi] += dt
        return per, per_frame

    replay()  # warm up
    per, per_frame = replay()
    print(f"\ndetector per frame: median {1e3 * np.median(per_frame):.1f} ms, p90 {1e3 * np.percentile(per_frame, 90):.1f} ms")
    for k, v in sorted(per.items()):
        v = np.array(v)
        print(f"  {k:17s} {len(v) / len(frames):.2f} calls/frame, median {1e3 * np.median(v):5.1f} ms, "
              f"sum {1e3 * v.sum() / len(frames):5.1f} ms/frame")

    pr = cProfile.Profile()
    pr.enable(); replay(); pr.disable()
    print("\ntop functions by own time (per frame):")
    st = pstats.Stats(pr)
    rows = sorted(st.stats.items(), key=lambda kv: -kv[1][2])[:a.top]
    for (file, line, fn), (cc, nc, tt, ct, _) in rows:
        print(f"  {1e3 * tt / len(frames):6.2f} ms  {nc / len(frames):6.1f} calls  {fn} ({file.split('/')[-1]}:{line})")

    try:
        import simplejpeg
        jpgs = [simplejpeg.encode_jpeg(np.ascontiguousarray(f), quality=85, colorspace="RGB") for f in frames[:30]]
        for label, kw in (("full", {}), ("half (min_height)", dict(min_height=frames.shape[1] // 2, min_width=frames.shape[2] // 2))):
            t = time.perf_counter()
            for j in jpgs:
                simplejpeg.decode_jpeg(j, colorspace="RGB", **kw)
            print(f"JPEG decode {label}: {1e3 * (time.perf_counter() - t) / len(jpgs):.1f} ms")
    except ImportError:
        print("(no simplejpeg: decode not timed)")


def compare(a):
    """The Python and the Rust (albert/ball_detect_rs.py) detect_roi on the same recorded calls: same results? how fast?"""
    import albert.ball_camera as bc
    import albert.ball_detect_rs as rs
    d = np.load(a.calls)
    frames, calls = d["frames"], pickle.loads(d["calls"].tobytes())
    calls = [c for c in calls if c[1] == "detect_roi"]
    py_detect = bc._detect

    def run(core):
        bc._detect = core
        out, per_frame = [], np.zeros(len(frames))
        for fi, _, args, kw in calls:
            t = time.perf_counter()
            out.append(bc.detect_roi(frames[fi], *args, **kw))
            per_frame[fi] += time.perf_counter() - t
        return out, per_frame

    res = {}
    for name, core in (("python", py_detect), ("rust", rs._detect)):
        run(core)  # warm up
        res[name] = min((run(core) for _ in range(a.repeat)), key=lambda r: r[1].sum())
    bc._detect = py_detect
    same = sum((p is None and r is None) or (p is not None and r is not None and np.allclose(p, r, atol=1e-6))
               for p, r in zip(res["python"][0], res["rust"][0]))
    found = sum(p is not None for p in res["python"][0])
    print(f"{len(calls)} detect_roi calls on {len(frames)} frames ({found} with a ball): {same}/{len(calls)} identical results")
    for name in ("python", "rust"):
        pf = res[name][1]
        print(f"  {name:6s} per frame: median {1e3 * np.median(pf):.2f} ms, mean {1e3 * pf.mean():.2f} ms, p90 {1e3 * np.percentile(pf, 90):.2f} ms")
    print(f"  speed-up (mean): {res['python'][1].sum() / res['rust'][1].sum():.1f}x")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--out", default="logs/detector_calls.npz")
    r.add_argument("--frames", type=int, default=120)
    r.add_argument("--duration", type=float, default=20)
    r.add_argument("extra", nargs="*", help="more run_policy arguments (after --)")
    b = sub.add_parser("bench")
    b.add_argument("--calls", default="logs/detector_calls.npz")
    b.add_argument("--top", type=int, default=18)
    c = sub.add_parser("compare")
    c.add_argument("--calls", default="logs/detector_calls.npz")
    c.add_argument("--repeat", type=int, default=5)
    a = p.parse_args()
    {"record": record, "bench": bench, "compare": compare}[a.cmd](a)
