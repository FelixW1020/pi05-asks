"""Draws motion recorded by film.py or film_line.py again, with another view.  FOV=38 redraw.py JOBS.jsonl RECORDED_DIR OUT_DIR WIDTH HEIGHT"""
import json, os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.expanduser("~/openpi/third_party/libero"))
from libero.libero.envs import OffScreenRenderEnv
jobs, rec, out, W, H = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); os.makedirs(out, exist_ok=True); env = None
for j in map(json.loads, open(jobs)):
    name = j["id"].replace("|", "_").replace(" ", "-")
    if not os.path.exists(f"{rec}/{name}.npz"): print("not recorded", name); continue
    if env is None: env = OffScreenRenderEnv(bddl_file_name=j["bddl"], camera_heights=256, camera_widths=256); env.reset()   # one scene: only the goal differs between tasks
    z = np.load(f"{rec}/{name}.npz"); s = env.env.sim; s.model.cam_fovy[s.model.camera_name2id("agentview")] = float(os.environ.get("FOV", 38))
    e = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "60", "-i", "-", "-vf", f"scale={W//2}:{H//2}:flags=lanczos", "-c:v", "libx264", "-crf", "12", "-preset", "fast", "-pix_fmt", "yuv420p", f"{out}/{name}.mp4"], stdin=subprocess.PIPE)
    for q, l in zip(z["qpos"], z["site"]): s.data.qpos[:] = q; s.model.site_rgba[:] = l; s.forward(); e.stdin.write(np.ascontiguousarray(s.render(width=W, height=H, camera_name="agentview")[::-1]).tobytes())
    e.stdin.close(); e.wait(); print("drawn", name, len(z["qpos"]), flush=True)
