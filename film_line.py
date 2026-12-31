"""film_line.py: film.py for the one line, with try_interruptible.py's loop.  Plays episodes exactly as it does and films them in high quality afterwards from the recorded motion: 60 frames a second, any size.
film.py JOBS.jsonl OUTDIR WIDTH HEIGHT [still]   FOV, TOP and CROP (first row and number of rows kept) set the framing. Runs in LIBERO's environment, needs serve.py on 8000."""
import json, os, subprocess, sys
import numpy as np
import sim as player
import try_interruptible   # puts its own loop into sim
sys.path.insert(0, os.path.expanduser("~/openpi/third_party/libero"))
from libero.libero.envs import OffScreenRenderEnv
from openpi_client.websocket_client_policy import WebsocketClientPolicy
from robosuite.utils.binding_utils import MjSim
REC, step0 = [], MjSim.step


def step(self, *a, **k):   # 25 physics steps per action, 20 actions a second: keep 3 of the 25
    r = step0(self, *a, **k); step.n += 1
    if step.n % 25 in (8, 16, 0): REC.append((self.data.qpos.copy(), self.model.site_rgba.copy()))
    return r


step.n = 0; MjSim.step = step; jobs, out, W, H = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); CROP, TOP = int(os.environ.get("CROP", H)), int(os.environ.get("TOP", 0)); os.makedirs(out, exist_ok=True); pi = WebsocketClientPolicy("127.0.0.1", 8000)
for n, j in enumerate(map(json.loads, open(jobs))):
    env = OffScreenRenderEnv(bddl_file_name=j["bddl"], camera_heights=256, camera_widths=256); init0 = env.set_init_state
    def init(s): o = init0(s); REC.clear(); step.n = 0; return o
    env.set_init_state = init; j.pop("video", None); r = player.episode(env, pi, j); frames = REC[30:]; name = j["id"].replace("|", "_").replace(" ", "-"); s = env.env.sim   # the first 10 actions only let things settle
    print(json.dumps({k: r[k] for k in ("id", "steps", "success", "back")}), len(frames), flush=True); cam = s.model.camera_name2id("agentview"); s.model.cam_fovy[cam] = float(os.environ.get("FOV", 45))
    def shot(f): s.data.qpos[:] = f[0]; s.model.site_rgba[:] = f[1]; s.forward(); return np.ascontiguousarray(s.render(width=W, height=H, camera_name="agentview")[::-1][TOP:TOP + CROP])
    if len(sys.argv) > 5: import imageio; imageio.imwrite(f"{out}/still.png", shot(frames[len(frames) // 2])); break
    np.savez_compressed(f"{out}/{name}.npz", qpos=np.stack([f[0] for f in frames]).astype(np.float32), site=np.stack([f[1] for f in frames]).astype(np.float32))
    e = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{CROP}", "-r", "60", "-i", "-", "-vf", f"scale={W//2}:{CROP//2}:flags=lanczos", "-c:v", "libx264", "-crf", "12", "-preset", "fast", "-pix_fmt", "yuv420p", f"{out}/{name}.mp4"], stdin=subprocess.PIPE)
    for f in frames: e.stdin.write(shot(f).tobytes())
    e.stdin.close(); e.wait(); env.close()
