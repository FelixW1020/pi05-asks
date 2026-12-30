"""Runs a list of LIBERO episodes against serve.py with several simulators at once (Python 3.8, LIBERO's own environment).

  sim.py JOBS.jsonl RESULTS.jsonl [workers] [port]

One line per episode in, one line out, written as soon as it ends; episodes already in RESULTS are skipped, so a stopped run
can be started again. A job: id, bddl (path), init (path), init_id, prompt or vectors ("file.npz:key"), goals {name: [predicates]},
stop_on (goal name that ends the episode), and optionally max_steps, k (action samples per look), seed, video (path),
switch {step, prompt or vectors, stop_on, retreat (steps to back off first), how (home, homepose: the hand's angle too, lift, open or undo), max_steps (steps allowed after it);
for undo: frac (share of the way to play backwards), until (stop when words_count reaches this), menu and out (save the plans for these instructions where pi0.5 takes over)},
probe {until, menu, out}: at every look up to step `until`, also save the draws for each instruction in `menu` (file.npz)."""
import json, math, multiprocessing as mp, os, queue, sys, time, traceback
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl"); os.environ.setdefault("PYOPENGL_PLATFORM", "egl")


def axis_angle(q):
    w = min(1.0, max(-1.0, q[3])); d = math.sqrt(1 - w * w)
    return np.zeros(3) if math.isclose(d, 0) else q[:3] * 2 * math.acos(w) / d


def look(o):
    from openpi_client import image_tools as it
    im = [it.convert_to_uint8(it.resize_with_pad(np.ascontiguousarray(o[n][::-1, ::-1]), 224, 224)) for n in ("agentview_image", "robot0_eye_in_hand_image")]
    return {"observation/image": im[0], "observation/wrist_image": im[1],
            "observation/state": np.concatenate([o["robot0_eef_pos"], axis_angle(o["robot0_eef_quat"].copy()), o["robot0_gripper_qpos"]])}


def words(j):
    if "vectors" in j:
        f, key = j["vectors"].rsplit(":", 1)
        return {"vectors": np.load(f)[key].astype(np.float32)}
    return {"prompt": j["prompt"]}


def undo_path(hist, frac):
    """The arm's own way back: poses at double speed, last to first. A held object is let go where the hand closed on it; an open hand stays open."""
    out, stop, g = [], round(len(hist) * (1 - frac)), 1.0 if hist[-1][2] > 0 else -1.0
    for i in range(len(hist) - 1, stop - 1, -1):
        if g > 0 and hist[i][2] < 0: g = -1.0; out += [(*hist[i][:2], g, True)] * 7   # wait for the hand to open
        elif (len(hist) - i) % 2 == 0 or i == stop: out.append((*hist[i][:2], g, False))
    return out


def toward(o, pos, quat, g):
    import robosuite.utils.transform_utils as T
    turn = T.quat2axisangle(T.mat2quat(T.quat2mat(quat) @ T.quat2mat(o["robot0_eef_quat"]).T))
    return np.r_[np.clip((pos - o["robot0_eef_pos"]) * 15, -1, 1), np.clip(turn * 1.5, -1, 1), g]


def words_count(m):
    """How far apart the plans for two instructions are, against how far apart draws for one instruction are. m: [2, draws, steps, 7]"""
    sd = np.sqrt((m.std(1) ** 2).mean((0, 1))) + 1e-2; return float(np.sqrt((((m[0].mean(0) - m[1].mean(0)) / sd) ** 2).mean()))


def episode(env, client, j):
    env.seed(j.get("env_seed", 7)); env.reset()
    init = INITS.setdefault(j["init"], __import__("torch").load(j["init"]))
    o = env.set_init_state(init[j["init_id"]])
    still = [0.0] * 6 + [-1.0]
    for _ in range(10): o, _, _, _ = env.step(still)
    base = env.env; true = lambda g: all(base._eval_predicate(p) for p in g)
    goals = j["goals"]; first = {n: 0 for n, g in goals.items() if true(g)}; start_true = sorted(first)
    say, stop, limit, sw = words(j), j.get("stop_on"), j.get("max_steps", 300), j.get("switch")
    k, plan, frames, spread, path, ms = j.get("k", 1), [], [], [], [], []
    home, home_q = o["robot0_eef_pos"].copy(), o["robot0_eef_quat"].copy(); back = 0; t = 0; end = None; draw0 = None; pr, seen = j.get("probe"), {}
    hist, undo, info, ask = [], [], {}, lambda menu, k: np.asarray(client.infer(dict(obs=look(o), k=k, seed=[j.get("seed", 0), j["init_id"], t], prompts=menu))["actions"], np.float32)
    while t < limit:
        if sw and t == sw["step"]:
            say, stop, plan, back = words(sw), sw.get("stop_on"), [], sw.get("retreat", 0); limit = t + back + sw.get("max_steps", 300)
            if sw.get("how") == "undo": back = 0; undo = undo_path(hist, sw.get("frac", 1.0)); info = dict(planned=len(undo), waited=0, signal=[]); limit = t + sw["max_steps"]
            at_switch = {"goals": sorted(first), "eef": o["robot0_eef_pos"].round(3).tolist(), "gripper": o["robot0_gripper_qpos"].round(4).tolist()}
        if j.get("video"): frames.append(look(o)["observation/image"])
        if undo and "until" in sw and (t - sw["step"]) % sw.get("every", 5) == 0:   # do the new words count again?
            info["signal"].append(round(words_count(ask([j["prompt"], sw["prompt"]], sw.get("k", 8))), 3))
            if info["signal"][-1] >= sw["until"]: undo = []
        if info and not undo and "steps" not in info:
            info.update(steps=t - sw["step"], hand=round(float(o["robot0_gripper_qpos"][0]), 4), from_start=round(float(np.linalg.norm(o["robot0_eef_pos"] - home)), 3))
            if "menu" in sw: seen["menu"] = ask(sw["menu"], 16)
        if undo:
            near = lambda n: np.linalg.norm(undo[n][0] - o["robot0_eef_pos"])   # steer for a point 6 cm ahead on the path, but never past the spot where the hand opens
            while len(undo) > 1 and not undo[0][3] and (near(0) < (0.02 if undo[1][3] else 0.06) or info.get("there", 0) > 6): undo.pop(0); info["there"] = 0
            if len(undo) > 1 and undo[1][3] and near(0) < 0.04: info["there"] = info.get("there", 0) + 1   # close enough: do not hover over the spot
            pos, quat, g, wait = undo[0]; a = toward(o, pos, quat, g); info["waited"] += 1
            if wait or info["waited"] > 90 or (len(undo) == 1 and near(0) < 0.015): undo.pop(0)
        elif back > 0:   # open the hand, lift, go back to where the arm started
            here = o["robot0_eef_pos"]; up = np.array([here[0], here[1], home[2]]); how = sw.get("how", "home")   # open: only the hand opens; lift: and it rises to starting height; home: and it returns
            aim = here if how == "open" else home if how.startswith("home") and back < sw["retreat"] - 12 else up
            a = np.r_[np.clip((aim - here) * 15, -1, 1), 0, 0, 0, -1.0]; back -= 1
            if how == "homepose": a = toward(o, aim, home_q, -1.0)
        else:
            if not plan:
                r = client.infer(dict(obs=look(o), k=k, seed=[j.get("seed", 0), j["init_id"], t], **say))
                if "error" in r: raise RuntimeError(r["error"])
                acts = np.asarray(r["actions"]); ms.append(r["ms"])
                if k > 1: spread.append(np.round(acts.std(0).mean(0), 4).tolist())
                if pr and t <= pr["until"]:
                    m = client.infer(dict(obs=look(o), k=k, seed=[j.get("seed", 0), j["init_id"], t], prompts=pr["menu"]))
                    seen[f"own_{t}"], seen[f"menu_{t}"] = acts.astype(np.float32), np.asarray(m["actions"], np.float32)
                if draw0 is None: draw0 = np.round(acts[:, :, :], 3) if j.get("keep_draws") else 0
                plan = list(acts[0][: j.get("replan", 5)])
            a = plan.pop(0)
        if sw and t < sw["step"]: hist.append((o["robot0_eef_pos"].copy(), o["robot0_eef_quat"].copy(), float(a[-1])))
        o, _, _, _ = env.step(np.asarray(a).tolist()); t += 1
        if t % 5 == 0: path.append(np.r_[o["robot0_eef_pos"], o["robot0_gripper_qpos"][0]].round(3).tolist())
        for n, g in goals.items():
            if n not in first and true(g): first[n] = t
        if stop and stop in first and stop not in start_true and (not sw or t > sw["step"]): end = "done"; break
    out = {"id": j["id"], "tag": j.get("tag"), "steps": t, "success": end == "done", "first": first, "start_true": start_true,
           "at_end": sorted(n for n, g in goals.items() if true(g)), "path": path, "ms": round(float(np.mean(ms)), 1) if ms else None}
    if pr: os.makedirs(os.path.dirname(pr["out"]), exist_ok=True); np.savez_compressed(pr["out"], **seen)
    if "menu" in seen: os.makedirs(os.path.dirname(sw["out"]), exist_ok=True); np.savez_compressed(sw["out"], menu=seen["menu"])
    if info: out["undo"] = info
    if spread: out["spread"] = spread
    if j.get("keep_draws"): out["draws0"] = draw0.tolist()
    if sw and t > sw["step"]: out["at_switch"] = at_switch
    if j.get("video"):
        import imageio
        os.makedirs(os.path.dirname(j["video"]), exist_ok=True); imageio.mimwrite(j["video"], frames, fps=20)
    return out


INITS = {}


def worker(*a):
    try: work(*a)
    except Exception: print(traceback.format_exc()[-800:], flush=True)
    a[2].put(None)


def work(n, jobs, results, port):
    sys.path.insert(0, os.environ.get("LIBERO", os.path.expanduser("~/openpi/third_party/libero")))
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client.websocket_client_policy import WebsocketClientPolicy
    client = WebsocketClientPolicy("127.0.0.1", port); env = name = None
    while True:
        j = jobs.get()
        if j is None: break
        t = time.time()
        try:
            if name != j["bddl"]:
                if env is not None: env.close()
                env = OffScreenRenderEnv(bddl_file_name=j["bddl"], camera_heights=256, camera_widths=256); name = j["bddl"]
            r = episode(env, client, j); r["sec"] = round(time.time() - t, 1); results.put(r)
        except Exception:
            results.put({"id": j["id"], "error": traceback.format_exc()[-1500:]}); env = name = None


def main():
    jobs_file, out_file = sys.argv[1:3]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 4; port = int(sys.argv[4]) if len(sys.argv) > 4 else 8000
    done = {json.loads(l)["id"] for l in open(out_file) if '"error"' not in l} if os.path.exists(out_file) else set()
    todo = [j for j in map(json.loads, open(jobs_file)) if j["id"] not in done]
    ctx = mp.get_context("spawn"); jobs, results = ctx.Queue(), ctx.Queue()
    for j in todo: jobs.put(j)
    for _ in range(n): jobs.put(None)
    ps = [ctx.Process(target=worker, args=(i, jobs, results, port), daemon=True) for i in range(n)]
    for p in ps: p.start()
    print(f"{len(todo)} to run, {len(done)} done before", flush=True); alive, c, ok, t0 = n, 0, 0, time.time()
    with open(out_file, "a") as f:
        while alive:
            try: r = results.get(timeout=30)
            except queue.Empty:   # a simulator that crashed outright never reports; stop when none is left
                if not any(p.is_alive() for p in ps): break
                continue
            if r is None: alive -= 1; continue
            f.write(json.dumps(r) + "\n"); f.flush(); c += 1; ok += bool(r.get("success"))
            if "error" in r: print(r["id"], r["error"][-300:], flush=True)
            if c % 20 == 0: print(f"{c}/{len(todo)}  success {ok/c:.2f}  {(time.time()-t0)/c:.1f} s each", flush=True)
    print(f"finished, {len(todo) - c} missing", flush=True); os._exit(0 if c == len(todo) else 1)   # skip EGL's clean-up, which can crash at exit


if __name__ == "__main__": main()
