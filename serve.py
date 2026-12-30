"""Serves engine.py over a websocket and joins requests that arrive together into one batch.  serve.py [port] [config] [checkpoint]"""
import asyncio, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor
from openpi_client import msgpack_numpy
import numpy as np
import websockets.asyncio.server as ws
from engine import BUCKETS, Engine

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
eng = Engine(*sys.argv[2:4]); pool = ThreadPoolExecutor(1); q = asyncio.Queue(); stats = [0, 0, 0.0]


async def batcher():
    while True:
        batch = [await q.get()]; end = time.monotonic() + 0.006
        while len(batch) < BUCKETS[-1] and (left := end - time.monotonic()) > 0:
            try: batch.append(await asyncio.wait_for(q.get(), left))
            except asyncio.TimeoutError: break
        for k in {r.get("k", 1) for r, _ in batch}:
            part = [(r, f) for r, f in batch if r.get("k", 1) == k]; t = time.monotonic()
            try: out = await asyncio.get_running_loop().run_in_executor(pool, eng.act, [r for r, _ in part])
            except Exception:
                for _, f in part: f.set_result({"error": traceback.format_exc()})
                continue
            dt = time.monotonic() - t; stats[0] += 1; stats[1] += len(part); stats[2] += dt
            if stats[0] % 500 == 0: print(f"{stats[1]} requests, {stats[1]/stats[0]:.1f} a batch, {1000*stats[2]/stats[0]:.0f} ms a batch", flush=True)
            for (_, f), a in zip(part, out): f.set_result({"actions": a, "ms": 1000 * dt})


async def handle(conn):
    pack = msgpack_numpy.Packer(); await conn.send(pack.pack({}))
    async for m in conn:
        r = msgpack_numpy.unpackb(m); many = r.pop("prompts", None); fs = []
        for x in [dict(r, prompt=p) for p in many] if many else [r]: fs.append(asyncio.get_running_loop().create_future()); await q.put((x, fs[-1]))
        a = await asyncio.gather(*fs)
        if many: a = [next((x for x in a if "error" in x), None) or {"actions": np.stack([x["actions"] for x in a]), "ms": a[0]["ms"]}]
        await conn.send(pack.pack(a[0]))


async def main():
    task = asyncio.create_task(batcher())
    async with ws.serve(handle, "127.0.0.1", port, compression=None, max_size=None) as s: print("serving", flush=True); await s.serve_forever()

asyncio.run(main())
