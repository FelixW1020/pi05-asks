"""Upright 1080x1350, 60 fps: pi0.5 above, pi0.5 with the one line below, the same order changed after 3 s; three examples, then the numbers.
make_video3.py FILM_DIR RESULTS.jsonl OUT.mp4 "OLD|NEW" ...      The clips come from film_line.py; how each ended is read from RESULTS (film log lines)."""
import glob, json, subprocess, sys
from PIL import Image, ImageDraw, ImageFont
D, log, out, pairs = sys.argv[1], sys.argv[2], sys.argv[3], [p.split("|") for p in sys.argv[4:]]; W, H, PH, Y = 1080, 1350, 540, (178, 178 + 540 + 14); INK, SOFT, BLUE, GREY, RED, GREEN = "#191919", "#666666", "#257de0", "#c4c4c4", "#c8372d", "#1c8a4a"
def F(s, w="Regular"): return ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", s, index={"Regular": 0, "Bold": 1, "Medium": 10}[w])
ended = {r["id"]: r for r in (json.JSONDecoder().raw_decode(l)[0] for l in open(log) if l.startswith("{"))}
enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "60", "-i", "-", "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
def pill(d, x, y, text, fill, size=34):
    w = d.textlength(text, font=F(size, "Bold")); d.rounded_rectangle((x, y, x + w + 36, y + size + 24), 12, fill=fill); d.text((x + 18, y + 10), text, font=F(size, "Bold"), fill="white")
for a, b in pairs:
    ids = [f"{a}|{b}|{w}|14" for w in (False, True)]; src = [subprocess.Popen(["ffmpeg", "-v", "error", "-i", f"{D}/{i.replace('|', '_').replace(' ', '-')}.mp4", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE) for i in ids]
    end = [ended[i]["steps"] * 3 if ended[i]["success"] else None for i in ids]; assert end[1] and not end[0], "pick a pair that shows the difference"; last = [None, None]; stop = end[1] + 110
    for t in range(stop):
        im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im); new = t >= 180
        d.text((36, 28), "Changed my mind:" if new else "I say:", font=F(34, "Medium"), fill=BLUE if new else SOFT); size = 56
        text = f"“{b if new else a}”"
        while d.textlength(text, font=F(size, "Bold")) > W - 72: size -= 2
        d.text((36, 78), text, font=F(size, "Bold"), fill=INK)
        for k in range(2):
            r = src[k].stdout.read(W * PH * 3)
            if len(r) == W * PH * 3: last[k] = Image.frombytes("RGB", (W, PH), r)
            im.paste(last[k], (0, Y[k])); d = ImageDraw.Draw(im); pill(d, 28, Y[k] + 24, ("pi0.5", "pi0.5 + one line of code")[k], INK if k == 0 else BLUE)
        if t >= end[1]: pill(d, 28, Y[1] + PH - 86, f"Done, {(end[1] - 180) / 60:.0f} s after the change", GREEN); pill(d, 28, Y[0] + PH - 86, "Not done", RED)
        enc.stdin.write(im.tobytes())
    [p.kill() for p in src]
im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im); d.text((36, 120), "Carried out the new order", font=F(68, "Bold"), fill=INK); d.text((36, 208), "Order changed after 3 seconds, 45 tries each", font=F(36), fill=SOFT)
for y, n, v, c in ((380, "pi0.5", 11, GREY), (700, "pi0.5 + one line of code", 36, BLUE)):
    w = int(760 * v / 45); d.text((36, y), n, font=F(46, "Medium"), fill=INK); d.rounded_rectangle((36, y + 76, 36 + w, y + 196), 8, fill=c); d.rectangle((36, y + 76, 48, y + 196), fill=c); d.text((36 + w + 24, y + 84), f"{round(100 * v / 45)}%", font=F(92, "Bold"), fill=INK)
d.text((36, 1090), "No extra training. The arm first goes back to where", font=F(36), fill=SOFT); d.text((36, 1138), "it started, then gets the new order. Simulation.", font=F(36), fill=SOFT)
for _ in range(270): enc.stdin.write(im.tobytes())
enc.stdin.close(); enc.wait()
