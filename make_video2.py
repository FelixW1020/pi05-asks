"""Upright 1080x1350, 60 fps: one example, three ways one above the other, then the numbers.  make_video2.py FILM_DIR OUT.mp4 OLD NEW START SECONDS"""
import subprocess, sys
from PIL import Image, ImageDraw, ImageFont
D, out, a, b, i, sec = *sys.argv[1:6], float(sys.argv[6]); W, H, PW, PH, X = 1080, 1350, 760, 394, 320; INK, SOFT, BLUE, GREY = "#191919", "#666666", "#257de0", "#c4c4c4"
def F(s, w="Regular"): return ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", s, index={"Regular": 0, "Bold": 1, "Medium": 10}[w])
WAYS = (("straight", "Carries\nstraight on", 20, GREY), ("home", "Goes back to\nits start\nposition", 57, GREY), ("homepose", "Goes back and\nturns its wrist\nback too", 91, BLUE))
name = lambda s: s.replace(" ", "-")
p = [subprocess.Popen(["ffmpeg", "-v", "error", "-i", f"{D}/{name(a)}_{name(b)}_60_{w[0]}_{i}.mp4", "-vf", f"scale={PW}:{PH}:flags=lanczos", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE) for w in WAYS]; last = [None] * 3
enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "60", "-i", "-", "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
def board(told, changed):
    im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im); d.text((36, 24), "New order after 3 s:" if changed else "Told:", font=F(30), fill=SOFT); d.text((36, 60), f"“{told}”", font=F(44, "Bold"), fill=INK)
    for k, w in enumerate(WAYS): d.multiline_text((36, 140 + k * (PH + 6) + PH // 2), w[1], font=F(34, "Medium"), fill=INK, anchor="lm", spacing=8)
    return im
B = [board(a, False), board(b, True)]
for t in range(int(sec * 60)):
    im = B[t >= 180].copy()
    for k in range(3):
        r = p[k].stdout.read(PW * PH * 3)
        if len(r) == PW * PH * 3: last[k] = Image.frombytes("RGB", (PW, PH), r)
        im.paste(last[k], (X, 140 + k * (PH + 6)))
    enc.stdin.write(im.tobytes())
[q.kill() for q in p]
im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im); d.text((36, 130), "Did the new task", font=F(64, "Bold"), fill=INK); d.text((36, 214), "Order changed after 3 s, 90 simulated tries each", font=F(34), fill=SOFT)
for y, (_, n, v, c) in zip((340, 600, 860), WAYS):
    w = int(780 * v / 100); d.text((36, y), n.replace("\n", " "), font=F(42, "Medium"), fill=INK); d.rounded_rectangle((36, y + 70, 36 + w, y + 170), 8, fill=c); d.rectangle((36, y + 70, 48, y + 170), fill=c); d.text((36 + w + 24, y + 68), f"{v}%", font=F(84, "Bold"), fill=INK)
d.text((36, 1160), "pi0.5 in LIBERO-Goal, no extra training. 45 pairs of tasks.", font=F(34), fill=SOFT)
for _ in range(240): enc.stdin.write(im.tobytes())
enc.stdin.close(); enc.wait()
