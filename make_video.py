"""Upright 1080x1350, 60 fps: two examples one above the other (straight on / back to the start), then the numbers."""
import subprocess, sys, glob
from PIL import Image, ImageDraw, ImageFont
D, out = sys.argv[1], sys.argv[2]; W, H, PW, PH = 1080, 1350, 1080, 560; INK, SOFT, BLUE, GREY = "#191919", "#666666", "#257de0", "#c4c4c4"
def F(s, w="Regular"): return ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", s, index={"Regular": 0, "Bold": 1, "Medium": 10}[w])
EX = [("put-the-bowl-on-the-plate", "put-the-cream-cheese-in-the-bowl", 9.4), ("turn-on-the-stove", "put-the-bowl-on-the-plate", 9.8)]
def reader(f): return subprocess.Popen(["ffmpeg", "-v", "error", "-i", f, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "60", "-i", "-", "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
say = lambda s: "“" + s.replace("-", " ") + "”"
def board(told, changed):
    im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im); d.text((36, 22), "New order after 1.25 s:" if changed else "Told:", font=F(30), fill=SOFT); d.text((36, 58), say(told), font=F(46, "Bold"), fill=INK)
    for y, t in ((130, "Carries straight on"), (130 + PH + 50, "Goes back to its start first")): d.text((36, y + 4), t, font=F(32, "Medium"), fill=INK)
    return im
for a, b, sec in EX:
    p = [reader(glob.glob(f"{D}/{a}_{b}_25_{w}_10.mp4")[0]) for w in ("straight", "home")]; last = [None, None]; B = [board(a, False), board(b, True)]
    for t in range(int(sec * 60)):
        im = B[t >= 75].copy()
        for k in (0, 1):
            r = p[k].stdout.read(PW * PH * 3)
            if len(r) == PW * PH * 3: last[k] = Image.frombytes("RGB", (PW, PH), r)
            im.paste(last[k], (0, 180 + k * (PH + 50)))
        enc.stdin.write(im.tobytes())
    [q.kill() for q in p]
im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im); d.text((36, 170), "Did the new task", font=F(64, "Bold"), fill=INK); d.text((36, 254), "Order changed after 1.25 s, 180 simulated tries each", font=F(34), fill=SOFT)
for y, n, v, c in ((430, "Carries straight on", 36, GREY), (720, "Goes back to its start first", 86, BLUE)):
    d.text((36, y), n, font=F(44, "Medium"), fill=INK); w = int(780 * v / 100); d.rounded_rectangle((36, y + 76, 36 + w, y + 176), 8, fill=c); d.rectangle((36, y + 76, 48, y + 176), fill=c); d.text((36 + w + 24, y + 74), f"{v}%", font=F(84, "Bold"), fill=INK)
d.text((36, 1070), "pi0.5 in LIBERO-Goal, no extra training. All 90 pairs of tasks.", font=F(34), fill=SOFT)
for _ in range(int(3.5 * 60)): enc.stdin.write(im.tobytes())
enc.stdin.close(); enc.wait()
