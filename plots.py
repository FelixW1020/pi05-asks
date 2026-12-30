"""README charts from results/"""
import json, pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 11, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": GRID})


def clean(ax, axis):
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.tick_params(length=0); getattr(ax, f"{axis}axis").grid(True, color=GRID, lw=1); ax.set_axisbelow(True)


A, L = json.load(open("results/answers.json")), json.load(open("results/late.json")); never = 100 * A.pop("never"); x = [int(k) / 20 for k in A]; y, lo, hi = ([100 * v[j] for v in A.values()] for j in range(3))
fig, ax = plt.subplots(figsize=(8.4, 4)); ax.fill_between(x, lo, hi, color="#257de0", alpha=.1, lw=0); ax.plot(x, y, color="#257de0", lw=2); ax.plot(x, y, "o", ms=8, color="#257de0", mec="white", mew=2)
b = L["home"]; ax.plot([1.5, 1.5], b[1:], color="#f47230", lw=1.2); ax.plot(1.5, 100 * b[0], "o", ms=10, color="#f47230", mec="white", mew=2); ax.annotate(f"Backs off to its start first: {100*b[0]:.0f}%", (1.5, 100 * b[0]), xytext=(12, 0), textcoords="offset points", va="center")
ax.annotate(f"Carries straight on: {y[x.index(1.5)]:.0f}%", (1.5, y[x.index(1.5)]), xytext=(8, -20), textcoords="offset points"); ax.annotate(f"{y[x.index(.5)]:.0f}% at half a second", (.5, y[x.index(.5)]), xytext=(10, 4), textcoords="offset points")
ax.axhline(never, color=SOFT, lw=1.5, ls=(0, (4, 2.7))); ax.text(3.05, never + 2, f"Never asks: {never:.0f}%", ha="right", color=SOFT); ax.set_xlim(0, 3.08); ax.set_ylim(0, 104); ax.set_yticks([0, 25, 50, 75, 100]); clean(ax, "y"); ax.set_xlabel("When the answer arrives, seconds after the arm starts moving"); ax.set_ylabel("Did the task that was meant (%)")
ax.set_title("Ask before moving, or back off when the answer comes", loc="left", fontsize=13, fontweight="bold", pad=14); fig.savefig("docs/answers.png", dpi=170, bbox_inches="tight", facecolor="white")

if pathlib.Path("results/backoff.json").exists():
    B = json.load(open("results/backoff.json")); W = [("straight", "Carries straight on"), ("open", "Opens its hand"), ("lift", "Opens and rises"), ("home", "Opens, rises, goes back to its start")][::-1]; C = [("25", "Corrected after 1.25 s", "#257de0", .17), ("60", "Corrected after 3 s", "#f47230", -.17)]
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    for s, _, c, o in C:
        for i, (w, _) in enumerate(W): v, a, b = B[s][w]; ax.barh(i + o, v, height=.3, color=c); ax.plot([a, b], [i + o] * 2, color=INK, lw=1.2); ax.text(b + 1.5, i + o, f"{v:.0f}%", va="center", fontsize=10)
    ax.set_yticks(range(4), [n for _, n in W], color=INK); ax.set_xlim(0, 104); ax.set_xticks([0, 25, 50, 75, 100]); clean(ax, "x"); ax.set_xlabel("Did the new task (%), with 95% interval over 90 task pairs")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c, _ in C], [n for _, n, _, _ in C], loc="lower left", bbox_to_anchor=(-.02, 1), ncol=2, frameon=False, fontsize=10, handlelength=1, handleheight=1)
    ax.set_title("Changing the task halfway: going back to the start fixes most of it", loc="left", fontsize=13, fontweight="bold", pad=34); fig.savefig("docs/backoff.png", dpi=170, bbox_inches="tight", facecolor="white")
