"""Report figures, generated from the repository's outputs (does not modify the repository).
Usage: python make_figures.py <path to ie624/out/test>"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = sys.argv[1] if len(sys.argv) > 1 else "../ie624/out/test"
res = json.load(open(os.path.join(d, "results.json")))
inj = json.load(open(os.path.join(d, "inject.json")))["rows"]
os.makedirs("figures", exist_ok=True)


def scatter(points, ylabel, path, title, offsets=None):
    offsets = offsets or {}
    groups = {}
    for name, x, y in points:  # merge configurations that land on the same point
        groups.setdefault((round(x), round(y, 1)), []).append(name)
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    xmax = max(x for x, _ in groups)
    for (x, y), names in groups.items():
        casc = any("cascade" in n for n in names)
        ax.scatter(x, y, s=46, color="#E45756" if casc else "#4C78A8", zorder=3)
        label = " = ".join(names).replace("all except V4 = verify-all", "verify-all (= all except V4)")
        dx, dy, ha = offsets.get(label, (-6, 6, "right") if x > 0.7 * xmax else (5, 4, "left"))
        arrow = dict(arrowstyle="-", color="#999", lw=0.7) if abs(dy) > 25 else None
        ax.annotate(label, (x, y), fontsize=7.5, textcoords="offset points", xytext=(dx, dy), ha=ha,
                    arrowprops=arrow)
    ax.set_xlabel("Verification tokens per question")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


short = lambda n: n.replace("cascade: V1/V2+V4, then V3", "cascade").replace("all four (verify-all)", "verify-all")
pts = [(short(k), v["tokens_per_q"], v["delta"] * 100) for k, v in res["configs"].items() if not k.startswith("S2")]
scatter(pts, "Δ accuracy vs S2 (percentage points)", "figures/fig_natural_cost_benefit.png",
        "Natural errors (59 test questions): only V2 helps; letting V3 correct alone hurts")
names = list(inj[0]["outcomes"])
pts = [(short(n), sum(r["outcomes"][n]["tokens"] for r in inj) / len(inj),
        100 * sum(r["outcomes"][n]["restored"] for r in inj) / len(inj)) for n in names if not n.startswith("S2")]
scatter(pts, "Planted errors corrected (%)", "figures/fig_planted_cost_benefit.png",
        "Planted errors (52): the cascade corrects the most at 73% of verify-all's cost",
        offsets={"cascade": (0, 8, "center"), "all except V2": (0, -16, "center"),
                 "verify-all (= all except V4)": (4, -42, "right")})
print(sorted(os.listdir("figures")))
