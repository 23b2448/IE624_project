"""Generate the quantitative figures of the report from the experiment result files.

Inputs (copied from the project's out/test/ folder into ../data/):
  results.json  - three-system accuracy, ablation configurations (written by `run.py score`)
  inject.json   - planted-error rows (written by `run.py inject`)
Outputs: ../figures/*.pdf

Usage:  python scripts/make_figures.py        (from the report root)
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, FIG = os.path.join(ROOT, "data"), os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
res = json.load(open(os.path.join(DATA, "results.json")))
inj = json.load(open(os.path.join(DATA, "inject.json")))["rows"]

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, RED, GREY, LIGHT = "#3B6EA5", "#C8463D", "#8C8C8C", "#9DB9D6"
SHORT = {"cascade: V1/V2+V4, then V3": "cascade", "all four (verify-all)": "verify-all"}


def short(name):
    return SHORT.get(name, name)


# ---------------------------------------------------------------- Figure: three systems
names = ["S1 baseline", "S2 tool-using agent", "S3 verified agent (cascade)"]
labels = ["S1\nbaseline", "S2\ntool-using\nagent", "S3\nverified agent\n(cascade)"]
sysr = [res["systems"][n] for n in names]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"width_ratios": [1, 1.25]})
acc = [s["accuracy"] * 100 for s in sysr]
err = [[(s["accuracy"] - s["ci"][0]) * 100 for s in sysr], [(s["ci"][1] - s["accuracy"]) * 100 for s in sysr]]
a.bar(range(3), acc, yerr=err, capsize=4, color=[GREY, BLUE, BLUE], width=0.6)
for i, v in enumerate(acc):
    a.text(i, 3, f"{v:.1f}%", ha="center", color="white", fontsize=8.5, fontweight="bold")
a.set_xticks(range(3))
a.set_xticklabels(labels, fontsize=7.5)
a.set_ylim(0, 100)
a.set_ylabel("Answer accuracy (%)")
a.set_title("(a) All 59 test questions, 95% bootstrap CI")
w = 0.36
two = [s["2-step"] * 100 for s in sysr]
three = [s["3+ step"] * 100 for s in sysr]
b.bar([i - w / 2 for i in range(3)], two, w, color=LIGHT, label="2-step questions (n = 20)")
b.bar([i + w / 2 for i in range(3)], three, w, color=BLUE, label="3+ step questions (n = 39)")
for i in range(3):
    b.text(i - w / 2, two[i] + 1.5, f"{two[i]:.0f}", ha="center", fontsize=7.5)
    b.text(i + w / 2, three[i] + 1.5, f"{three[i]:.0f}", ha="center", fontsize=7.5)
b.set_xticks(range(3))
b.set_xticklabels(labels, fontsize=7.5)
b.set_ylim(0, 128)
b.set_ylabel("Answer accuracy (%)")
b.set_title("(b) By number of reasoning steps")
b.legend(frameon=False, fontsize=7, loc="upper center", ncol=2, handlelength=1.2, columnspacing=0.8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_systems.pdf"))
plt.close(fig)


# ---------------------------------------------------------------- scatter helper
def scatter(points, ylabel, fname, title, offsets):
    groups = {}
    for name, x, y in points:
        groups.setdefault((round(x), round(y, 1)), []).append(name)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for (x, y), ns in groups.items():
        label = " = ".join(ns).replace("all except V4 = verify-all", "verify-all (= all except V4)")
        casc = "cascade" in label
        ax.scatter(x, y, s=40, color=RED if casc else BLUE, zorder=3,
                   label="cascade" if casc else None)
        dx, dy, ha = offsets.get(label, (5, 4, "left"))
        ax.annotate(label, (x, y), fontsize=7.3, textcoords="offset points", xytext=(dx, dy), ha=ha,
                    arrowprops=dict(arrowstyle="-", color="#aaa", lw=0.6) if abs(dy) > 20 else None)
    ax.set_xlabel("Verification cost (tokens per question)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.grid(alpha=0.25)
    ax.set_xlim(-150, 3900)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname))
    plt.close(fig)


nat = [(short(k), v["tokens_per_q"], v["delta"] * 100) for k, v in res["configs"].items() if not k.startswith("S2")]
scatter(nat, "Change in accuracy vs S2 (percentage points)", "fig_natural_cost_benefit.pdf",
        "Natural errors (59 test questions)",
        {"all except V2": (-6, 6, "right"), "verify-all (= all except V4)": (-6, 6, "right")})

cfgs = [n for n in inj[0]["outcomes"] if not n.startswith("S2")]
pl = [(short(n), sum(r["outcomes"][n]["tokens"] for r in inj) / len(inj),
       100 * sum(r["outcomes"][n]["restored"] for r in inj) / len(inj)) for n in cfgs]
scatter(pl, "Planted errors corrected (%)", "fig_planted_cost_benefit.pdf",
        "Planted errors (52 correct S2 answers, one error each)",
        {"cascade": (0, 8, "center"), "all except V2": (0, -15, "center"),
         "verify-all (= all except V4)": (4, -40, "right")})

# ---------------------------------------------------------------- Figure: planted errors by type
types = ["scale", "period", "row", "formula"]
show = ["V1 only", "V2 only", "V3 only", "all four (verify-all)", "cascade: V1/V2+V4, then V3"]
colors = [LIGHT, "#C9C9C9", GREY, BLUE, RED]
fig, ax = plt.subplots(figsize=(6.8, 2.9))
bw = 0.16
for j, (cfg, col) in enumerate(zip(show, colors)):
    vals = [100 * sum(r["outcomes"][cfg]["restored"] for r in inj if r["type"] == t) /
            sum(1 for r in inj if r["type"] == t) for t in types]
    ax.bar([i + (j - 2) * bw for i in range(4)], vals, bw, color=col, label=short(cfg))
ax.set_xticks(range(4))
ax.set_xticklabels([f"{t}\n(n = {sum(1 for r in inj if r['type'] == t)})" for t in types])
ax.set_ylabel("Planted errors corrected (%)")
ax.set_ylim(0, 112)
ax.set_title("Correction rate by planted-error type and configuration", loc="left")
ax.legend(frameon=False, fontsize=7.3, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.02))
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_planted_by_type.pdf"))
plt.close(fig)
print(sorted(f for f in os.listdir(FIG) if f.endswith(".pdf")))
