import json
import pandas as pd
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams["font.family"] = "Noto Sans"

baseline_csv = Path(sys.argv[1])
job_csv = Path(sys.argv[2])

nh = np.sort(pd.read_csv(baseline_csv)["nH"].unique())


def load_mem(csv_path):
    df = pd.read_csv(csv_path)
    mem = {}

    for _, row in df.iterrows():
        if row["n_steps_per_ckpt"]:
            name = f"CS{int(row['n_steps_per_ckpt'])}"
        elif row["n_ene_per_ckpt"]:
            name = f"CE{int(row['n_ene_per_ckpt'] * row.get('n_prop_steps', 50))}"
        elif row["do_sr_ckpt"]:
            name = "CSR400"
        else:
            name = "None"

        if name not in mem:
            mem[name] = np.full(len(nh), np.nan)

        try:
            with open(Path(row["workdir"]) / "memcomp.json") as f:
                data = json.load(f)

            i = np.where(nh == row["nH"])[0][0]
            mem[name][i] = data["total_size_in_bytes"] / 2**30

        except (OSError, ValueError, KeyError, IndexError) as e:
            print(f"Failed: {row['workdir']}: {e}")

    return mem


baseline = load_mem(baseline_csv)
mem = load_mem(job_csv)

styles = {
    "CS1":    ("#df7500", 1.0),
    "CS2":    ("#e67e00", 1.0),
    "CS5":    ("#f59016", 1.0),
    "CS10":   ("#ffa638", 1.0),
    "CS25":   ("#fa9b28", 1.0),
    "CS50":   ("#ed8700", 1.0),

    "CE50":   ("#91bde0", 1.0),
    "CE100":  ("#6096c4", 1.0),
    "CE200":  ("#326da3", 1.0),
    "CE400":  ("#174578", 0.7),

    "CSR400": ("#174578", 1.0),
    "None":   ("darkred", 0.85),
}

hidden = (
    # "CS1",
    # "CS2",
)

fig, ax = plt.subplots(figsize=(8, 4.3))
fig.subplots_adjust(right=0.82)

for name, values in mem.items():
    if name in hidden or name not in baseline:
        continue

    y = 100 * (1 - values / baseline[name])

    print(f"{name:>6}: {np.array2string(y, 
        formatter={'float_kind': lambda x: f'{x:5.2f}'})}")

    valid = np.isfinite(y)
    if not valid.any():
        continue

    color, alpha = styles[name]

    ax.plot(
        nh, y, "o-",
        color=color,
        alpha=alpha,
        markersize=3,
        linewidth=1.2,
    )

    last = np.flatnonzero(valid)[-1]

    offsets = {
        # "CS10": (8, -10),
        # "CS25": (8, -6),
    }
    dx, dy = offsets.get(name, (5, 0))

    ax.annotate(
        name.lstrip("CESR"),
        xy=(nh[last], y[last]),
        xytext=(dx, dy),
        textcoords="offset points",
        color=color,
        alpha=alpha,
        fontsize=9,
        va="center",
        annotation_clip=False,
    )

ax.set_xlabel("Number of hydrogen atoms")
ax.set_ylabel("Memory reduction (%)")

ax.set_xscale("log", base=2)
ax.set_xticks(nh)
ax.set_xticklabels(nh)
ax.set_xlim(nh[0] / 1.2, nh[-1] * 1.7)
ax.set_ylim(-3, 100)

ax.axhline(0, color="gray", linestyle="--", linewidth=1)

ax.grid(alpha=0.2)
ax.set_axisbelow(True)

legend_handles = [
    Line2D([0], [0], color="darkorange", lw=2,
           label="Checkpoint before sampling"),
    Line2D([0], [0], color="steelblue", lw=2,
           label="Checkpoint after sampling"),
    Line2D([0], [0], color="darkred", lw=2,
           label="No stepwise checkpointing"),
]

ax.legend(
    handles=legend_handles,
    loc="best",
    frameon=False,
    fontsize=9,
)

plt.savefig(
    f"plot/cmemory-reduction-{job_csv.stem}.png",
    dpi=300,
    bbox_inches="tight",
)