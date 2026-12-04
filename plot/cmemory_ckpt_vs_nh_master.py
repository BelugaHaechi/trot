import json
import pandas as pd
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

plt.rcParams["font.family"] = "Noto Sans"

csv_original = Path('jobs/ckpt-vs-nh-comp.csv')
csv_optimized = Path('jobs/ckpt-vs-nh-comp-y1-scf-prop.csv')

df_original = pd.read_csv(csv_original)
df_optimized = pd.read_csv(csv_optimized)

nh = np.sort(np.union1d(
    df_original["nH"].unique(),
    df_optimized["nH"].unique(),
))


def load_mem(df):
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

        except (OSError, ValueError, KeyError) as e:
            print(f"Failed: {row['workdir']}: {e}")

    return mem


mem_original = load_mem(df_original)
mem_optimized = load_mem(df_optimized)

series = {
    "None": mem_original["None"],
    "CSR400": mem_original["CSR400"],
    "CE50": mem_original["CE50"],
    "CSR400-Y1SP": mem_optimized["CSR400"],
    "CE50-Y1SP": mem_optimized["CE50"],
}

labels = {
    "None": "No checkpointing",
    "CSR400": "Checkpointing, before optimization (interval = 400) ",
    "CE50": "Checkpointing, optimized interval = 50",
    "CSR400-Y1SP": "Checkpointing, optimized components",
    "CE50-Y1SP": "Checkpointing, with all optimizations",
}

styles = {
    "None":     ("darkred", 0.85),
    "CSR400":   ("#174578", 1.0),
    "CE50":     ("#df7500", 0.85),
    "CSR400-Y1SP":     ("#6096c4", 1.0),
    "CE50-Y1SP": ("#fa9b28", 1.0),
}

fig, ax = plt.subplots(figsize=(8, 4.3))

for name, y in series.items():
    color, alpha = styles[name]

    ax.plot(
        nh, y, "o-",
        color=color,
        alpha=alpha,
        markersize=4,
        linewidth=2,
        label=labels[name],
    )

    exponent = np.log(y[-1] / y[-2]) / np.log(nh[-1] / nh[-2])

    ax.annotate(
        rf"$N^{{{exponent:.2f}}}$",
        xy=(nh[-1], y[-1]),
        xytext=(8, 0),
        textcoords="offset points",
        color=color,
        fontsize=10,
        va="center",
        annotation_clip=False,
    )

# Reference cubic scaling
x_ref = np.array([32, 128])
y_ref = 800 * (x_ref / 32)**3

ax.plot(
    x_ref, y_ref,
    "--",
    color="gray",
    linewidth=1.2,
    alpha=0.7,
)
ax.annotate(
    r"$N^3$",
    xy=(x_ref[-1], y_ref[-1]),
    xytext=(5, 0),
    textcoords="offset points",
    color="gray",
    fontsize=10,
    va="center",
)

ax.set_xlabel("Number of hydrogen atoms")
ax.set_ylabel("Memory usage, predicted (GiB)")
ax.set_xscale("log", base=2)
ax.set_yscale("log")

ax.set_xticks(nh)
ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:,g}"))

ax.set_xlim(nh[0] / 1.2, nh[-1] * 1.7)

ax.grid(alpha=0.2)
ax.set_axisbelow(True)

ax.legend(
    loc="upper left",
    frameon=False,
    fontsize=9,
)

fig.savefig(
    "plot/cmemory-ckpt-vs-nh-master.png",
    dpi=300,
    bbox_inches="tight",
)

# Print memory requirements and effective scaling exponents
for name, y in series.items():
    print(f"\n{name}:")
    print(np.array2string(
        y,
        formatter={"float_kind": lambda x: f"{x:10.5g}"},
        max_line_width=200,
    ))

    exponents = np.diff(np.log(y)) / np.diff(np.log(nh))
    print("Effective exponents:", np.round(exponents, 3))

# Cumulative memory reduction
best = series["CE50-Y1SP"]

for name in ["None", "CSR400", "CE50"]:
    baseline = series[name]

    factor = baseline / best
    reduction = 100 * (1 - best / baseline)

    print(f"\nCompared with {labels[name]}:")
    print("Reduction factor:", np.round(factor, 2))
    print("Reduction (%):  ", np.round(reduction, 4))


# Memory reduction factor relative to uncheckpointed AD
fig, ax = plt.subplots(figsize=(8, 4.3))

baseline = series["None"]

for name, y in series.items():
    color, alpha = styles[name]
    factor = baseline / y
    
    if name == "None":
        continue

    ax.plot(
        nh, factor, "o-",
        color=color,
        alpha=alpha,
        markersize=4,
        linewidth=2,
        label=labels[name],
    )

    ax.annotate(
        rf"${factor[-1]:.3g}\times$",
        xy=(nh[-1], factor[-1]),
        xytext=(8, 0),
        textcoords="offset points",
        color=color,
        fontsize=8,
        va="center",
        annotation_clip=False,
    )

ax.set_xlabel("Number of hydrogen atoms")
ax.set_ylabel("Memory reduction factor, predicted")

ax.set_xscale("log", base=2)
ax.set_yscale("linear")

ax.set_xticks(nh)
ax.set_xticklabels(nh)
ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:,.0f}"))

ax.set_xlim(nh[0] / 1.2, nh[-1] * 1.7)
ax.set_ylim(bottom=0)

ax.grid(alpha=0.2)
ax.set_axisbelow(True)

ax.legend(
    loc="upper left",
    frameon=False,
    fontsize=9,
)

fig.savefig(
    "plot/cmemory-rel-ckpt-vs-nh-master.png",
    dpi=300,
    bbox_inches="tight",
)
