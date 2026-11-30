import json
import pandas as pd
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit
import re

plt.rcParams["font.family"] = "Noto Sans"

nh = np.array([2, 4, 8, 16, 32, 64])

job_csv = Path(sys.argv[1])

def read_compiled_memory(path):
    with open(path) as f:
        for line in f:
            match = re.search(r"CompiledMemoryStats\((.*?)\)", line)

            if match:
                stats = {
                    key: int(value)
                    for key, value in re.findall(
                        r"(\w+)=(\d+)", match.group(1)
                    )
                }

                total = (
                    stats["argument_size_in_bytes"]
                    + stats["output_size_in_bytes"]
                    + stats["temp_size_in_bytes"]
                    - stats["alias_size_in_bytes"]
                )

                return total / 2**30

    return np.nan

df = pd.read_csv(job_csv)
pss = {}
compiled = {}
for _, row in df.iterrows():
    if row["n_steps_per_ckpt"]:
        name = f"CS{int(row['n_steps_per_ckpt'])}"
    elif row["n_ene_per_ckpt"]:
        name = f"CE{int(row['n_ene_per_ckpt'] * row.get('n_prop_steps', 50))}"
    elif row["do_sr_ckpt"]:
        name = "CSR400"
    else:
        name = "None"

    if name not in pss:
        pss[name] = np.full(len(nh), np.nan)
        compiled[name] = np.full(len(nh), np.nan)

    workdir = Path(row["workdir"])
    i = np.where(nh == row["nH"])[0][0]

    # Measured memory
    try:
        with open(workdir / "memtot.json") as f:
            mem = json.load(f)
            pss[name][i] = mem["peak_pss_gib"]

            # alternative: isolate the afqmc process
            # this removes the cost of RHF in the root process
            # however, this alone doesn't fix the issue of the diff
            # between compiled and measured memory varying wrt N
            # probably bc there are also other non-const stuff
            # hiding in the afqmc proc but outside the compiled fn
            #
            # pss[name][i] = max(mem["process_peak_pss_gib"].values())

    except (OSError, ValueError, KeyError) as e:
        print(f"Failed PSS: {workdir}: {e}")

    # Compiler-estimated memory
    try:
        compiled[name][i] = read_compiled_memory(workdir / ".out")

    except (OSError, ValueError, KeyError) as e:
        print(f"Failed compiled: {workdir}: {e}")


print("\nMeasured PSS (GiB):")
for name, values in pss.items():
    print(f"{name:>6}: {np.round(values, 3)}")

print("\nCompiled memory (GiB):")
for name, values in compiled.items():
    print(f"{name:>6}: {np.round(values, 6)}")

print("\nPSS - compiled memory (GiB):")
for name in pss:
    print(f"{name:>6}: {np.round(pss[name] - compiled[name], 3)}")

styles = {
    "CS1":  ("#df7500", 1.0),
    "CS2":  ("#e67e00", 1.0),
    "CS5":  ("#f59016", 1.0),
    "CS10": ("#ffa638", 1.0),
    "CS25": ("#fa9b28", 1.0),
    "CS50": ("#ed8700", 1.0),

    "CE50":   ("#91bde0", 1.0),
    "CE100":  ("#6096c4", 1.0),
    "CE200":  ("#326da3", 1.0),
    "CE400":  ("#174578", 0.7),

    "CSR400": ("#174578", 1.0),
    "None":   ("darkred", 0.85),
}

hidden = (
    # "None",
    # "CE400",
    # "CS5",
    # "CS25",
)

fig, ax = plt.subplots(figsize=(8, 4.3))
fig.subplots_adjust(right=0.82)
ax2 = ax.twinx()

def model(n, C, a, b):
    return C + a * n**2 + b * n**3

for name, values in pss.items():
    y = np.asarray(values, dtype=float)
    color, alpha = styles[name]

    if name in hidden:
        continue

    ax.plot(
        nh, y, "o-",
        color=color,
        alpha=alpha,
        markersize=3,
        linewidth=2.2 if name == "CS10" else 1.2,
    )

    ax.plot(
        nh, compiled[name], "o--",
        color=color,
        alpha=alpha,
        markersize=3,
        markerfacecolor="none",
        linewidth=1.2,
    )

    ax2.plot(
        nh, pss[name] - compiled[name], "s:",
        color=color,
        alpha=alpha,
        markersize=3,
        markerfacecolor="none",
        linewidth=1.2,
    )

    offsets = {
        # "CS10": (8, -10),
        # "CS25": (8, -6),
        # "CS5":  (8, -1),
        # "CE50": (8,  7),
        # "CS50": (8, 10),
    }
    dx, dy = offsets.get(name, (5, 0))

    ax.annotate(
        name.lstrip("CESR"),
        xy=(nh[-1], y[-1]),
        xytext=(dx, dy),
        textcoords="offset points",
        color=color,
        alpha=alpha,
        fontsize=9,
        va="center",
        annotation_clip=False,
        arrowprops=(
            dict(
                arrowstyle="-",
                color=color,
                alpha=alpha,
                lw=0.8,
                shrinkA=0,
                shrinkB=3,
            )
            if name in offsets else None
        ),
    )

    # Regression
    # params, _ = curve_fit(
    #     model,
    #     nh,
    #     y,
    #     p0=(0.7, 1e-3, 1e-5),
    #     bounds=(0, np.inf),
    #     maxfev=10000,
    # )
    # C, a, b = params
    # print(f"{name:>6}: C={C:.3f}, a={a:.3e}, b={b:.3e}")
    # if b > 0:
    #     print(f"Quadratic-cubic crossover: H{a/b:.1f}")

    # x_fit = np.geomspace(nh[0], nh[-1], 200)

    # ax.plot(
    #     x_fit, model(x_fit, *params),
    #     "--",
    #     color=styles[name][0],
    #     linewidth=1,
    # )

ax.set_xlabel("Number of hydrogen atoms")
ax.set_ylabel("Memory usage (GiB)")

ax.set_xscale("log", base=2)
# ax.set_yscale("log")

ax.set_xticks(nh)
ax.set_xticklabels(nh)
ax.set_xlim(1.7, 100)

ax.grid(alpha=0.2)
ax.set_axisbelow(True)

ax2.set_ylabel("Measured - compiled memory (GiB)")
ax2.set_ylim(0, 2)
ax2.grid(False)

# Reference scaling: N^2.5
x_ref = np.array([16, 32])
y_ref = 1.5 * (x_ref / 16)**2.5

ax.plot(
    x_ref, y_ref,
    "--",
    color="gray",
    linewidth=1.2,
    alpha=0.7,
    label=r"$O(N^{2.5})$",
)


# # Smaller inset in upper-left corner.
# axins = ax.inset_axes((0.07, 0.69, 0.34, 0.28))

# for name, values in pss.items():
#     color, alpha = styles[name]
#     axins.plot(
#         nh, values, "o-",
#         color=color,
#         alpha=alpha,
#         markersize=1.8,
#         linewidth=1,
#     )

# axins.set_xlim(35, 825)
# axins.set_ylim(0, 45)
# axins.set_xticks([50, 400, 800])
# axins.set_yticks([0, 20, 40])
# axins.tick_params(labelsize=9)
# axins.grid(alpha=0.15)
# axins.set_axisbelow(True)

# Legend below inset, also in upper-left region.
legend_handles = [
    Line2D([0], [0], color="darkorange", lw=2,
           label="Checkpoint before sampling"),
    Line2D([0], [0], color="steelblue", lw=2,
           label="Checkpoint after sampling"),
    Line2D([0], [0], color="darkred", lw=2,
           label="No checkpointing"),
    Line2D(
        [], [],
        color="steelblue",
        marker="$50$",
        markersize=9,
        markeredgewidth=0,
        linestyle="none",
        label="Checkpoint interval",
    ),
    Line2D([0], [0], color="black", lw=1.2,
       marker="o", markersize=3,
       linestyle="-", label="Measured PSS"),

    Line2D([0], [0], color="black", lw=1.2,
        marker="o", markersize=3,
        markerfacecolor="none",
        linestyle="--", label="Compiled memory"),
    Line2D([0], [0], color="black", lw=1.5,
        marker="s", markersize=3,
        linestyle=":", label="Memory difference"),
]

ax.legend(
    handles=legend_handles,
    loc="upper left",
    bbox_to_anchor=(0.42, 0.99),
    frameon=False,
    fontsize=9,
)

plt.savefig(
    f"plot/verify-compiled-memory-{job_csv.stem}.png",
    dpi=300,
    bbox_inches="tight",
)

# Scaling regression
print("\nEffective memory scaling exponents:")

for name, values in pss.items():
    y = np.asarray(values, dtype=float)

    exponents = np.diff(np.log(y)) / np.diff(np.log(nh))

    print(f"{name:>6}: {np.round(exponents, 3)}")
