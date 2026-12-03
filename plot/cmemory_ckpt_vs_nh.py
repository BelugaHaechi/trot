import json
import pandas as pd
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit

plt.rcParams["font.family"] = "Noto Sans"

job_csv = Path(sys.argv[1])
df = pd.read_csv(job_csv)

nh = np.sort(df["nH"].unique())
mem = {}
for _, row in df.iterrows():
    # Determine checkpoint strategy
    if row["n_steps_per_ckpt"]:
        name = f"CS{int(row['n_steps_per_ckpt'])}"
    elif row["n_ene_per_ckpt"]:
        name = f"CE{int(row['n_ene_per_ckpt'] * row.get("n_prop_steps", 50))}"
    elif row["do_sr_ckpt"]:
        name = f"CSR400"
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

for name, values in mem.items():
    print(f"{name:>6}: {np.array2string(values, 
        formatter={'float_kind': lambda x: f'{x:8.3g}'}, max_line_width=200)}")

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


def model(n, C, a, b):
    return C + a * n**2 + b * n**3

for name, values in mem.items():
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

    # # Regression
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
ax.set_ylabel("Memory usage, predicted (GiB)")

ax.set_xscale("log", base=2)
ax.set_yscale("log")

ax.set_xticks(nh)
ax.set_xticklabels(nh)
ax.set_xlim(1.7, np.max(nh) * 1.7)

ax.grid(alpha=0.2)
ax.set_axisbelow(True)

# Reference scaling: N^2.5
x_ref = np.array([16, 128])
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
           label="No stepwise checkpointing"),
    Line2D(
        [], [],
        color="steelblue",
        marker="$50$",
        markersize=9,
        markeredgewidth=0,
        linestyle="none",
        label="Checkpoint interval",
    )
]

ax.legend(
    handles=legend_handles,
    loc="upper left",
    bbox_to_anchor=(0.42, 0.99),
    frameon=False,
    fontsize=9,
)

plt.savefig(
    f"plot/cmemory-{job_csv.stem}.png",
    dpi=300,
    bbox_inches="tight",
)

# Scaling regression
print("\nEffective memory scaling exponents:")

for name, values in mem.items():
    y = np.asarray(values, dtype=float)

    exponents = np.diff(np.log(y)) / np.diff(np.log(nh))

    print(f"{name:>6}: {np.round(exponents, 3)}")


# Fit CE memory model: S(T) = LA/T + BT + C
L = 8000

# ce_names = ["CE50", "CE100", "CE200", "CSR400"]
# T = np.array([50, 100, 200, 400], dtype=float)

# somehow CE50 is an outlier, using a lot less memory than expected
# if we exclude it, the remaining 3 are very very linear
# ce_names = ["CE100", "CE200", "CSR400"]
# T = np.array([100, 200, 400], dtype=float)

# ce_names = ["CS1", "CS2", "CS5", "CS10", "CS25", "CS50"]
# T = np.array([1, 2, 5, 10, 25, 50], dtype=float)
ce_names = ["CS5", "CS10", "CS25", "CS50"]
T = np.array([5, 10, 25, 50], dtype=float)

ratios = np.full(len(nh), np.nan)
t_opts = np.full(len(nh), np.nan)

fig_err, ax_err = plt.subplots(figsize=(7, 4))
colors = plt.cm.viridis(np.linspace(0, 0.95, len(nh)))

print("\nCE memory model:")
print(f"{'nH':>5} {'A (MiB)':>12} {'B (MiB)':>12} "
      f"{'C (MiB)':>12} {'B/A':>10} {'T_opt':>10} {'Err (%)':>10}")

for i, n in enumerate(nh):
    y = 1024 * np.array([
        mem[name][i] if name in mem else np.nan
        for name in ce_names
    ])

    valid = np.isfinite(y)

    if valid.sum() < 3:
        continue

    M = 100
    K = n
    N = n // 2
    P = 50

    A = (16 * M * K * N + 24 * M + 24) / 2**20
    Ae = (16 * M * K * N + 17 * M + 24) / 2**20

    def ce_model_fixed(x, B, C):
        T = x
        return L * A / T + L * Ae / P + B * T + C

    params, _ = curve_fit(
        ce_model_fixed,
        T[valid],
        y[valid],
        bounds=(0, np.inf),
    )

    B, C = params

    ratios[i] = B / A
    t_opts[i] = np.sqrt(L * A / B)

    err = 100 * np.max(
        np.abs(ce_model_fixed(T[valid], *params) - y[valid])
        / y[valid]
    )

    print(f"{n:5d} {A:12.5g} {B:12.5g} {C:12.5g} "
          f"{ratios[i]:10.3f} {t_opts[i]:10.3f} {err:10.3f}")

    pred = ce_model_fixed(T[valid], B, C)
    error = 100 * (pred - y[valid]) / y[valid]

    ax_err.plot(
        T[valid], error, "o-",
        color=colors[i],
        markersize=4,
        label=f"H{n}",
    )

ax_err.set_xscale("log")
ax_err.set_xticks(T)
ax_err.set_xticklabels(T.astype(int))

ax_err.set_xlabel("Checkpoint interval")
ax_err.set_ylabel("Relative fitting error (%)")

ax_err.axhline(0, color="gray", linestyle="--")
ax_err.grid(alpha=0.2)
ax_err.set_axisbelow(True)
ax_err.legend(frameon=False, fontsize=9)

# fig_err.savefig(
#     f"plot/cmemory-fit-error-{job_csv.stem}.png",
#     dpi=300,
#     bbox_inches="tight",
# )

# Checkpointing strategy as x-axis
fig, ax = plt.subplots(figsize=(8, 4.3))

cs_T = np.array([1, 2, 5, 10, 25, 50])
ce_T = np.array([50, 100, 200, 400])

cs_names = [f"CS{t}" for t in cs_T]
ce_names = ["CE50", "CE100", "CE200", "CSR400"]

colors = plt.cm.viridis(np.linspace(0, 0.95, len(nh)))

for i, n in enumerate(nh):
    cs_y = np.array([
        mem[name][i] if name in mem else np.nan
        for name in cs_names
    ])

    ce_y = np.array([
        mem[name][i] if name in mem else np.nan
        for name in ce_names
    ])

    color = colors[i]

    ax.plot(
        cs_T, cs_y, "o-",
        color=color,
        markersize=3,
        linewidth=1.5,
        label=f"H{n}",
    )

    ax.plot(
        ce_T, ce_y, "s--",
        color=color,
        markersize=3,
        linewidth=1.5,
    )

ax.set_xscale("log")
ax.set_yscale("log")

ticks = np.union1d(cs_T, ce_T)
ax.set_xticks(ticks)
ax.set_xticklabels(ticks)

ax.set_xlabel("Checkpoint interval")
ax.set_ylabel("Memory usage, predicted (GiB)")

ax.grid(alpha=0.2)
ax.set_axisbelow(True)

handles, labels = ax.get_legend_handles_labels()

handles += [
    Line2D([0], [0], color="gray", marker="o",
           linestyle="-", label="CS"),
    Line2D([0], [0], color="gray", marker="s",
           linestyle="--", label="CE"),
]

ax.legend(handles=handles, frameon=False, fontsize=9, ncol=2)

plt.savefig(
    f"plot/cmemory2-{job_csv.stem}.png",
    dpi=300,
    bbox_inches="tight",
)
