"""Publication figures rendered from the retained numerical tables."""
from pathlib import Path
import csv
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent / "results"


def style():
    plt.rcParams.update({"font.size": 11, "axes.labelsize": 11,
                         "axes.titlesize": 11, "xtick.labelsize": 10,
                         "ytick.labelsize": 10, "pdf.fonttype": 42,
                         "ps.fonttype": 42})


def plot_frontiers():
    style()
    with (RESULTS / "eu27_contract_frontiers.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    fig, axes = plt.subplots(3, 1, figsize=(5.4, 7.0), sharex=True,
                             sharey=True, constrained_layout=True)
    settings = {1: ("#1b4965", "o", "-"), 3: ("#36735c", "s", "--"),
                6: ("#aa7714", "D", "-."), 9: ("#a43d3c", "^", ":")}
    for ax, family, panel in zip(axes, ("aligned", "permuted", "opposed"), "abc"):
        for capacity, (color, marker, linestyle) in settings.items():
            group = [r for r in rows if r["alignment"] == family and int(r["K"]) == capacity]
            ax.plot([float(r["budget"]) for r in group],
                    [float(r["public_qualified_service"]) for r in group],
                    marker=marker, markersize=4, linestyle=linestyle,
                    linewidth=1.2, color=color, label=f"K = {capacity}")
        ax.set_title(f"({panel}) {family.capitalize()} private returns", loc="left")
        ax.set_ylabel("Qualified service")
        ax.grid(alpha=.18)
    axes[0].legend(frameon=False, loc="upper right", ncol=2, fontsize=9)
    axes[-1].set_xlabel("Public budget (model units)")
    fig.savefig(RESULTS / "eu27_contract_frontiers.pdf")
    fig.savefig(RESULTS / "eu27_contract_frontiers.png", dpi=200)
    plt.close(fig)


def plot_recovery():
    style()
    with (RESULTS / "recovery_service_paths.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    details = json.loads((RESULTS / "recovery_contract_details.json").read_text())
    fig, ax = plt.subplots(figsize=(5.4, 3.6), constrained_layout=True)
    names = {0.: "Minimum grant", .5: "Intermediate contract", 1.: "Public-service priority"}
    for rec, marker, linestyle in zip(details, ("o", "s", "^"), ("-", "--", "-.")):
        group = [r for r in rows if float(r["theta"]) == rec["theta"]]
        ax.plot([int(r["period"]) for r in group],
                [float(r["qualified_service"]) for r in group],
                marker=marker, markersize=4, linestyle=linestyle,
                label=f"{names[rec['theta']]} (B={rec['budget']:.2f})")
    ax.set_xlabel("Recovery period")
    ax.set_ylabel("Exposure-weighted qualified service")
    ax.set_ylim(.75, 1.01)
    ax.grid(alpha=.18)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.savefig(RESULTS / "recovery_service_paths.pdf")
    fig.savefig(RESULTS / "recovery_service_paths.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    plot_frontiers()
    plot_recovery()
