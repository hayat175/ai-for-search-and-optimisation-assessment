"""Figures for the report and the notebook."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLOURS = {"SA": "#0072B2", "EA": "#D55E00"}
NAMES = {"SA": "Simulated Annealing", "EA": "Evolutionary Algorithm"}


def _finish(fig, path):
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
    return fig


def plot_route(coords, route, title, path=None, names=None):
    """Draw a closed route on the city map."""
    order = list(route) + [route[0]]
    fig, ax = plt.subplots(figsize=(6, 6.4))
    ax.plot(coords[order, 0], coords[order, 1], "-", color="#0072B2")
    ax.scatter(coords[:, 0], coords[:, 1], s=25, color="#333333", zorder=3)
    ax.scatter(*coords[route[0]], s=140, marker="*", color="#D55E00",
               zorder=4, label="start / end")
    if names is not None:
        for index, name in enumerate(names):
            ax.annotate(name.replace("City_", ""), coords[index], fontsize=6,
                        xytext=(2, 2), textcoords="offset points")
    ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_aspect("equal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1))
    return _finish(fig, path)


def plot_convergence(histories, log_every, n_cities, path=None, ax=None):
    """Mean best-so-far distance (+/- 1 sd) against evaluations."""
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(7, 4.2))
    for algorithm in ("SA", "EA"):
        curves = histories[(algorithm, n_cities)]
        x = np.arange(1, curves.shape[1] + 1) * log_every
        mean, std = curves.mean(axis=0), curves.std(axis=0, ddof=1)
        ax.plot(x, mean, color=COLOURS[algorithm], label=NAMES[algorithm])
        ax.fill_between(x, mean - std, mean + std, alpha=0.2,
                        color=COLOURS[algorithm])
    ax.set_xscale("log")
    ax.set_xlabel("Evaluations (log scale)")
    ax.set_ylabel("Best-so-far distance")
    ax.set_title(f"Convergence, {n_cities} cities (mean +/- sd, 30 runs)")
    ax.legend()
    return _finish(ax.figure, path) if own else ax.figure


def plot_convergence_panels(histories, log_every, sizes, path=None):
    """One convergence panel per problem size."""
    fig, axes = plt.subplots(1, len(sizes), figsize=(3.6 * len(sizes), 3.6))
    for ax, n_cities in zip(axes, sizes):
        for algorithm in ("SA", "EA"):
            curves = histories[(algorithm, n_cities)]
            x = np.arange(1, curves.shape[1] + 1) * log_every
            ax.plot(x, curves.mean(axis=0), color=COLOURS[algorithm],
                    label=NAMES[algorithm])
        ax.set_xscale("log")
        ax.set_title(f"{n_cities} cities")
        ax.set_xlabel("Evaluations")
    axes[0].set_ylabel("Mean best-so-far distance")
    axes[0].legend(fontsize=7)
    return _finish(fig, path)


def plot_solution_quality(summary, path=None):
    """Mean route length +/- sd against the number of cities."""
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for algorithm in ("SA", "EA"):
        ax.errorbar(summary["cities"], summary[f"{algorithm}_mean"],
                    yerr=summary[f"{algorithm}_std"], marker="o", capsize=4,
                    color=COLOURS[algorithm], label=NAMES[algorithm])
    ax.set_xticks(summary["cities"])
    ax.set_xlabel("Number of cities")
    ax.set_ylabel("Mean best route distance")
    ax.set_title("Solution quality vs problem size")
    ax.legend()
    return _finish(fig, path)


def plot_runtime(summary, path=None):
    """Mean run time against the number of cities."""
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for algorithm in ("SA", "EA"):
        ax.plot(summary["cities"], summary[f"{algorithm}_runtime_s"],
                marker="o", color=COLOURS[algorithm], label=NAMES[algorithm])
    ax.set_xticks(summary["cities"])
    ax.set_xlabel("Number of cities")
    ax.set_ylabel("Mean run time (seconds)")
    ax.set_title("Run time vs problem size")
    ax.legend()
    return _finish(fig, path)


def plot_boxplots(results, path=None):
    """Distribution of the final distances (robustness), by size."""
    sizes = sorted(results["cities"].unique())
    fig, axes = plt.subplots(1, len(sizes), figsize=(3 * len(sizes), 3.6))
    for ax, n_cities in zip(axes, sizes):
        data = [results[(results["cities"] == n_cities)
                        & (results["algorithm"] == a)]["best_distance"]
                for a in ("SA", "EA")]
        box = ax.boxplot(data, patch_artist=True)
        for patch, algorithm in zip(box["boxes"], ("SA", "EA")):
            patch.set_facecolor(COLOURS[algorithm])
            patch.set_alpha(0.6)
        ax.set_xticks([1, 2], ["SA", "EA"])
        ax.set_title(f"{n_cities} cities")
    axes[0].set_ylabel("Best distance per run")
    return _finish(fig, path)


def plot_tuning(table, parameter, title, path=None, ax=None, log_x=False):
    """Mean +/- sd of the final distance for each value of a parameter."""
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(5, 3.6))
    stats = table.groupby(parameter)["best_distance"].agg(["mean", "std"])
    ax.errorbar(stats.index.astype(str), stats["mean"], yerr=stats["std"],
                marker="o", capsize=4, color="#555555")
    ax.set_xlabel(parameter)
    ax.set_ylabel("Mean distance (20 runs)")
    ax.set_title(title)
    return _finish(ax.figure, path) if own else ax.figure
