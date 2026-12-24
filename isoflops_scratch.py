# /// script
# dependencies = ["numpy", "matplotlib"]
# ///
"""A3 Section 2.1 practice — fit and extrapolate IsoFLOPs scaling laws."""

import json
from pathlib import Path
from typing import TypedDict

import numpy as np

DATA_PATH = Path(__file__).resolve().parent / "assignment3-scaling/data/isoflops_curves.json"


class Run(TypedDict):
    parameters: int
    compute_budget: float
    final_loss: float


def load_runs(path: Path) -> list[Run]:
    """Return one dictionary per training run, in file order."""
    # TODO 1: Read the JSON array from path and return the records.
    with path.open("r") as f:
        return json.load(f)


def group_by_budget(runs: list[Run]) -> dict[float, list[Run]]:
    """Map each compute budget to all the original records at that budget."""
    # TODO 2: Group the records. Keep every run, including its loss.
    budget_dict = {}
    for run in runs:
        compute_budget = run["compute_budget"]
        if compute_budget in budget_dict:
            budget_dict[compute_budget].append(run)
        else:
            budget_dict[compute_budget] = [run]
            
    return budget_dict


class OptimalConfig(TypedDict):
    compute_budget: float
    n_opt: int
    d_opt: float


def find_optimal_configs(groups: dict[float, list[Run]]) -> list[OptimalConfig]:
    """Return one compute-optimal configuration per budget."""
    # TODO 3: Select the lowest-loss run for each budget.
    # Use its parameter count for n_opt and derive d_opt from C = 6ND.
    # Return a list of dictionaries matching OptimalConfig.
    result = []
    for budget, runs in groups.items():
        min_run = min(runs, key=lambda run: run["final_loss"])
        d_opt = budget / (6 * min_run["parameters"])
        result.append({
            "compute_budget": budget, 
            "n_opt": min_run["parameters"], 
            "d_opt": d_opt
        })
    return result


def fit_power_law(budgets: np.ndarray, values: np.ndarray) -> tuple[float, float]:
    """Return the coefficient and exponent for values ≈ coefficient * budgets**exponent."""
    x = np.log(budgets)
    y = np.log(values)
    # TODO 4: Replace the next line with a linear fit assigning slope and intercept.
    slope, intercept = np.polyfit(x, y, deg=1)
    return float(np.exp(intercept)), float(slope)


def predict_optimal_configs(
    budgets: np.ndarray,
    a: float,
    alpha: float,
    b: float,
    beta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (n_opt, d_opt) arrays with the same shape as budgets."""
    return (a * budgets ** (alpha), b * budgets ** (beta))


def plot_scaling_law(
    budgets: np.ndarray,
    observed: np.ndarray,
    curve_budgets: np.ndarray,
    fitted: np.ndarray,
    ylabel: str,
) -> None:
    """Draw one scaling law using raw values on logarithmic axes."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(layout="constrained")
    ax.set(xscale="log", yscale="log", xlabel="Compute budget (FLOPs)", ylabel=ylabel)
    ax.grid(True, alpha=0.25)

    ax.scatter(budgets, observed, label="Observed optima")
    ax.plot(curve_budgets, fitted, label="Fitted power law")
    ax.legend()


def main() -> None:
    runs = load_runs(DATA_PATH)
    print(f"Loaded {len(runs)} runs")
    print("First run:", runs[0])

    groups = group_by_budget(runs)
    print(f"Found {len(groups)} budgets")
    for budget, records in sorted(groups.items()):
        print(f"{budget:.0e} FLOPs: {len(records)} runs")

    configs = find_optimal_configs(groups)
    print(f"Found {len(configs)} optimal configurations")
    for config in configs:
        print(config)

    budgets = np.array([c["compute_budget"] for c in configs])
    n_opt = np.array([c["n_opt"] for c in configs])
    d_opt = np.array([c["d_opt"] for c in configs])
    a, alpha = fit_power_law(budgets, n_opt)
    b, beta = fit_power_law(budgets, d_opt)
    print(f"N_opt = {a:.5g} * C^{alpha:.5f}")
    print(f"D_opt = {b:.5g} * C^{beta:.5f}")

    targets = np.array([1e23, 1e24])
    predicted_n, predicted_d = predict_optimal_configs(targets, a, alpha, b, beta)
    for budget, n, d in zip(targets, predicted_n, predicted_d):
        print(f"{budget:.0e} FLOPs: {n / 1e9:.2f}B parameters, {d / 1e9:.2f}B tokens")

    import matplotlib.pyplot as plt

    curve_budgets = np.geomspace(budgets.min(), targets.max(), 200)
    fitted_n, fitted_d = predict_optimal_configs(curve_budgets, a, alpha, b, beta)
    plot_scaling_law(budgets, n_opt, curve_budgets, fitted_n, "Optimal model size (parameters)")
    plot_scaling_law(budgets, d_opt, curve_budgets, fitted_d, "Optimal dataset size (tokens)")
    plt.show()


if __name__ == "__main__":
    main()
