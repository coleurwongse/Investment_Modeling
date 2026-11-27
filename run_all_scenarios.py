"""
Run one sim's portfolio (the one imported as `model` below) under every
market scenario and compare them.

Each scenario runs BATCHES batches of RUNS_PER_BATCH simulated paths,
like running the sim BATCHES times. The table shows, per scenario:
    - success rate: the average over the batches, and its standard
      deviation from batch to batch
    - 2033 variable withdrawal: the average over the batches, and its
      standard deviation from batch to batch
    - the standard deviation of the withdrawal from run to run (how
      much one run's withdrawal varies, not how precise the average is)

Every scenario uses the same random numbers (SEED), so differences
between scenarios come from the scenario, not luck.

The paths run through the quarterly sim (quarterly_sim.py), whose
year-end results are identical to the annual sim. Each scenario's five
graphs are saved as separate PNGs in GRAPHS_FOLDER/<scenario>/
(numbered in display order, overwriting existing files), each captioned
"Figure N: ... of our <portfolio> in <scenario>". The table is also saved to
RESULTS_FILE.

Portfolio, policy and scenario settings come from the imported sim.
"""

import csv
import os
import random
import statistics
import warnings

import numpy

# Save graphs to files instead of opening windows.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import monte_carlo_sim_portfolio_v5 as model
import quarterly_sim


# ============================================================
# SETTINGS
# ============================================================

BATCHES = 10
RUNS_PER_BATCH = 1000

# Same seed for every scenario; None = different random numbers each run.
SEED = 2027

# Year the scenario's stress starts (from the sim file unless changed).
SCENARIO_START_YEAR = model.SCENARIO_START_YEAR

GRAPHS_FOLDER = "Graphs"
GRAPH_DPI = 150

RESULTS_FILE = "scenario_results.csv"


# ============================================================
# ONE SCENARIO
# ============================================================

def run_scenario(scenario):
    """
    Run every batch for one scenario. Returns its table row and the
    data for its graphs.
    """

    model.MARKET_SCENARIO = scenario
    model.SCENARIO_START_YEAR = SCENARIO_START_YEAR

    random.seed(SEED)
    numpy.random.seed(SEED)
    rng = random.Random(SEED)

    keys = quarterly_sim.quarters(model)
    values_by_quarter = {key: [] for key in keys}
    stock_pct_by_quarter = {key: [] for key in keys}
    source_totals = {
        year: {source: 0.0 for source in model.RETURN_SOURCES}
        for year in model.tracked_years
    }
    withdrawals = []
    final_values = []
    batch_success_rates = []
    batch_withdrawals = []

    for _ in range(BATCHES):
        successes = 0
        batch = []

        for _ in range(RUNS_PER_BATCH):
            path = quarterly_sim.simulate_quarterly_path(model, rng)

            successes += path["success"]
            batch.append(path["variable_withdrawal"])
            final_values.append(path["final_value"])

            for key in keys:
                values_by_quarter[key].append(path["quarter_values"][key])
                if path["quarter_stock_pct"][key] is not None:
                    stock_pct_by_quarter[key].append(
                        path["quarter_stock_pct"][key]
                    )

            for year, split in path["return_sources"].items():
                for source, amount in split.items():
                    source_totals[year][source] += amount

        batch_success_rates.append(successes / RUNS_PER_BATCH)
        batch_withdrawals.append(statistics.mean(batch))
        withdrawals.extend(batch)

    runs = BATCHES * RUNS_PER_BATCH
    sources_by_year = {
        year: {source: amount / runs for source, amount in totals.items()}
        for year, totals in source_totals.items()
    }

    def spread(values):
        return statistics.stdev(values) if len(values) > 1 else 0.0

    row = {
        "scenario": scenario,
        "success_rate_avg_pct": 100 * statistics.mean(batch_success_rates),
        "success_rate_std_pct": 100 * spread(batch_success_rates),
        "withdrawal_avg": statistics.mean(batch_withdrawals),
        "withdrawal_std": spread(batch_withdrawals),
        "withdrawal_std_per_run": spread(withdrawals),
    }
    graphs = (
        values_by_quarter, stock_pct_by_quarter, withdrawals,
        sources_by_year, final_values,
    )
    return row, graphs


def scenario_label(scenario):
    """"banking_collapse" -> "Banking Collapse"."""
    return scenario.replace("_", " ").title().replace("Us ", "US ")


def save_graphs(scenario, graphs):
    """
    Draw the quarterly sim's graphs and save each one as its own PNG in
    GRAPHS_FOLDER/<scenario>/, named after its title. Returns the folder.
    """

    plt.close("all")

    # With the file-only backend, plt.show() does nothing but warn.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        quarterly_sim.plot_results(model, *graphs)

    folder = os.path.join(GRAPHS_FOLDER, scenario)
    os.makedirs(folder, exist_ok=True)

    # Clear the previous run's images, so a renamed graph doesn't leave
    # its old file behind.
    for name in os.listdir(folder):
        if name.endswith(".png"):
            os.remove(os.path.join(folder, name))

    for order, number in enumerate(plt.get_fignums(), start=1):
        figure = plt.figure(number)
        # Each window is named after its graph's title.
        words = "".join(
            c if c.isalnum() else " "
            for c in figure.get_label().lower().replace("%", " pct ")
        ).split()
        figure.savefig(
            os.path.join(folder, f"{order}_{'_'.join(words)}.png"),
            dpi=GRAPH_DPI
        )

    plt.close("all")
    return folder


# ============================================================
# ALL SCENARIOS
# ============================================================

def main():
    os.makedirs(GRAPHS_FOLDER, exist_ok=True)
    rows = []

    for scenario in model.SCENARIOS:
        print(
            f"\nRunning {scenario_label(scenario)} "
            f"({BATCHES} x {RUNS_PER_BATCH:,} runs)..."
        )
        row, graphs = run_scenario(scenario)
        rows.append(row)
        folder = save_graphs(scenario, graphs)
        print(
            f"  success {row['success_rate_avg_pct']:.2f}% | "
            f"avg withdrawal ${row['withdrawal_avg']:,.0f} | "
            f"graphs saved to {folder}"
        )

    stress_year = (
        f"stress in {SCENARIO_START_YEAR}" if model.SCENARIO_LENGTH == 1
        else f"stress {SCENARIO_START_YEAR}-"
             f"{SCENARIO_START_YEAR + model.SCENARIO_LENGTH - 1}"
    )

    print()
    print("=" * 92)
    print(f"{model.__name__} by scenario ({stress_year}; "
          f"{BATCHES} batches of {RUNS_PER_BATCH:,} runs)")
    print(model.portfolio_title())
    print("=" * 92)
    print(
        f"{'':18s}{'Success Rate':^22s}{'2033 Variable Withdrawal':^52s}"
    )
    print(
        f"{'Scenario':18s}{'Average':>11s}{'Std':>11s}"
        f"{'Average':>14s}{'Std':>12s}{'Std per Run':>16s}"
    )
    print("-" * 92)
    for row in rows:
        print(
            f"{scenario_label(row['scenario']):18s}"
            f"{row['success_rate_avg_pct']:>10.2f}%"
            f"{row['success_rate_std_pct']:>10.2f}%"
            f"{'$' + format(row['withdrawal_avg'], ',.0f'):>14s}"
            f"{'$' + format(row['withdrawal_std'], ',.0f'):>12s}"
            f"{'$' + format(row['withdrawal_std_per_run'], ',.0f'):>16s}"
        )
    print("-" * 92)
    print("std = standard deviation from batch to batch; std per run = how "
          "much a single run's withdrawal varies.")
    print("Variable withdrawals exclude the regular $50k.")

    with open(RESULTS_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: f"{value:.4f}" if isinstance(value, float) else value
                for key, value in row.items()
            })

    print(f"\nTable saved to {RESULTS_FILE}; graphs saved to {GRAPHS_FOLDER}/")


if __name__ == "__main__":
    main()
