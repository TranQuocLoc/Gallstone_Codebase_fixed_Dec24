"""Main comparison.

Compression versus selection on variables that do not require ultrasound.
Set A leaves out hepatic fat accumulation, which is graded by ultrasonography, and Obesity (%), which is BMI
under a formula that differs between patients. Set B, the main one, also leaves out the body-composition
variables that follow the recording (script 19). The logarithm of the skewed blood tests is the main treatment.
Output: results/tables/main_comparison_*.csv
"""
from common import TABLES, load_data, split_rows, variable_sets
from grid import run_grid, summarize

TREATMENTS = ["log", "unchanged", "Tukey"]


def main():
    variables, outcome = load_data()
    development, _ = split_rows(outcome)
    sets = variable_sets(variables)
    sets = {name: sets[name] for name in ("B (32)", "A (36)")}
    results = run_grid(variables.iloc[development], outcome[development], sets, TREATMENTS)
    summarize(results, "main_comparison", TABLES)


if __name__ == "__main__":
    main()
