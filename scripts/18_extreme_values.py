"""Does the treatment of extreme values change the comparison of compression and selection?

All 38 variables, five treatments. The logarithm of the five skewed blood tests is the main one.
Output: results/tables/extreme_values_*.csv
"""
from common import TABLES, load_data, split_rows, variable_sets
from grid import run_grid, summarize

TREATMENTS = ["log", "unchanged", "Tukey", "1-99 %", "Yeo-Johnson"]


def main():
    variables, outcome = load_data()
    development, _ = split_rows(outcome)
    sets = {"All 38": variable_sets(variables)["All 38"]}
    results = run_grid(variables.iloc[development], outcome[development], sets, TREATMENTS)
    summarize(results, "extreme_values", TABLES)


if __name__ == "__main__":
    main()
