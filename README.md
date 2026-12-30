# A Theory-Agnostic Approach to Theory-Lemma Enumeration in SMT - Experimental Evaluation

This repository contains the experimental evaluation for the following paper.

[1] E. Civini, G. Masina, G. Spallitta, and R. Sebastiani,
[“Beyond Eager Encodings: A Theory-Agnostic Approach to Theory-Lemma Enumeration in SMT”](https://doi.org/10.1007/978-3-032-32589-1_18),
IJCAR 2026.

To reproduce the published experiments, use the
[ijcar-2026 tag](https://github.com/ecivini/tlemmas-enumeration-testbench/tree/ijcar-2026)
and follow its README.

This branch also evaluates additional unpublished algorithms.

## Installation

From the repository root, install the locked dependencies with uv and install
MathSAT through PySMT. Keep the environment active for the commands below.

```bash
uv sync --locked
source .venv/bin/activate
pysmt-install --msat
```

Checking lemmas also requires TabularAllSAT. Build it once and set
`TABULARALLSAT_PATH` in each shell used for checking.

```bash
git clone https://github.com/giuspek/tabularAllSAT.git
(cd tabularAllSAT/cdcl-vsads && ./configure && make)
export TABULARALLSAT_PATH="$PWD/tabularAllSAT/cdcl-vsads/solver"
```

## Configuration

Run `scripts/benchmark_controller.py` from the repository root so it reads
`config.yaml` there. To create a configuration, copy the template.

```bash
cp config.yaml.example config.yaml
```

The controller requires every key below, including both checker settings.
Leave the two lemma directories empty while generating T-lemmas.

```yaml
# Resource limits
memory: 16384 # Address space per process in MiB (16 GiB)
timeout: 3600 # Time limit per instance in seconds (1 hour)

# Parallelism
processes: 1 # Instances to run concurrently
allsmt_processes: 14 # All-SMT workers per instance for parallel enumeration

# Input directories to search for problem.smt2
benchmarks:
  - "data/benchmark/planning/h3/Painter"

# Checker inputs
tlemmas_dir: "" # Run directory containing the T-lemmas to check
gt_tlemmas_dir: "" # Optional projected run for model count comparisons

# Checker parallelism
tlemmas_check_parallel_workers: 4 # AllSAT workers per instance
# Number of projected variables used to split the work into partial models
tlemmas_check_num_projected_vars_per_partial_model: 10

# Parent directory for all runs
results: "results/"
```

## Benchmark structure

Each directory in `benchmarks` is the root of a benchmark collection.
The controller searches each root recursively for problem instances named `problem.smt2`.
An instance can also have a `queries/` directory beside `problem.smt2`.
Generation and checking both collect atoms from `problem.smt2` and every
`queries/*.smt2` file. The query formulas are never asserted.

## Generating T-lemmas

Use a distinct run name for each algorithm.

```bash
# baseline enumerates total assignments sequentially with MathSAT.
python3 scripts/benchmark_controller.py baseline tlemmas_gen --solver sequential

# parallel splits the search into subproblems and solves them in parallel.
python3 scripts/benchmark_controller.py parallel tlemmas_gen --solver parallel

# projected restricts parallel enumeration to assignments over theory atoms.
python3 scripts/benchmark_controller.py projected tlemmas_gen --solver parallel --projection

# partitioned groups theory atoms by shared variables and enumerates each group.
python3 scripts/benchmark_controller.py partitioned tlemmas_gen --solver parallel --partition
```

Parallel enumeration uses partial All-SMT to split the search by default.
Use `--parallel-divide-strategy projection` to split by projected enumeration.
The separate `--projection` flag projects onto theory atoms.
Partitioning already uses theory atoms.
With `--partition`, add `--partition-find-components` to restrict each partition
to relevant conjuncts or `--partition-share-tlemmas` to reuse learned lemmas
across partitions.

With `results: "results/"`, the `baseline` run writes the lemmas and statistics
for each instance under `results/baseline/`. Each instance keeps its path
relative to the configured Painter directory.

```text
results/baseline/
├── 3_1/
│   ├── tlemmas.smt2
│   └── logs.json
└── 3_2/
    ├── tlemmas.smt2
    └── logs.json
```

Rerun the same command to resume an interrupted run. The controller skips
any instance whose output directory already contains `logs.json`. Use a new
run name when changing settings to avoid reusing earlier results.

## Checking T-lemmas

To check the baseline lemmas, first generate the `baseline` and `projected`
runs above using the same benchmark roots. Then update `config.yaml`.

```yaml
tlemmas_dir: "results/baseline"
gt_tlemmas_dir: "results/projected"
```

The checker counts satisfying assignments of the Boolean abstraction of the
problem and its lemmas. Like projected generation, it projects onto the
distinct normalized theory atoms from the problem and its queries. This
includes atoms that occur only in queries and excludes atoms introduced
only by lemmas.

For each matching instance, including those with queries, the checker compares
that count with the top-level `Total models` in the `projected` run's `logs.json`.

Leave `gt_tlemmas_dir` empty to skip the count comparison.

```bash
python3 scripts/benchmark_controller.py check-baseline tlemmas_check
```

The checker writes its own logs under `results/check-baseline/`. Inspect the
controller summary and, if any checks failed, `results/check-baseline/errors.json`.

## Plotting

Plotting requires `pdflatex`. Compare two runs using the timeout in seconds
from `config.yaml`.

```bash
python3 scripts/plots/compare_tlemmas_generation_time.py \
  --data results/baseline Baseline tab:blue \
  --data results/parallel Parallel tab:orange \
  --timeout 3600 --out-dir plots/comparison
```
