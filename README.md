# Theory-Lemma Enumeration in SMT - Experimental Evaluation

This testbench compares sequential and parallel theory-lemma enumeration
on randomly generated SMT formulas, temporal planning (Painter) and
numeric planning (block-grouping).

## Installation

Extract the source ZIP and the data ZIP for new runs or the results ZIP
for plots. All three extract into `tlemmas-enumeration-testbench-1.0.0/`.

Use [uv](https://docs.astral.sh/uv/) and Git on Linux. MathSAT requires
a C/C++ toolchain, Python headers and GMP development libraries.

```bash
cd tlemmas-enumeration-testbench-1.0.0
uv sync --locked --python 3.12
source .venv/bin/activate
```

## Plot saved results

Install `pdflatex` and run the following command. It adds missing lemma
statistics to the extracted `logs.json` files and writes figures to `plots/`.

```bash
PLOT_LEMMA_STATS=1 ./plot.sh
```

## Enumerate theory lemmas

```bash
pysmt-install --msat
pysmt-install --check
cp config.yaml.example config.yaml
```

### Experimental settings

To reproduce the experiments in the paper, set the following values in `config.yaml`:

```yaml
processes: 1
allsmt_processes: 50
memory: 102400 # 100 GiB
```

Set `benchmarks` and `timeout` according to the benchmark family.

| Family            | `benchmarks`                                    | `timeout` (seconds) |
| ----------------- | ----------------------------------------------- | ------------------: |
| Synthetic         | `["data/benchmark/synthetic"]`                  |                3600 |
| Temporal planning | `["data/benchmark/planning"]`                   |                3600 |
| Numeric planning  | `["data/benchmark/numeric-planning-canonical"]` |               14400 |

Run all five commands below for synthetic and temporal planning benchmarks, and only the last two for numeric planning. Set `family` to the corresponding directory name.

```bash
family=planning
python scripts/benchmark_controller.py test_baseline/$family tlemmas_gen --solver sequential
python scripts/benchmark_controller.py test_divconq/$family tlemmas_gen --solver parallel
python scripts/benchmark_controller.py test_divconq_proj/$family tlemmas_gen --solver parallel --projection
python scripts/benchmark_controller.py test_divconq_proj_part/$family tlemmas_gen --solver parallel --projection --partition
python scripts/benchmark_controller.py test_divconq_proj_part_divbyproj/$family tlemmas_gen --solver parallel --projection --partition --parallel-divide-strategy projection
```

## Check the baseline lemmas

Build TabularAllSAT and set its path in the current shell.

```bash
git clone https://github.com/giuspek/tabularAllSAT.git
(cd tabularAllSAT/cdcl-vsads && ./configure && make)
export TABULARALLSAT_PATH="$PWD/tabularAllSAT/cdcl-vsads/solver"
```

Set the `tlemmas_dir` field in `config.yaml` to configure which set of lemmas
to check.

```yaml
tlemmas_dir: "results/test_baseline/planning"
gt_tlemmas_dir: "results/test_divconq_proj/planning"
```

```bash
python scripts/benchmark_controller.py check-baseline tlemmas_check
```
