# Fine-Tuning ReProver to Reduce Lean Checks

Can we fine-tune ReProver to use fewer Lean checks while solving about as many theorems? We label the original model's first tactics by whether a search starting with them finds a Lean-verified proof. We train with two targets. The **uniform** target gives every successful candidate equal weight. The **proportional** target preserves their relative weights from the original model.

On the 100 held-out theorems, the uniform models at learning rates of $5\times10^{-5}$ and $10^{-4}$ used **36.6%** and **43.7%** fewer Lean checks, respectively. They solved 77 and 75 theorems, compared with 74 for the original ReProver. Each configuration was trained once.

## Saved results

- [Validation results](results/validation.csv) cover the baseline and all ten fine-tuned models.
- [Held-out test results](results/held-out-test.json) include the baseline and all five selected models, with paired comparisons and solve counts by check budget.
- [Training losses](results/training-loss.csv) record the loss at every optimizer update. [Labeling budget pilot](results/label-budget-pilot.json) records the observations behind the choice of 192 Lean checks.

The validation CSV records the totals in the report. The test JSON comes from the completed evaluation comparison and uses the model IDs below. Historical aggregate results and loss traces can be inspected without CUDA. To rebuild the report's two loss figures, install LaTeX with `latexmk`, PGFPlots, and the standalone document class, then run `python3 -m reprover_listwise.plot_losses`. The PDFs go in `work/figures/`.

## Reproduce the experiments

Run commands from the repository root. The experiments used Linux, Python 3.12, an NVIDIA A100 40 GB per task, PyTorch 2.11.0 with CUDA 12.8, and Transformers 5.24.0. Install Git, `patch`, and [Elan](https://github.com/leanprover/elan) and put `lake` on your PATH. Keep `work/` and `models/` on storage shared across jobs if running on a cluster.

### 1. Set up Python, Lean, and the baseline checkpoint

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m reprover_listwise.prepare lean
python -m reprover_listwise.prepare model
```

Lean 4.33.1 and the Mathlib revision are pinned in [lean/](lean/). Preparation fetches the Lean build cache, compiles the proof checkers, and restores the exact source prefixes from the [frozen manifests](data/manifests.json). The manifests specify 2,100 training theorems, 100 validation theorems, and 100 test theorems. The 600-theorem subset consists of the initial 100 and the remaining 500 training theorems. The frozen splits preserve the selection used in the report, including its balance across Mathlib topics and proof lengths. The baseline is the released [ByT5-small ReProver checkpoint without retrieval](https://huggingface.co/kaiyuy/leandojo-lean4-tacgen-byt5-small). Preparation verifies its weights against the original run's SHA-256.

### 2. Label first tactics

The collector tries up to 64 distinct first tactics per theorem with a separate search of at most 192 Lean checks for each candidate. Use 8 CPU cores and one A100 per shard. Each command is independent and can run in its own allocation.

```bash
for collection in initial remaining; do
  for shard in 0 1; do
    python -m reprover_listwise.run collect "$collection" "$shard" || exit
  done
done
for shard in 0 1 2 3; do
  python -m reprover_listwise.run collect extension "$shard" || exit
done
```

The first two collections contain 100 and 500 theorems. The extension adds 1,500. The original extension took about 14.6 A100-hours in total. The collector saves completed theorems as it goes. Rerun an interrupted shard to finish its missing rows. If the checker produces errors, finish the first pass, then rerun that shard with `--repair` to retry the recorded checker errors. The repaired checker fixed two affected extension rows in the reported run.

### 3. Train the listwise models

A run's ID is `TARGET-THEOREMS-LEARNING_RATE`. The [experiment configuration](data/experiments.json) lists the ten runs. Each starts from the released checkpoint and uses one epoch of AdamW, zero weight decay, and gradient clipping at norm 1. Only theorems with at least one successful candidate produce an update. This yielded 450 and 1,603 updates for the two training set sizes.

Run the following on an A100 with four CPU cores, once for each model you want to train.

```bash
python -m reprover_listwise.run list-models
python -m reprover_listwise.run train uniform-2100-5e-5
```

Checkpoints and traces are saved under `work/training/MODEL/`. The 600-theorem runs only require the initial and remaining collections. A 2,100-theorem run took about 42 GPU-minutes for the proportional model at `5e-5`.

### 4. Evaluate and compare

Evaluate the baseline and the relevant trained models on the same split. Each evaluation task uses one A100, six CPU cores, and one search at a time. Each theorem has a 600-second timeout and up to 64 candidates per explored state. Submit the two shards independently if your cluster can run them at the same time. Evaluating one model across both shards used roughly two GPU-hours.

```bash
python -m reprover_listwise.run evaluate test baseline 0
python -m reprover_listwise.run evaluate test baseline 1
python -m reprover_listwise.run evaluate test uniform-2100-5e-5 0
python -m reprover_listwise.run evaluate test uniform-2100-5e-5 1
```

For the full validation comparison, run both `validation` shards for the baseline and all ten model IDs. For the held-out comparison, run both `test` shards for the baseline and the five IDs listed under `test_models` in [data/experiments.json](data/experiments.json). Once the relevant shards have completed, generate the table inputs.

```bash
python -m reprover_listwise.run compare validation
python -m reprover_listwise.run compare test
```

Each comparison saves `work/evaluation/SPLIT/comparison.json` with solve counts, total Lean checks, and paired changes relative to the baseline. Timed search can produce different check totals across reruns. The archived results above are the observations used in the report.

## Code and acknowledgments

[`collect.py`](reprover_listwise/collect.py) labels candidates and builds the two targets. [`train.py`](reprover_listwise/train.py) computes the listwise loss and updates the model. [`evaluate.py`](reprover_listwise/evaluate.py) runs best-first search and records its outcomes. [`compare.py`](reprover_listwise/compare.py) verifies that runs used matching protocols and theorem lists before aggregating them.

The proof search and Lean interaction build on [ReProver](https://github.com/lean-dojo/ReProver) and [LeanDojo](https://github.com/lean-dojo/LeanDojo). The theorem statements and source contexts come from [Mathlib](https://github.com/leanprover-community/mathlib4). Upstream license texts are in [licenses/](licenses/).

Matan Tsafrir designed and ran the experiments. Codex assisted with implementation, debugging, analysis, and writing. Experiments ran on NYU HPC Cloud Bursting.
