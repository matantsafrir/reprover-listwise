# Fine-Tuning ReProver to Reduce Lean Checks

This repository accompanies the project report. It contains the code, dataset, checkpoints, and saved results for the experiments described there.

The project's research question: **Can we fine-tune ReProver to use fewer Lean checks while solving about as many theorems?**

To study this, we construct a dedicated dataset and design two loss functions to fine-tune ReProver’s tactic generator to favor first tactics that lead to verified proofs. We then compare the resulting models across several training settings, measuring how many theorems they solve and how many Lean checks they use.

On 100 held-out theorems, two of the five tested fine-tuned models solved 77 and 75 theorems, compared with 74 for the original model. They used **36.6%** and **43.7%** fewer Lean checks in total, respectively.

## Repository walkthrough

| Where | What you’ll find |
|---|---|
| [Experiment release](https://github.com/matantsafrir/reprover-listwise/releases/tag/experiment-artifacts-v1) | The full labeled dataset and the five checkpoints used in the held-out evaluation |
| [`data/`](data/) | The theorem splits and the configurations for all ten training runs |
| [`reprover_listwise/`](reprover_listwise/) and [`lean/`](lean/) | Code for building the dataset, training the models, and evaluating them, plus the pinned Lean environment |
| [`results/`](results/) and [`figures/`](figures/) | The saved results, training-loss traces, and source for the training plots |
| [Reproduction instructions](#reproduce-the-experiments) | How to rerun the full pipeline or start at training or evaluation with the released files |

## Dataset

The theorems come from a pinned revision of [Mathlib](https://github.com/leanprover-community/mathlib4). The [frozen manifests](data/manifests.json) specify 2,100 training theorems, 100 validation theorems, and 100 test theorems. They preserve the selection used in the report, including its balance across topics and proof lengths. The 600-theorem subset combines the initial 100 and remaining 500 training theorems.

We collected labels only for training theorems. For each one, the original ReProver proposed up to 64 distinct first tactics, and a separate proof search ran from each candidate with a budget of 192 Lean checks. Each record contains the initial proof state, the candidate tactics and their token IDs and scores, and the search outcomes and check counts. Both target vectors are stored for each theorem with at least one successful candidate. There are **450** such theorems in the 600-theorem subset and **1,603** in the full training set.

The [experiment release](https://github.com/matantsafrir/reprover-listwise/releases/tag/experiment-artifacts-v1) contains the complete **2,100-theorem labeled dataset**, the **five checkpoints evaluated on the held-out test set**, and download checksums. The dataset archive includes both targets and all three training collections.

## Saved results

- [Validation results](results/validation.csv) cover the baseline and all ten fine-tuned configurations.
- [Held-out test results](results/held-out-test.json) include the baseline and five selected models, with paired comparisons, solve counts by check budget, and the evaluated weight hashes.
- [Training losses](results/training-loss.csv) record the loss at each optimizer update. The [labeling budget pilot](results/label-budget-pilot.json) records the observations behind the 192-check budget.

The validation CSV records the totals in the report. The test JSON comes from the completed evaluation comparison. To rebuild the two training-loss figures, install LaTeX with `latexmk`, PGFPlots, and the standalone document class. Run `python3 -m reprover_listwise.plot_losses` from the repository root. The PDFs go in `work/figures/`. This uses saved traces and runs without CUDA.

## Reproduce the experiments

The instructions start from the repository root. Use [the released labels](#use-the-released-labels) to start at training, [the released checkpoints](#use-a-released-checkpoint) to start at evaluation, or begin with [label collection](#generate-the-labels) to rerun the full pipeline.

### 1. Set up Python and Lean

The experiments used Linux, Python 3.12, an NVIDIA A100 40 GB per task, PyTorch 2.11.0 with CUDA 12.8, and Transformers 5.24.0. Install Git, `patch`, `curl`, and [Elan](https://github.com/leanprover/elan), and put `lake` on your PATH. Use a shared filesystem for `work/` and `models/` when running on a cluster.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m reprover_listwise.prepare lean
```

Lean 4.33.1 and the Mathlib revision are pinned in [lean/](lean/). Preparation fetches the Lean build cache, compiles the checkers, and reconstructs the frozen theorem manifests from their original source files.

For label collection, training, or baseline evaluation, also download the original [ByT5-small ReProver checkpoint without retrieval](https://huggingface.co/kaiyuy/leandojo-lean4-tacgen-byt5-small). Preparation verifies the original weight hash.

```bash
python -m reprover_listwise.prepare model
```

For the release download commands below, set the URL and fetch the checksum file.

```bash
release=https://github.com/matantsafrir/reprover-listwise/releases/download/experiment-artifacts-v1
mkdir -p work/downloads
curl -fL "$release/SHA256SUMS" -o work/downloads/SHA256SUMS
```

### 2. Obtain the training labels

#### Use the released labels

Download and extract the dataset from the repository root. The archive places the labels under `work/labels/`, where the training command expects them.

```bash
curl -fL "$release/listwise-labels-2100.tar.gz" -o work/downloads/listwise-labels-2100.tar.gz &&
  (cd work/downloads && sha256sum --ignore-missing --check SHA256SUMS) &&
  tar -xzf work/downloads/listwise-labels-2100.tar.gz
```

#### Generate the labels

Each shard uses eight CPU cores and one A100. Submit shards independently if parallel allocations are available.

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

The three collections contain 100, 500, and 1,500 theorems. The extension took about 14.6 A100-hours in total. The collector saves completed records as it goes. Rerun an interrupted shard to finish its missing rows. If the checker produces errors, finish the first pass and rerun the affected shard with `--repair` to retry the recorded errors. This recovered two extension rows in the reported run.

### 3. Train the listwise models

A model ID is `TARGET-THEOREMS-LEARNING_RATE`. The [experiment configuration](data/experiments.json) lists all ten runs. Every run starts from the same released ReProver checkpoint and uses one epoch of AdamW, zero weight decay, and gradient clipping at norm 1. Only theorems with at least one successful candidate produce an update.

Run once for each model you want to train, using one A100 and four CPU cores.

```bash
python -m reprover_listwise.run list-models
python -m reprover_listwise.run train uniform-2100-5e-5
```

Checkpoints and traces go under `work/training/MODEL/`. A 600-theorem run requires the initial and remaining collections. The proportional 2,100-theorem run at `5e-5` took about 42 GPU-minutes.

### 4. Evaluate and compare

#### Use a released checkpoint

Choose a model from `test_models` in [data/experiments.json](data/experiments.json) to reproduce a held-out evaluation directly. The archive places the checkpoint and its run metadata under `work/training/MODEL/`.

```bash
model=uniform-2100-5e-5
curl -fL "$release/$model.tar" -o "work/downloads/$model.tar" &&
  (cd work/downloads && sha256sum --ignore-missing --check SHA256SUMS) &&
  tar -xf "work/downloads/$model.tar"
```

#### Run and compare proof searches

Evaluate each model and the baseline on the same split. Each shard uses one A100, six CPU cores, and one search at a time. Each theorem has a 600-second timeout and up to 64 candidates per explored state. Evaluating one model across both shards used roughly two GPU-hours.

```bash
python -m reprover_listwise.run evaluate test baseline 0
python -m reprover_listwise.run evaluate test baseline 1
python -m reprover_listwise.run evaluate test uniform-2100-5e-5 0
python -m reprover_listwise.run evaluate test uniform-2100-5e-5 1
```

To compare these two completed runs, use their evaluation directories.

```bash
python -m reprover_listwise.compare \
  work/evaluation/test/baseline \
  work/evaluation/test/uniform-2100-5e-5 \
  --output work/evaluation/test/uniform-2100-5e-5-vs-baseline.json
```

For the full validation comparison, run both `validation` shards for the baseline and all ten trained configurations. For the full held-out comparison, run both `test` shards for the baseline and all five `test_models`. Then generate the corresponding comparison.

```bash
python -m reprover_listwise.run compare validation
python -m reprover_listwise.run compare test
```

Each full comparison saves `work/evaluation/SPLIT/comparison.json` with solve counts, total Lean checks, and paired changes relative to the baseline. The archived results are the observations used in the report. Timed searches can yield different check totals on reruns.

## Code and acknowledgments

[`collect.py`](reprover_listwise/collect.py) labels candidates and builds the targets. [`train.py`](reprover_listwise/train.py) computes the listwise loss and updates the model. [`evaluate.py`](reprover_listwise/evaluate.py) runs best-first search and records outcomes. [`compare.py`](reprover_listwise/compare.py) verifies that runs used matching protocols and theorem lists before aggregating them.

The proof search and Lean interaction build on [ReProver](https://github.com/lean-dojo/ReProver) and [LeanDojo](https://github.com/lean-dojo/LeanDojo). The theorem statements and source contexts come from [Mathlib](https://github.com/leanprover-community/mathlib4). Upstream licenses are in [licenses/](licenses/) and the release archives.

Matan Tsafrir designed and ran the experiments. Codex and Claude assisted with implementation, debugging, analysis, and writing. Experiments ran on NYU HPC Cloud Bursting.
