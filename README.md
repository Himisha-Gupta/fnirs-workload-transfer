# fNIRS Workload Transfer

**Does masked pretraining improve fNIRS workload decoding when only a small number of participants have labels?**

Himisha Gupta · Independent research portfolio project

I trained a small PyTorch transformer to distinguish low (0/1-back) from high (2/3-back) task load using public Tufts fNIRS recordings. The study uses 64 participants and 95,232 overlapping 30-second windows. The task is a controlled workload benchmark.

![Validation and test AUROC changes at two label budgets](results/auroc_change.png)

## Results

A classifier using only window order reached **99.3% balanced accuracy** on participant-held-out validation. The signal-only logistic baseline reached **62.9%** with participant holdout and **60.2%** when both participants and block positions were held out. I used the stricter design for the transformer comparison.

| Labeled training participants | Validation AUROC change | Test AUROC, scratch | Test AUROC, pretrained | Test AUROC change (paired 95% CI) |
|---|---:|---:|---:|---:|
| 38 | −0.0174 | 0.5892 | 0.6213 | +0.0320 [0.0002, 0.0670] |
| 10 | −0.0084 | 0.5377 | 0.5567 | +0.0190 [0.0001, 0.0381] |

Masked pretraining yielded a small benefit on the reserved test participants, while the validation change was negative at both budgets. The test intervals barely clear zero. The reduced-label test gain was smaller than the full-label gain, and there was one training seed and one reduced-label participant subset. The intervals quantify participant sampling uncertainty conditional on the trained models. See the [research memo](RESEARCH_MEMO.md) for interpretation.

## Experiment design

- Split participants into 38 train, 13 validation, and 13 test before fitting any models.
- For each run, exclude one of four consecutive task-block groups from all training. Evaluate that group on the designated held-out participants.
- Retain every 10th window within each participant and block for the transformer comparison. Fit channel normalization on eligible training signals.
- Compare identical two-layer PyTorch encoders initialized identically. The pretrained version reconstructs four contiguous masked patches before supervised fine-tuning. Both regimes use five supervised epochs. Pretraining uses five epochs.
- In the reduced-label condition, both classifiers use the same 10 labeled training participants. The pretrained encoder can use unlabeled signals from all eligible training participants.
- Report a mean across the four block groups. Paired percentile intervals resample whole test participants across models and blocks (2,000 draws).

## Reproduce

Download the **visual 30-second sliding-window CSVs** from the [Tufts fNIRS2MW dataset page](https://tufts-hci-lab.github.io/code_and_datasets/fNIRS2MW.html#sliding-window-fnirs-data-for-classifiers). Place one CSV per participant under `data/`. Use the same 64 files from the original experiment for exact participant membership. If you have the original Colab output, retain its `outputs/participants.csv` to verify the regenerated manifest against it. A different input cohort generates a different split. Numerical values can vary with dependency versions and hardware.

```bash
python -m pip install -r requirements.txt
python baseline.py data
python experiment.py data --logistic
python experiment.py data --split validation
python summarize.py outputs/validation_predictions.csv
python experiment.py data --split test
python summarize.py outputs/test_predictions.csv
python plot_results.py
```

The scripts run on CPU. In Colab, mount Drive, change into the repository folder, and prefix shell commands with `!`. The plot script renders the reported Colab results in `results/`. Fresh runs write regenerated metrics and predictions to `outputs/`.

| File | Purpose |
|---|---|
| `baseline.py` | Prepare signal windows and evaluate signal and window-order baselines |
| `experiment.py` | Recover task blocks, run logistic regression or train both transformer variants |
| `summarize.py` | Compute per-block metrics and paired bootstrap intervals |
| `plot_results.py` | Recreate the published comparison figure |
| `results/` | Reported aggregate Colab results and figure |

## Data and citation

Huang, Z., Wang, L., Blaney, G., et al. (2021). *The Tufts fNIRS Mental Workload Dataset & Benchmark for Brain-Computer Interfaces that Generalize*. NeurIPS Datasets and Benchmarks. [Dataset and CC BY 4.0 terms](https://tufts-hci-lab.github.io/code_and_datasets/fNIRS2MW.html) · [Paper](https://openreview.net/forum?id=QzNHE7QHhut).

The repository contains code and aggregate metrics. Participant recordings and per-window predictions live outside version control.
