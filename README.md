# Out-of-Distribution Generalisation in Multimodal Neuroimaging: A Study Using the Reproducible Brain Charts

## Overview

This project began with a result I did not expect. Models that performed well under within-study validation lost much of their accuracy when they were applied to a study they had never seen. Before trying another architecture, I wanted to understand where that failure comes from.

I use brain-age prediction as the test case, on five independent cohorts from the Reproducible Brain Charts (RBC): PNC, HBN, NKI, BHRC and CCNP. Under a leave-one-study-out protocol, each model is trained on four cohorts and tested on the fifth, which it has never seen. A single aggregate score can hide large differences between cohorts, so every held-out study is looked at on its own.

The underlying question is less "which model is best?" than "why do predictive relationships that work in one cohort fail in another?" In particular, how much of the drop comes from variation introduced by data collection (different sites, scanners and acquisition protocols), and how much from the models themselves.

The work was presented as a poster at Deep Learning Indaba 2026.

> **Note:** this repository currently contains a short code sample (leave-one-study-out evaluation with a small MLP, run on synthetic data), not the full project code. The complete pipeline will be released once the manuscript is published.

## What is in this repository

For now this is a small, self-contained example of the evaluation set-up, written so that it can be read and run in a few minutes. The full experiment code will be added once the work is published.

It shows:

- **Leave-one-study-out splits** (`loso_example/splits.py`). Validation people are chosen from the training studies by person, not by row, so repeat sessions never straddle a split.
- **A small MLP regressor** with early stopping on a validation set (`loso_example/model.py`).
- **The evaluation loop** (`loso_example/evaluate.py`). Scaling and the age statistics are learned from training rows only, and results are repeatable for a given seed on a CPU (on a GPU, small differences between runs or cards are normal).
- **A demo on synthetic data** (`examples/run_synthetic_demo.py`) and **tests** (`tests/`).

## Running it

```bash
pip install -r requirements.txt
python -m examples.run_synthetic_demo
pytest
```

It was tested with Python 3.12. The demo makes up five fake studies, each with its own shift, and prints the held-out error for every study in turn. It runs on a CPU in a few seconds.

## Data

This repository contains code only. No participant data or derived data are included. The RBC data are available from the Reproducible Brain Charts project under their data use terms.
