# Targeted Review for AI-Assisted Biodiversity Surveys: Active Continuous-Score Occupancy Modeling (ACORN)

Official codebase for [Targeted Review for AI-Assisted Biodiversity Surveys: Active Continuous-Score Occupancy Modeling](https://neurips.cc/virtual/2026/loc/atlanta/oral/181156) (NeurIPS 2026).

[![Project Page](https://img.shields.io/badge/Project%20Page-grey.svg)](https://arxiv.org/abs/2609.25657) [![arXiv](https://img.shields.io/badge/arXiv-2609.25657-b31b1b.svg)](https://arxiv.org/abs/2609.25657) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/timmh/acorn/blob/main/example/CameraTrapExample.ipynb)

We increasingly use machine learning to label scientific datasets. The models we develop and deploy are improving all the time, but they are not and will likely never be perfect. Mistakes matter, as errors can propagate into our scientific understanding, particularly when systematically biased. Very reasonably, scientists thus review substantial proportions of ML-generated labels to verify or correct mistakes in pursuit of ensuring their scientific findings are not biased by ML. In this work, we focus on helping scientists allocate review effort efficiently and in alignment with their scientific goals. We focus on a specific class of scientists (ecologists) and a specific, widespread, and impactful modeling target (occupancy modeling, which estimates where species are likely to occur, conditioned on environmental factors). We introduce Active Continuous-Score Occupancy Modeling (ACORN), a method that incorporates ML predictions into occupancy models and strategically selects samples for expert review by expected information gain for downstream ecological analysis. Across camera-trap and bioacoustic datasets, our method recovers ecological conclusions close to those obtained from fully human-labeled data, while requiring substantially fewer expert reviews than non-targeted review policies. Our results suggest that ML-assisted scientific workflows should optimize expert effort for downstream inference, rather than for classifier accuracy alone, especially when human review budget is limited.

<img src="./assets/acorn_graphical_abstract.svg" style="width: 100%">

# Usage

## Setup
1. Copy `.env.example` to `.env`, fill in dataset, artifact, cache, and slurm configuration (set `SUBMITIT_DEBUG=1` to disable Slurm)
2. [Configure Google Earth Engine credentials](https://gee-documentation.readthedocs.io/en/latest/getting-started/index.html) to allow you to download environmental variables.
3. Scripts are declared as [uv](https://docs.astral.sh/uv/) script files that declare all of their dependencies and uses uv's `exclude-newer` configuration to improve reproducibility. To use this path, install `uv` and simply run scripts using `./scripts/<name>.py`.
4. Alternatively, you can run each script in your normal Python environment using `python ./scripts/<name>.py`, but you will then have to manage dependencies manually.

## Codebase structure
Shared code and utilities are located in `src/occubed`, individual processing steps can be found in `scripts`, unit tests can be found in `tests`, and documentation can be found in `docs`.

## Reproducing our experiments
1. Preprocess acoustic scores with `scripts/01_preprocess_acoustic.py`.
2. Preprocess iWildCam SpeciesNet scores with `scripts/02_preprocess_iwildcam.py prepare`, `run-shard`, or `submit`.
3. Run single-species experiments with `scripts/03_run_reviews.py` or sweep species with `scripts/03_submit_sweep.py`.
4. Aggregate results with `scripts/04_export_sweep.py`.
5. Produce analyses and figures with `scripts/05_*.py`.

# Cite
In plaintext:

Timm Haucke, Lauren Harrell, Justin Kay, Mary Clapp, and Sara Beery (2026). _Targeted Review for AI-Assisted Biodiversity Surveys: Active Continuous-Score Occupancy Modeling_. NeurIPS 2026. [arXiv:2609.25657](https://arxiv.org/abs/2609.25657)

In BibTeX:
```
@article{acorn,
  title={Targeted Review for AI-Assisted Biodiversity Surveys: Active Continuous-Score Occupancy Modeling},
  author={Haucke, Timm and Harrell, Lauren and Kay, Justin and Clapp, Mary and Beery, Sara},
  journal={arXiv preprint arXiv:2609.25657},
  year={2026}
}
```