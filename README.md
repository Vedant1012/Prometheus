# Kronos: Diversification as Policy

This repository contains the source code for the RecSys 2026 submission: **Kronos**.

## Requirements

- Python 3.9+
- PyTorch 2.0+
- numpy, pandas, scipy, tqdm
- sentence-transformers

Install dependencies via:
```bash
pip install -r requirements.txt
```

## Datasets

Due to file size constraints, datasets are not included in this repository. Please download them from their official sources and place them in the corresponding `data/` subdirectories.

### 1. MovieLens 1M & 25M
Download from GroupLens: [https://grouplens.org/datasets/movielens/](https://grouplens.org/datasets/movielens/)
- Place ML-1M files in `data/ml-1m/`
- Place ML-25M files in `data/ml-25m/`

### 2. Yelp Open Dataset
Download from Yelp: [https://www.yelp.com/dataset](https://www.yelp.com/dataset)
- Place the Yelp JSON files in `data/yelp/`

## Running the Code

The codebase is split into training and evaluation scripts for each dataset.

### 1. Training Kronos
To train the Kronos model (e.g., on ML-25M):
```bash
python train_kronos.py
```
For ML-1M and Yelp, use the respective scripts (`train_kronos_ml1m.py` and `train_kronos_yelp.py`).

### 2. Training Baselines
Scripts are provided to train the heuristic and learned baselines:
- `train_sasrec_ml25m.py`
- `train_dqn.py`
- `train_airl.py`
- `train_pdpp.py`

### 3. Evaluation
To evaluate models and compute NDCG@10, ILD, Hit Rate, and Coverage:
```bash
python evaluate_fullpop.py
```
For Yelp, use:
```bash
python evaluate_yelp_fullpop.py
```

### 4. Hyperparameter Sweeps & Latency
To reproduce the diversity weight ($\lambda$) and heuristic ($\theta$) sweeps:
```bash
python sweep_heuristics.py
```

To benchmark inference latency (requires PyTorch CPU/GPU setup):
```bash
python measure_latency.py
```

## Architecture

- `src/imitation_learning/generator.py`: The core autoregressive generator network
- `src/imitation_learning/discriminator.py`: The AIRL reward network
- `src/baselines/`: Implementation of baseline models (SASRec, DQN, PDPP, etc.)
- `src/environment/`: The simulation environment for computing state transitions and candidate pools
