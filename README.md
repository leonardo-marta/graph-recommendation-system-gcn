# Yelp Graph Recommendation System (GraphSAGE)

Production-style **graph neural network** recommender built on the
[Yelp Academic Dataset](https://www.kaggle.com/datasets/yelp-dataset/yelp-dataset).
Users and businesses form a bipartite graph; review interactions are edges.
A **GraphSAGE** encoder learns node embeddings for **link prediction**
(recommend businesses a user is likely to enjoy).

The dataset is downloaded automatically with **Kaggle Hub** — no manual
`archive/` folder.

## Project structure

```text
graph-recommendation-system-gcn/
├── checkpoints/                  # Saved model weights
├── figures/                      # Optional plots
├── notebooks/
│   └── exploration.ipynb         # EDA + small graph visualization
├── src/
│   ├── download_data.py          # Kaggle Hub download / cache
│   ├── data_loader.py            # Stream JSON, extract interactions
│   ├── graph_builder.py          # Bipartite graph → PyTorch Geometric
│   ├── model.py                  # GraphSAGE + dot-product decoder
│   ├── train.py                  # Training loop + negative sampling
│   └── evaluate.py               # AUC, Precision@K, Recall@K
├── config.py                     # Hyperparameters
└── requirements.txt
```

## Method

1. **Nodes** — users (`[0, U)`) and businesses (`[U, U+B)`).
2. **Edges** — reviews with `stars >= 4` (positive preference).
3. **Split** — random edge split into train / val / test; message passing
   uses **train edges only** to avoid leakage.
4. **Model** — embedding table → GraphSAGE layers → dot-product scores.
5. **Loss** — binary cross-entropy with negative sampling.
6. **Metrics** — ROC-AUC; Precision@K / Recall@K with sampled negatives.

## Setup

```bash
py -3 -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

### Kaggle credentials (one-time)

1. Create a free [Kaggle](https://www.kaggle.com/) account.
2. Open the [Yelp dataset page](https://www.kaggle.com/datasets/yelp-dataset/yelp-dataset)
   and accept the dataset terms.
3. Account → Settings → API → **Create New Token** → place `kaggle.json` in:
   - Windows: `C:\Users\<you>\.kaggle\kaggle.json`
   - macOS / Linux: `~/.kaggle/kaggle.json`

Download / cache only (optional):

```bash
py -3 -m src.download_data
```

Training calls the same helper automatically on first run. The dump is
multi-GB and is cached by Kaggle Hub (not committed to Git).

> Defaults in `config.py` filter a few cities and cap reviews so a laptop
> can train comfortably after the download.

## Train

```bash
# From the project root (downloads data on first run if needed)
py -3 -m src.train

# Smaller / faster experiment
py -3 -m src.train --max-reviews 30000 --epochs 15 --cities Philadelphia

# GPU
py -3 -m src.train --device cuda
```

Checkpoints are written to `checkpoints/best_model.pt` (best validation AUC).

## Explore

```bash
jupyter notebook notebooks/exploration.ipynb
```

## Configuration

Edit `config.py` or pass CLI flags to `src.train`:

| Setting | Default | Meaning |
|---------|---------|---------|
| `CITY_FILTER` | Philadelphia, Tampa, Tucson | Business city subset |
| `MAX_REVIEWS` | 100000 | Cap on loaded review edges |
| `MIN_RATING` | 4.0 | Positive interaction threshold |
| `EMBEDDING_DIM` / `HIDDEN_DIM` | 64 | Model width |
| `EPOCHS` | 30 | Training epochs |
| `K` | 10 | Ranking cutoff |

## Notes for portfolio reviewers

- Dataset fetch is automated with `kagglehub` (cached locally).
- JSON is **streamed** (not fully loaded) to handle large files.
- Cold-start users/businesses are removed via degree filters.
- Evaluation separates **transductive link prediction** (AUC) from
  **ranking** (Precision@K / Recall@K).

## License

Code in this repository is MIT. The Yelp dataset is subject to the
[Yelp Dataset License](https://www.yelp.com/dataset/documentation/main);
do not redistribute the raw JSON files.
