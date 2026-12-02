# GridSearchCV and RandomizedSearchCV on the Fruits Dataset

Hands-on hyperparameter tuning with scikit-learn. The notebook compares **KFold cross-validation**, **GridSearchCV** and **RandomizedSearchCV** on a small fruits dataset, using a K-Nearest Neighbors classifier and a Decision Tree classifier.

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Concepts Covered](#concepts-covered)
- [Notebook Walkthrough](#notebook-walkthrough)
- [Results From the Notebook](#results-from-the-notebook)
- [GridSearchCV vs RandomizedSearchCV](#gridsearchcv-vs-randomizedsearchcv)
- [KFold Cross-Validation](#kfold-cross-validation)
- [Getting Started](#getting-started)
- [Repository Structure](#repository-structure)
- [Possible Improvements](#possible-improvements)

## Overview

Every machine learning model has **hyperparameters** (for example `n_neighbors` in KNN or `max_depth` in a decision tree) that are not learned from the data and must be chosen by us. Choosing them by hand is slow and unreliable, so this project automates the search using cross-validation:

1. **KFold**: a manual loop to see exactly how cross-validation works.
2. **GridSearchCV**: tries every combination in a parameter grid.
3. **RandomizedSearchCV**: tries a fixed number of random combinations.

## Dataset

`fruits.csv` is a small classification dataset.

| Column | Type | Description |
|---|---|---|
| `sphericity` | feature | How round the fruit is |
| `weight` | feature | Weight of the fruit |
| `label` | target | Fruit class |

Both features are scaled to the 0-1 range with `minmax_scale`, because KNN is distance based and `weight` would otherwise dominate `sphericity`.

> **Note:** place `fruits.csv` in the same folder as the notebook before running it.

## Concepts Covered

- Train/test split and why a single split is unreliable
- **KFold** cross-validation (manual loop, `cross_val_score`, and as the `cv` argument of the searches)
- **GridSearchCV** with KNN and Decision Tree
- **RandomizedSearchCV** with Decision Tree (`n_iter`, `randint` distributions)
- Reading `cv_results_`, `best_params_`, `best_score_` and `rank_test_score`
- Effect of feature scaling on KNN accuracy
- Comparing the cost of the two search strategies

## Notebook Walkthrough

| Section | What it does |
|---|---|
| 1. Load data and scale features | Reads `fruits.csv`, selects `sphericity` and `weight`, applies Min-Max scaling |
| 2. KFold (manual loop) | 5-fold shuffled KFold; tests `k = 1, 3, ..., 19` for KNN and plots mean accuracy |
| 3.1 GridSearchCV, KNN | 120 combinations (`n_neighbors`, `weights`, `p`, `algorithm`), `cv=4` |
| 3.2 GridSearchCV, Decision Tree | 216 combinations (`criterion`, `splitter`, `max_depth`, `max_leaf_nodes`, `min_samples_split`), default 5-fold |
| 3.3 RandomizedSearchCV, Decision Tree | Same space, only `n_iter=10` combinations, `cv=4` |
| 4. KFold with the search tools | `cross_val_score`, `GridSearchCV` and `RandomizedSearchCV` with a `KFold(n_splits=5, shuffle=True, random_state=42)` object |
| 5. Summary | Grid vs randomized comparison and caveats |

### Search spaces

**KNN (GridSearchCV)**

| Parameter | Values |
|---|---|
| `n_neighbors` | 1, 3, 5, ..., 19 |
| `weights` | `uniform`, `distance` |
| `p` | 1 (Manhattan), 2 (Euclidean) |
| `algorithm` | `ball_tree`, `kd_tree`, `brute` |

**Decision Tree (GridSearchCV and RandomizedSearchCV)**

| Parameter | Values |
|---|---|
| `criterion` | `gini`, `entropy`, `log_loss` |
| `splitter` | `best`, `random` |
| `max_depth` | 1, 3, 5 |
| `max_leaf_nodes` | 2, 5, 10 |
| `min_samples_split` | 2, 5, 10, 15 |

## Results From the Notebook

| Experiment | Folds | Combinations | Total fits | Best result |
|---|---|---|---|---|
| Manual KFold, KNN, `k = 1..19` | 5 | 10 | 50 | Mean accuracy about **98.3%** at `k = 3` (shuffling is random, so values can vary slightly between runs) |
| GridSearchCV, KNN | 4 | 120 | 480 | **98.3%** with `n_neighbors=3`, `weights='distance'`, `p=1`, `algorithm='ball_tree'` |
| GridSearchCV, Decision Tree | 5 | 216 | 1,080 | **100%** with `criterion='log_loss'`, `max_depth=5`, `max_leaf_nodes=10`, `min_samples_split=15`, `splitter='random'` |
| RandomizedSearchCV, Decision Tree | 4 | 10 (sampled) | 40 | Run `model.best_params_` in section 3.3 to see the result |

Observations:

- **Scaling helped KNN.** Without scaling, the average accuracy was about 95%. With Min-Max scaling it rose to about 98%.
- **Many KNN settings tie.** Several combinations share the top mean score of 98.3% (rank 1). `best_params_` returns the first one found, so it is a good choice but not the only good choice.
- **Very small `k` and some `p` values are less stable.** Mean accuracy dips to about 93% for some settings with `p=2`.
- The Decision Tree reaching 100% cross-validated accuracy on such a small dataset should be treated with care (see [Possible Improvements](#possible-improvements)).

## GridSearchCV vs RandomizedSearchCV

| | GridSearchCV | RandomizedSearchCV |
|---|---|---|
| Search strategy | Every combination in the grid | `n_iter` randomly sampled combinations |
| Cost | Grows multiplicatively with each added parameter | Fixed by `n_iter` |
| Best for | Small, well-understood search spaces | Large spaces, or continuous ranges |
| Guarantee | Finds the best point **on the grid** | May miss the best point |
| Example here | 216 combinations x 5 folds = 1,080 fits | 10 combinations x 4 folds = 40 fits |

Rule of thumb: start with RandomizedSearchCV over wide ranges, then refine with a small GridSearchCV around the best region.

## KFold Cross-Validation

KFold splits the data into `K` parts. Each part is used once as the validation set while the other `K-1` parts are used for training. The `K` scores are averaged, which gives a more reliable estimate than a single train/test split.

```python
from sklearn.model_selection import KFold, cross_val_score, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier

kf = KFold(n_splits=5, shuffle=True, random_state=42)

# 1. Score a single model
scores = cross_val_score(KNeighborsClassifier(n_neighbors=3), X, y, cv=kf)
print(scores.mean())

# 2. Use the same splitter inside a hyperparameter search
grid = GridSearchCV(
    KNeighborsClassifier(),
    param_grid={"n_neighbors": range(1, 20, 2), "weights": ["uniform", "distance"], "p": [1, 2]},
    cv=kf,
)
grid.fit(X, y)
print(grid.best_params_, grid.best_score_)
```

Tips:

- Use `shuffle=True` with a fixed `random_state` for reproducible results.
- For classification with imbalanced classes, use `StratifiedKFold`.
- For time-ordered data, use `TimeSeriesSplit` instead of KFold.

## Getting Started

### Requirements

- Python 3.9 or newer
- numpy, pandas, matplotlib, seaborn, scikit-learn, scipy, jupyter

### Run locally

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install numpy pandas matplotlib seaborn scikit-learn scipy jupyter
jupyter notebook GRIDSEARCHCV_AND_RANDOMIZEDSEARCHCV.ipynb
```

Make sure `fruits.csv` is in the same folder as the notebook, then choose **Kernel > Restart & Run All**.

## Repository Structure

```
.
├── GRIDSEARCHCV_AND_RANDOMIZEDSEARCHCV.ipynb   # main notebook
├── fruits.csv                                   # dataset (add this file)
└── README.md
```

## Possible Improvements

- **Avoid data leakage:** scaling is applied to the whole dataset before cross-validation. Put `MinMaxScaler` and the model in a `Pipeline` and pass the pipeline to the search so the scaler is fitted only on training folds.
- **Hold out a final test set:** `best_score_` is the score on the data used for tuning, so it is optimistic. Keep a separate test set for the final evaluation.
- **Use the same `cv` everywhere:** the notebook uses `cv=4` for KNN and the default `cv=5` for the Decision Tree, so scores are not directly comparable. Section 4 shows a single shared `KFold` object.
- **Add `random_state`** to the manual `KFold` loop and to `RandomizedSearchCV` for reproducibility.
- Try other metrics (precision, recall, F1) through the `scoring` argument, and other models such as SVM or Random Forest.

## License

Add a license of your choice (for example MIT).
