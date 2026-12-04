# Credit Card Fraud – Anomaly Detection without Labels

Unsupervised detection of credit card fraud: anomaly detectors rank transactions
by how unusual they are, **without using the fraud label for training**. The
label is used only to evaluate them as a review queue.

## Problem
Card fraud is rare (0.17% of transactions) and constantly changing, so labeled
examples are scarce. A fraud team can only review a limited number of
transactions per day and needs a **ranked list** of the most suspicious ones.

**Business question:** *If the fraud team can review only k transactions, which
ones should they look at first, and how many frauds would they catch without
ever having seen a labeled example?*

## Dataset
[Credit Card Fraud Detection (ULB, via Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud):
284,807 transactions by European cardholders over two days in September 2013;
492 frauds. `V1`–`V28` are PCA components of confidential original features;
`Time` and `Amount` are untransformed.

After removing 1,081 duplicates: **283,726 transactions, 473 frauds (0.167%)**.

Most frauds sit in the tails of a few components, far from the narrow peak of
normal transactions. This is what makes anomaly detection plausible here:

![Top components separating fraud from normal](images/eda_top_components.png)

## Approach
- **Features:** `V1`–`V28` + `log(1 + Amount)`, standardized (fit on train only).
- **Time-based split:** first 70% of transactions to fit, last 30% to evaluate
  (85,118 transactions, 107 frauds).
- **Detectors:** Isolation Forest, Local Outlier Factor (novelty mode),
  PCA distance (Mahalanobis in the reduced space) and PCA reconstruction error.
- **Metrics:** precision@k, recall@k and PR-AUC. Accuracy is meaningless at
  0.17% fraud.
- **No tuning with labels:** hyperparameters come from defaults and label-free
  rules (e.g., 90% explained variance for PCA).

## Results

| Model | PR-AUC | Frauds in top 500 | Frauds in top 1,000 |
|---|---|---|---|
| PCA distance | **0.040** | 20 (18.7%) | **57 (53.3%)** |
| Isolation Forest | 0.036 | **22 (20.6%)** | 54 (50.5%) |
| PCA reconstruction | 0.007 | 7 (6.5%) | 16 (15.0%) |
| LOF | 0.003 | 5 (4.7%) | 8 (7.5%) |
| Random | 0.001 | 0 | 0 |

- Reviewing the top **1,000** transactions (1.2% of the test set) catches **about
  half of all frauds**; reviewing **5,000** (6%) catches **about 85%**.
- Best precision is about 5–7% (1 fraud every 14–20 alerts), **40–55× random**.

![Recall by review budget](images/recall_at_k.png)

![Precision-recall curves](images/pr_curves.png)

## Key findings
1. **Anomaly ≠ fraud.** The most extreme transactions are large legitimate
   purchases (up to $25,691) or tiny charges; no detector finds a fraud in its
   first ~150 alerts. Removing `Amount` doesn't fix it, because amount information
   is already encoded in several PCA components.

   ![Isolation Forest score distribution](images/isolation_forest_scores.png)

2. **PCA learned the fraud direction without labels.** Training frauds move
   together across V14, V17, V12 and V10; that correlation became a main component,
   and PC2 alone separates about three quarters of the frauds in a 2D projection.

   ![Test transactions on the first two principal components](images/pca_2d_projection.png)

3. **LOF fails because of masking.** 58% of a fraud's nearest neighbors are other
   frauds (vs 0.19% expected): frauds form small dense clusters, so they look
   locally normal.
4. **About a quarter of frauds are indistinguishable** from normal transactions
   in this feature space.
5. **Fraud is concentrated at night:** the fraud rate reaches 1.45% when
   legitimate activity is lowest (vs 0.17% overall), and card testing shows up
   as spikes at $0–$1.

## Project structure
```
├── data/                      # creditcard.csv (not included, download from Kaggle)
├── images/                    # charts used in this README
├── detectionCCfraude.ipynb    # full analysis
├── requirements.txt
└── README.md
```

## How to run
1. Download `creditcard.csv` from Kaggle and place it in `data/`.
2. `pip install -r requirements.txt`
3. Open the notebook and update `base_path` if needed.

## Next steps
This project simulates a **cold start**: no labels, no customer history and
anonymized features. Production fraud systems work differently. They rely mainly
on supervised models trained on confirmed fraud (chargebacks, customer reports),
compare each transaction with **the customer's own history** (velocity, location,
device, merchant), and combine several layers: rules, supervised scoring,
anomaly detection for new patterns, network analysis and step-up authentication.
Within that setup, this project's detectors fit as the layer that flags
patterns not seen before.

- Combine Isolation Forest and PCA distance by rank averaging.
- Route very large transactions to a separate review queue.
- Move to a semi-supervised setup as analysts confirm alerts.
- Add customer-level features (spending profile, velocity) on a dataset with
  customer IDs, so anomalies are measured against each customer's own behavior.
- Exploit fraud clustering (seen in the LOF diagnostic) with graph or
  cluster-based methods instead of fighting it.
