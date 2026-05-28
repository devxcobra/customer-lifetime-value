# Customer Lifetime Value (CLV) Prediction
### UK Online Retail Dataset | ~500K Transactions

---

## What This Project Is About

This notebook works through a practical business problem: given a customer's purchase behavior over 3 months, can we predict which revenue tier they'll fall into over the next 6 months?

The approach is built around **RFM analysis** — a framework that describes customer behavior along three dimensions:
- **Recency** — how recently did they buy?
- **Frequency** — how often did they buy?
- **Monetary** — how much did they spend?

The idea is that these three signals together are a strong indicator of future value. A customer who bought last week, buys regularly, and spends consistently is almost certainly more valuable to retain than someone who made one large purchase a year ago and never came back.

---

## Dataset

**UCI Online Retail Dataset** — download from Kaggle: [https://www.kaggle.com/datasets/vijayuv/onlineretail](https://www.kaggle.com/datasets/vijayuv/onlineretail)

- ~500,000 transactions from a UK-based online retailer
- Covers 01/12/2010 to 09/12/2011
- Filtered to UK-only customers for consistency

> The CSV is not included in this repo due to file size. Download it from the link above and place it in the same folder as the notebook before running.

---

## Project Structure

```
├── Customer_Lifetime_Value_Prediction.ipynb
├── OnlineRetail.csv          ← download separately from Kaggle (link above)
└── README.md
```

---

## Methodology

### Step 1 — Define Time Windows
The dataset is split into two non-overlapping windows:
- **Observation window (Mar–Jun 2011):** used to build features
- **Target window (Jun–Dec 2011):** used to define the prediction label

### Step 2 — RFM Feature Engineering
For each customer in the observation window, I calculate Recency, Frequency, and Revenue. Each dimension is then clustered into 4 tiers using KMeans, and the tiers are summed into a composite `OverallScore` to segment customers into Low, Mid, and High value groups.

### Step 3 — Define the LTV Target
6-month revenue per customer is calculated from the target window. KMeans is used again to group customers into 3 revenue tiers (Low / Mid / High), which becomes the classification label.

### Step 4 — Train a Baseline Model
A baseline XGBoost multiclass classifier is trained on the RFM features to predict which LTV tier a customer falls into.

---

## Results

| Metric | Value |
|---|---|
| Training Accuracy | 0.90 |
| Test Accuracy | 0.85 |

| Segment | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Low-Value | 0.88 | 0.97 | 0.93 | 70 |
| Mid-Value | 0.73 | 0.44 | 0.55 | 18 |
| High-Value | 0.50 | 0.50 | 0.50 | 4 |

**What this means in plain terms:**

The model is quite reliable at identifying Low-Value customers (F1: 0.93) — which makes sense since they make up the majority of the customer base and their RFM patterns are more distinct. In a business context this is actually useful: confidently flagging who *won't* generate much future revenue lets a marketing team deprioritize that group and focus budget elsewhere.

Performance drops for Mid and High-Value tiers, which is expected. These segments are smaller (18 and 4 customers in the test set respectively), so the model has seen fewer examples to learn from. The High-Value result in particular should be taken with a grain of salt — 4 test samples is too few to draw conclusions from.

The gap between training (0.90) and test accuracy (0.85) is moderate, suggesting the model is not badly overfit given how simple it is.

Overall the results support the core hypothesis: RFM behavioral features from a 3-month window do carry meaningful signal about which revenue tier a customer will fall into over the following 6 months.

---

## Libraries Used

- `pandas`, `numpy` — data manipulation
- `scikit-learn` — KMeans clustering, train/test split, evaluation metrics
- `xgboost` — classification model
- `plotly` — interactive visualizations
- `seaborn`, `matplotlib` — static plots

---

## Limitations & Notes

- After filtering to the observation window, the customer base is roughly 900 unique customers — small for an ML model. Results should be treated as a proof-of-concept.
- The `Segment` feature is derived from the same observation window revenue as some of the training features, so there is inherent correlation between features and label.
- This was built as a learning project to understand how behavioral features can be engineered from raw transactional data.
