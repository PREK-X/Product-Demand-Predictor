"""Make outputs/demo_examples.csv: about 150 REAL products from the test split (never seen in training).

Run once, in the same folder as the notebook:   python make_demo_examples.py
Needs: amz_uk_processed_data.csv (the Kaggle file), outputs/models/*.joblib, outputs/test_predictions.npz

It repeats the notebook's cleaning and split exactly (same seed), then CHECKS that the XGBoost scores it
computes are the same as the scores saved in test_predictions.npz. If they match, these rows really are
your test rows. If they do not match, it stops and tells you.
"""
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from demand_features import FeatureBuilder, build_base_frame  # noqa: F401

warnings.filterwarnings("ignore")

# ---- same settings as the notebook ----
DATA_PATH = "amz_uk_processed_data.csv"
OUT = Path("outputs")
SEED, SAMPLE_N, THRESHOLD, TEST_SIZE = 42, 200_000, 200, 0.2
PER_CATEGORY_PER_CLASS = 5      # keeps Grocery / Health from filling the list
N_PER_CLASS = 70                # high-demand and not-high-demand examples
N_WRONG = 20                    # extra examples where the Experiment B model is wrong (for honest demos)

ALIASES = {"asin": ["asin"], "title": ["title"], "category": ["categoryname", "category_name", "category"],
           "price": ["price"], "stars": ["stars", "rating"], "reviews": ["reviews", "reviewcount"],
           "bought": ["boughtinlastmonth", "bought_in_last_month"]}

header = pd.read_csv(DATA_PATH, nrows=0).columns.tolist()
lower = {c.lower(): c for c in header}
col = {k: next((lower[o] for o in opts if o in lower), None) for k, opts in ALIASES.items()}
missing = [k for k, v in col.items() if v is None]
if missing:
    sys.exit(f"Columns not found in {DATA_PATH}: {missing}")
df = pd.read_csv(DATA_PATH, usecols=list(col.values()), low_memory=False).rename(columns={v: k for k, v in col.items()})

for c in ["price", "stars", "reviews", "bought"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.drop_duplicates(subset="asin")
df = df[df["price"].notna() & (df["price"] > 0)]
df["title"] = df["title"].fillna("").astype(str)
df["category"] = df["category"].fillna("Unknown").astype(str)
df["bought"] = df["bought"].fillna(0)
df["reviews"] = df["reviews"].fillna(0)
df = df[df["bought"] > 0]
df["high_demand"] = (df["bought"] >= THRESHOLD).astype(int)
if len(df) > SAMPLE_N:
    df = df.sample(n=SAMPLE_N, random_state=SEED)
df = df.reset_index(drop=True)

X_all = build_base_frame(df)
y_all = df["high_demand"].values
X_train, X_test, y_train, y_test = train_test_split(X_all, y_all, test_size=TEST_SIZE, stratify=y_all, random_state=SEED)
print(f"Rows used: {len(df):,} | test rows: {len(X_test):,}")

# ---- check: same rows as the notebook's test set? ----
saved = np.load(OUT / "test_predictions.npz")
if not np.array_equal(saved["y_test"], y_test):
    sys.exit("STOP: y_test does not match test_predictions.npz. The data file or settings differ from the notebook run.")
meta = json.load(open(OUT / "models" / "model_meta.json"))
pipes = {k: joblib.load(OUT / "models" / v["file"]) for k, v in meta["models"].items()}
score = {k: p.predict_proba(X_test)[:, 1] for k, p in pipes.items()}
for k in ("A", "B"):
    diff = float(np.abs(score[k] - saved[f"{k}__XGBoost"]).max())
    print(f"Experiment {k}: biggest score difference vs saved file = {diff:.5f}")
    if diff > 1e-3:
        sys.exit(f"STOP: model {k} scores do not match test_predictions.npz. Do not use this file.")
print("Check passed: these are exactly the notebook's test rows.")

test = df.loc[X_test.index, ["title", "category", "price", "stars", "reviews", "bought", "high_demand"]].copy()
test["score_A"] = score["A"].round(4)
test["score_B"] = score["B"].round(4)
test["pred_A"] = (score["A"] >= meta["models"]["A"]["threshold"]).astype(int)
test["pred_B"] = (score["B"] >= meta["models"]["B"]["threshold"]).astype(int)
test = test[(test["title"].str.len() > 5)]                       # skip empty titles

rng = np.random.default_rng(SEED)
chosen = []
for cls in (1, 0):
    part = test[test["high_demand"] == cls].sample(frac=1, random_state=SEED)
    part = part.groupby("category", group_keys=False).head(PER_CATEGORY_PER_CLASS)
    chosen.append(part.head(N_PER_CLASS))
wrong = test[test["pred_B"] != test["high_demand"]].sample(frac=1, random_state=SEED).head(N_WRONG)
demo = pd.concat(chosen + [wrong]).drop_duplicates().sample(frac=1, random_state=SEED).reset_index(drop=True)
demo.to_csv(OUT / "demo_examples.csv", index=False)

print(f"\nSaved {len(demo)} examples to {OUT / 'demo_examples.csv'}")
print("High-demand:", int(demo['high_demand'].sum()), "| not high-demand:", int((demo['high_demand'] == 0).sum()))
print("Model B correct on this list:", f"{(demo['pred_B'] == demo['high_demand']).mean():.0%}",
      "(this list is built to include some wrong cases, so it is lower than the real accuracy)")
