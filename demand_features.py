"""Feature code shared by the notebook (training) and app.py (web app).

Keep this file next to the notebook and app.py. The saved models need it to be loaded.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def build_base_frame(d: pd.DataFrame) -> pd.DataFrame:
    """Row-by-row features (no information is learned from other rows, so no leakage risk).

    Needs the columns: title, price, category, stars, reviews (list_price is optional).
    """
    out = pd.DataFrame(index=d.index)
    t = d["title"].fillna("").astype(str)
    out["title_len"] = t.str.len().astype(float)
    out["title_words"] = t.str.split().str.len().fillna(0).astype(float)
    out["title_digits"] = t.str.count(r"\d").astype(float)
    out["title_caps_ratio"] = (t.str.count(r"[A-Z]") / out["title_len"].replace(0, np.nan)).fillna(0.0)

    if "list_price" in d.columns:   # only if the file has a list price (the UK file does not)
        lp = d["list_price"]
        has_discount = lp.notna() & (lp > 0) & (lp > d["price"])
        out["has_discount"] = has_discount.astype(float)
        out["discount_pct"] = np.where(has_discount, (lp - d["price"]) / lp * 100.0, 0.0)

    out["price"] = d["price"].astype(float)
    out["category"] = d["category"]
    out["stars"] = d["stars"]
    out["reviews"] = d["reviews"].astype(float)
    return out


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Features that learn from the data. They are fitted on training data only.

    - price is capped at the 99th percentile (from train) and log-transformed
    - price_vs_cat_median = log(price / median price of the same category), medians from train
    - top 30 categories are one-hot encoded, the rest go to "Other"
    - stars: 0 is kept (it means no reviews); a real empty value is filled with the train median
    - feature_set "B" adds stars and review features
    """

    def __init__(self, feature_set="A", top_k_categories=30, price_cap_quantile=0.99):
        self.feature_set = feature_set
        self.top_k_categories = top_k_categories
        self.price_cap_quantile = price_cap_quantile

    def fit(self, X, y=None):
        self.price_cap_ = float(X["price"].quantile(self.price_cap_quantile))
        capped = X["price"].clip(upper=self.price_cap_)
        self.global_median_price_ = float(capped.median())
        self.cat_median_ = capped.groupby(X["category"]).median().to_dict()
        self.top_cats_ = X["category"].value_counts().head(self.top_k_categories).index.tolist()
        rated = X.loc[X["stars"] > 0, "stars"]
        self.stars_median_ = float(rated.median()) if len(rated) else 4.0
        self.feature_names_ = list(self.transform(X.head(5)).columns)
        self.readable_names_ = [self._readable(n) for n in self.feature_names_]
        return self

    def _readable(self, name):
        if name.startswith("cat_") and name != "cat_other":
            return "category: " + str(self.top_cats_[int(name.split("_")[1])])[:40]
        return name

    def transform(self, X):
        p = X["price"].clip(upper=self.price_cap_)
        cm = X["category"].map(self.cat_median_).fillna(self.global_median_price_)
        out = pd.DataFrame(index=X.index)
        out["log_price"] = np.log1p(p)
        out["price_vs_cat_median"] = np.log(p / cm)
        if "discount_pct" in X.columns:
            out["discount_pct"] = X["discount_pct"]
            out["has_discount"] = X["has_discount"]
        for c in ["title_len", "title_words", "title_digits", "title_caps_ratio"]:
            out[c] = X[c]
        for i, c in enumerate(self.top_cats_):
            out[f"cat_{i}"] = (X["category"] == c).astype(np.int8)
        out["cat_other"] = (~X["category"].isin(self.top_cats_)).astype(np.int8)

        if self.feature_set == "B":
            out["stars_missing"] = X["stars"].isna().astype(np.int8)
            out["stars"] = X["stars"].fillna(self.stars_median_)
            out["log_reviews"] = np.log1p(X["reviews"].fillna(0))
            out["has_reviews"] = (X["reviews"].fillna(0) > 0).astype(np.int8)
        return out.astype(np.float32)
