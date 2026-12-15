"""Final model features (S2): basic features + leak-safe extras, all learned on the fit rows only. Used by final_model.ipynb and app.py.

Feature blocks (each can be switched on/off for the ablation):
  base      FeatureBuilder (top-30 categories, capped log price, price vs category median, title stats, B: stars/reviews)
  te        out-of-fold target encoding of brand (first title word) and full category + brand log-frequency
  text_lr   out-of-fold logistic-regression probability (logit) from word 1-2 + char 3-5 TF-IDF of the title
  ordinal   out-of-fold ridge prediction of log(units bought) from the same TF-IDF (uses the binned 50/100/200/... label)
  b_extras  mode B only: reviews vs category median, Bayesian-smoothed stars, stars x log reviews
  raw       the title-word TF-IDF columns (15k sparse) fed straight to LightGBM
Training rows get out-of-fold values (5 folds), so no row ever sees its own label. Other rows use encoders fitted on all fit rows.
"""
import re

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import TargetEncoder

from demand_features import FeatureBuilder

BRAND_RE = re.compile(r"^\W*([a-z0-9][a-z0-9&'\-]*)")


def brand_from_title(titles):
    """First word of the lower-cased title (the brand on most Amazon listings)."""
    s = pd.Series(list(titles), dtype=object).fillna("").astype(str).str.lower()
    return s.str.extract(BRAND_RE, expand=False).fillna("none").to_numpy()


SEED, FOLDS, RARE_MIN = 42, 5, 5


def group_of(f):
    """Which input a feature belongs to (for the app's reasons). Keep in sync with app.py."""
    if f.startswith("cat_") or f in ("category_te",):
        return "category"
    if f in ("log_price", "price_vs_cat_median"):
        return "price"
    if f in ("log_reviews", "has_reviews", "reviews_vs_cat"):
        return "reviews"
    if f in ("stars", "stars_missing", "stars_bayes", "stars_x_reviews"):
        return "stars"
    return "title"          # title stats, brand_*, text_*, raw TF-IDF words


def _clean(titles):
    return [("" if t is None else str(t)) for t in titles]


class S2Features:
    def __init__(self, mode="A", te=True, text_lr=True, ordinal=False, b_extras=False, raw=True,
                 lr_C=1.0, word_max=50_000, char_max=50_000, te_smooth=20.0):
        self.mode, self.te, self.text_lr, self.ordinal, self.b_extras, self.raw = mode, te, text_lr, ordinal, b_extras, raw
        self.lr_C, self.word_max, self.char_max, self.te_smooth = lr_C, word_max, char_max, te_smooth

    # ---------- text ----------
    def _text_matrix(self, titles):
        return sp.hstack([self.word_.transform(titles), self.char_.transform(titles)], format="csr", dtype=np.float32)

    def _brand_cols(self, titles, categories):
        b = brand_from_title(titles)
        b = np.where(pd.Series(b).isin(self.brand_keep_), b, "__rare__")
        return pd.DataFrame({"brand": b, "category": np.asarray(categories, dtype=object)})

    def fit_transform(self, base, titles, y, bought=None, text_matrix=None):
        """Fit on training rows; returns the training matrix with out-of-fold values."""
        titles, y = _clean(titles), np.asarray(y)
        self.fb_ = FeatureBuilder(feature_set=self.mode, top_k_categories=30).fit(base)
        folds = list(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))
        extra, names = [], []
        if self.te:
            brands = brand_from_title(titles)
            counts = pd.Series(brands).value_counts()
            self.brand_keep_ = set(counts[counts >= RARE_MIN].index)
            self.brand_freq_ = counts.to_dict()
            cols = self._brand_cols(titles, base["category"].to_numpy())
            self.te_ = TargetEncoder(target_type="binary", smooth=self.te_smooth,
                                     cv=StratifiedKFold(FOLDS, shuffle=True, random_state=SEED))
            extra.append(self.te_.fit_transform(cols, y))                     # cross-fitted (out-of-fold)
            extra.append(np.log1p(pd.Series(brands).map(self.brand_freq_).fillna(0).to_numpy())[:, None])
            names += ["brand_te", "category_te", "brand_log_freq"]
        if self.text_lr or self.ordinal:
            if text_matrix is None:
                self.word_ = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=self.word_max, sublinear_tf=True,
                                             dtype=np.float32)
                self.char_ = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=self.char_max,
                                             sublinear_tf=True, dtype=np.float32)
                self.word_.fit(titles)
                self.char_.fit(titles)
                text_matrix = self._text_matrix(titles)
            else:                                       # caller passes (word_, char_, matrix) already fitted on these rows
                self.word_, self.char_, text_matrix = text_matrix
            if self.text_lr:
                oof = np.zeros(len(y))
                for a, b in folds:
                    lr = LogisticRegression(C=self.lr_C, solver="liblinear", max_iter=2000).fit(text_matrix[a], y[a])
                    oof[b] = lr.decision_function(text_matrix[b])
                self.lr_ = LogisticRegression(C=self.lr_C, solver="liblinear", max_iter=2000).fit(text_matrix, y)
                extra.append(oof[:, None])
                names.append("text_lr")
                self.text_lr_oof_ = oof
            if self.ordinal:
                target = np.log(np.asarray(bought, dtype=float))
                oof = np.zeros(len(y))
                for a, b in folds:
                    oof[b] = Ridge(alpha=3.0).fit(text_matrix[a], target[a]).predict(text_matrix[b])
                self.ridge_ = Ridge(alpha=3.0).fit(text_matrix, target)
                extra.append(oof[:, None])
                names.append("text_ordinal")
        if self.raw:
            self.tfidf_ = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=5, max_features=15_000,
                                          sublinear_tf=True, dtype=np.float32).fit(titles)
        if self.mode == "B" and self.b_extras:
            lr_ = np.log1p(base["reviews"].fillna(0))
            self.rev_cat_median_ = lr_.groupby(base["category"]).median().to_dict()
            self.rev_global_median_ = float(lr_.median())
            rated = base.loc[base["reviews"] > 0]
            self.stars_prior_ = float(np.average(rated["stars"], weights=None)) if len(rated) else 4.3
            names += ["reviews_vs_cat", "stars_bayes", "stars_x_reviews"]
        self.extra_names_ = names
        self.dense_names_ = list(self.fb_.feature_names_) + names
        return self._assemble(base, titles, np.hstack(extra) if extra else None)

    def _b_extra_cols(self, base):
        rev = base["reviews"].fillna(0).to_numpy(dtype=float)
        lr_ = np.log1p(rev)
        med = base["category"].map(self.rev_cat_median_).fillna(self.rev_global_median_).to_numpy(dtype=float)
        stars = base["stars"].fillna(0).to_numpy(dtype=float)
        bayes = (stars * rev + self.stars_prior_ * 20) / (rev + 20)          # shrink thin ratings towards the prior
        return np.c_[lr_ - med, bayes, bayes * lr_]

    def _assemble(self, base, titles, extra):
        blocks = [self.fb_.transform(base).to_numpy(dtype=np.float32)]
        if extra is not None:
            blocks.append(np.asarray(extra, dtype=np.float32))
        if self.mode == "B" and self.b_extras:
            blocks.append(self._b_extra_cols(base).astype(np.float32))
        D = sp.csr_matrix(np.hstack(blocks))
        if self.raw:
            return sp.hstack([D, self.tfidf_.transform(titles)], format="csr", dtype=np.float32)
        return D

    def transform(self, base, titles):
        titles = _clean(titles)
        extra = []
        if self.te:
            extra.append(self.te_.transform(self._brand_cols(titles, base["category"].to_numpy())))
            extra.append(np.log1p(pd.Series(brand_from_title(titles)).map(self.brand_freq_).fillna(0).to_numpy())[:, None])
        if self.text_lr or self.ordinal:
            T = self._text_matrix(titles)
            if self.text_lr:
                extra.append(self.lr_.decision_function(T)[:, None])
            if self.ordinal:
                extra.append(self.ridge_.predict(T)[:, None])
        extra = np.hstack(extra) if extra else None
        fill = getattr(self, "empty_fill_", None)
        if extra is not None and fill:
            empty = np.array([t.strip() == "" for t in titles])
            if empty.any():                      # no title given: use typical values, not the score of an empty string
                for name, value in fill.items():
                    extra[empty, self.extra_names_.index(name)] = value
        return self._assemble(base, titles, extra)

    def set_empty_title_fill(self, M_fit):
        """Store the fit-row medians of the title-derived features (used when a title is empty)."""
        cols = [c for c in ("brand_te", "brand_log_freq", "text_lr", "text_ordinal") if c in self.extra_names_]
        self.empty_fill_ = {c: float(np.median(M_fit[:, self.dense_names_.index(c)].toarray()))
                            for c in cols}
        return self.empty_fill_


class S2Model:
    """Features + one or more LightGBM boosters (seed average in log-odds)."""
    uses_title = True

    def __init__(self, features, clfs):
        self.features, self.clfs = features, list(clfs)

    @property
    def fb(self):                       # the app reads categories / medians from here
        return self.features.fb_

    def matrix(self, base, titles):
        return self.features.transform(base, titles)

    def _raw(self, M):
        return np.mean([c.predict_proba(M, raw_score=True) for c in self.clfs], axis=0)

    def predict_proba(self, base, titles):
        return 1.0 / (1.0 + np.exp(-self._raw(self.matrix(base, titles))))

    def _contrib(self, base, titles):
        names = self.features.dense_names_
        M, n = self.matrix(base, titles), len(names)
        dense, title = 0.0, 0.0
        for c in self.clfs:
            x = c.booster_.predict(M, pred_contrib=True)
            if sp.issparse(x):
                x = x.tocsc()
                d, t = x[:, :n].toarray(), np.asarray(x[:, n:-1].sum(axis=1)).ravel()
            else:
                d, t = x[:, :n], x[:, n:-1].sum(axis=1)
            dense, title = dense + d / len(self.clfs), title + t / len(self.clfs)
        return names, dense, np.asarray(title).reshape(-1) * np.ones(len(dense))

    def group_contributions(self, base, titles, group_of=group_of):
        names, dense, title = self._contrib(base, titles)
        out = {"title": float(title[0])}
        for nme, v in zip(names, dense[0]):
            out[group_of(nme)] = out.get(group_of(nme), 0.0) + float(v)
        return out

    def mean_abs_groups(self, base, titles, group_of=group_of):
        names, dense, title = self._contrib(base, titles)
        per = {"title": np.array(title, dtype=float)}
        for j, nme in enumerate(names):
            g = group_of(nme)
            per[g] = per.get(g, 0.0) + dense[:, j]
        return {g: float(np.mean(np.abs(v))) for g, v in per.items()}
