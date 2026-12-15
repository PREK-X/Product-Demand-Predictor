"""Web app: will this Amazon UK product be high-demand?

Run:   python app.py      then open  http://127.0.0.1:5000
Needs: outputs/models/ (made by the notebook, section 13) and demand_features.py next to this file.
Optional: outputs/demo_examples.csv (real test-set products) for the "Pick a real product" demo.

What changed compared with the first version (the saved models are the SAME, nothing was retrained):
  - Only 2 or 3 inputs are needed. The product title is optional (the model barely uses it).
  - Hidden inputs get typical values (see DEFAULTS below).
  - Every prediction comes with the reasons behind it (TreeSHAP from XGBoost, no extra package).
  - Demo mode with real test-split products (true answer next to the model answer).
"""
import io
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from flask import Flask, jsonify, request, send_file, send_from_directory

from demand_features import FeatureBuilder, build_base_frame  # noqa: F401  (needed to load the saved models)

BASE = Path(__file__).resolve().parent
import os
S2_DIR = BASE / "outputs" / "models_s2"
# Which models to use: the final model "s2" if it exists, else the "report" models.
# Force the report model with:  MODEL_SET=report python app.py
_DEFAULT_SET = "s2" if (S2_DIR / "s2_meta.json").exists() else "report"
MODEL_SET = os.environ.get("MODEL_SET") or _DEFAULT_SET
MODEL_DIR = {"s2": S2_DIR}.get(MODEL_SET, BASE / "outputs" / "models")
META_FILE = {"s2": "s2_meta.json"}.get(MODEL_SET, "model_meta.json")
MAX_BATCH_ROWS = 50_000

STATIC = BASE / "static" if (BASE / "static" / "index.html").exists() else BASE   # index.html may sit next to app.py
app = Flask(__name__, static_folder=str(STATIC))

if not (MODEL_DIR / META_FILE).exists():
    sys.exit(f"Models not found in {MODEL_DIR}. Run ml_demand_prediction.ipynb (section 13) first.")

if MODEL_SET == "s2":                # the final model needs s2_model.py next to app.py
    from s2_model import S2Features, S2Model  # noqa: F401  (needed to load the S2 models)
META = json.load(open(MODEL_DIR / META_FILE))
MODELS = {}
for key, info in META["models"].items():
    pipe = joblib.load(MODEL_DIR / info["file"])
    if not getattr(pipe, "uses_title", False):
        try:                              # the report model was trained on a GPU; predict on the CPU here
            pipe.named_steps["model"].set_params(device="cpu")
        except Exception:
            pass
    MODELS[key] = pipe
TITLE_MATTERS = MODEL_SET == "s2"


def get_fb(pipe):
    return pipe.fb if getattr(pipe, "uses_title", False) else pipe.named_steps["features"]


_fb = get_fb(MODELS["A"])
CATEGORIES = list(_fb.top_cats_)
TYPICAL_PRICE = {c: round(float(_fb.cat_median_.get(c, _fb.global_median_price_)), 2) for c in CATEGORIES}
OTHER = "Other (not in this list)"

# Values used for inputs the person does not give. Title numbers = medians of the real 10,000-listing sample.
# Stars default = median star rating of rated listings in the training data (stored in the fitted model).
DEFAULTS = {"title_len": 131.0, "title_words": 21.0, "title_digits": 3.0, "title_caps_ratio": 0.14,
            "stars": round(float(_fb.stars_median_), 1)}
TITLE_COLS = ["title_len", "title_words", "title_digits", "title_caps_ratio"]

# These two categories are "high-demand" for almost every listing in our data (99.2% and 92.0% in a random
# 10,000-listing sample). That is partly an artefact of which listings show a sales figure (report, limitation 7).
ARTEFACT_CATEGORIES = {"Health & Personal Care": "99%", "Grocery": "92%"}

REVIEW_BUTTONS = [["None", 0], ["Few (~10)", 10], ["Many (~300)", 300], ["Lots (~3,000)", 3000], ["Huge (~15,000)", 15000]]

EXAMPLES_PATHS = [BASE / "outputs" / "demo_examples.csv", BASE / "demo_examples.csv"]


def load_examples():
    for p in EXAMPLES_PATHS:
        if p.exists():
            ex = pd.read_csv(p)
            need = {"title", "category", "price", "stars", "reviews", "bought", "high_demand"}
            if need.issubset(ex.columns):
                return ex.reset_index(drop=True)
    return None


EXAMPLES = load_examples()


def make_base(df):
    """build_base_frame, but rows with an empty title get the typical title numbers instead of zeros."""
    base = build_base_frame(df)
    no_title = df["title"].fillna("").astype(str).str.strip().eq("").to_numpy()
    if no_title.any():
        for c in TITLE_COLS:
            base.loc[no_title, c] = DEFAULTS[c]
    return base


def score(mode, df):
    """Return (scores, threshold). df needs: title, category, price, stars, reviews."""
    pipe = MODELS[mode]
    base = make_base(df)
    if getattr(pipe, "uses_title", False):
        s = pipe.predict_proba(base, df["title"].fillna("").astype(str).values)
    else:
        s = pipe.predict_proba(base)[:, 1]
    return s, META["models"][mode]["threshold"]


# ---------- reasons: TreeSHAP grouped by the input the person typed ----------
def group_of(feature):          # which input each feature belongs to (for the reasons shown)
    if feature.startswith("cat_") or feature == "category_te":
        return "category"
    if feature in ("log_price", "price_vs_cat_median", "price_pct_in_cat", "brand_med_log_price"):
        return "price"
    if feature in ("log_reviews", "has_reviews", "reviews_vs_cat", "reviews_pct_in_cat", "brand_med_log_reviews",
                   "reviews_per_price"):
        return "reviews"
    if feature in ("stars", "stars_missing", "stars_bayes", "stars_x_reviews"):
        return "stars"
    return "title"              # title stats, brand_*, text_*, title words


def explain(mode, base_row, title=""):
    """Return {input: contribution in log-odds}. Positive = pushes towards high-demand."""
    pipe = MODELS[mode]
    if getattr(pipe, "uses_title", False):
        return pipe.group_contributions(base_row, [title], group_of)
    F = pipe.named_steps["features"].transform(base_row)
    booster = pipe.named_steps["model"].get_booster()
    contrib = booster.predict(xgb.DMatrix(F, feature_names=list(F.columns)), pred_contribs=True)[0]
    out = {}
    for name, v in zip(F.columns, contrib[:-1]):          # last column is the bias
        g = group_of(name)
        out[g] = out.get(g, 0.0) + float(v)
    return out


def clean_number(value, name, lo, hi):
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number.")
    if np.isnan(x) or not (lo <= x <= hi):
        raise ValueError(f"{name} must be between {lo} and {hi}.")
    return x


def blank(v):
    return v is None or str(v).strip() == ""


@app.get("/")
def home():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/meta")
def api_meta():
    return jsonify({
        "categories": CATEGORIES + [OTHER],
        "typical_price": TYPICAL_PRICE,
        "global_median_price": round(_fb.global_median_price_, 2),
        "target": META["target"],
        "base_rate": META["base_rate"],
        "defaults": DEFAULTS,
        "review_buttons": REVIEW_BUTTONS,
        "artefact_categories": ARTEFACT_CATEGORIES,
        "has_examples": EXAMPLES is not None,
        "model_set": MODEL_SET, "title_matters": TITLE_MATTERS, "model_label": META.get("label", "XGBoost"),
        "importance": {k: v.get("importance") for k, v in META["models"].items()},
        "models": {k: {"name": v["name"], "threshold": v["threshold"], "metrics": v["metrics"]}
                   for k, v in META["models"].items()},
    })


@app.get("/api/examples")
def api_examples():
    if EXAMPLES is None:
        return jsonify(error="outputs/demo_examples.csv not found."), 404
    rows = []
    for i, r in EXAMPLES.iterrows():
        rows.append({"id": int(i), "title": str(r["title"]), "category": str(r["category"]), "price": float(r["price"]),
                     "stars": float(r["stars"]), "reviews": float(r["reviews"]), "bought": int(r["bought"]),
                     "high_demand": int(r["high_demand"])})
    return jsonify(rows)


@app.post("/api/predict")
def api_predict():
    d = request.get_json(force=True, silent=True) or {}
    mode = d.get("mode", "A")
    if mode not in MODELS:
        return jsonify(error="Unknown mode."), 400
    try:
        price = clean_number(d.get("price"), "Price", 0.01, 100000)
        reviews = clean_number(0 if blank(d.get("reviews")) else d.get("reviews"), "Number of reviews", 0, 10_000_000) if mode == "B" else 0.0
        if mode == "B":
            if blank(d.get("stars")):
                stars = 0.0 if reviews == 0 else DEFAULTS["stars"]      # no reviews -> no rating (as in the training data)
            else:
                stars = clean_number(d.get("stars"), "Star rating", 0, 5)
        else:
            stars = 0.0
    except ValueError as e:
        return jsonify(error=str(e)), 400
    title = str(d.get("title") or "").strip()[:500]            # optional
    category = str(d.get("category", "")).strip() or OTHER

    factors = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
    df = pd.DataFrame({"title": title, "category": category, "stars": stars, "reviews": reviews,
                       "price": [round(price * f, 2) for f in factors]})
    scores, thr = score(mode, df)
    s = float(scores[factors.index(1.0)])

    contrib = explain(mode, make_base(df.iloc[[factors.index(1.0)]]), title)
    shown = ["category", "price"] + (["reviews"] if mode == "B" else [])
    if title or TITLE_MATTERS:
        shown.append("title")
    values = {"category": category, "price": f"£{price:,.2f}", "reviews": f"{int(reviews):,}",
              "title": "your title" if title else "no title given"}
    reasons = [{"input": k, "value": values[k], "contribution": contrib[k]} for k in shown]
    reasons.sort(key=lambda r: -abs(r["contribution"]))
    used_defaults = ["stars (typical)" if mode == "B" and blank(d.get("stars")) and reviews > 0 else None,
                     "title (typical)" if not title else None]
    return jsonify({
        "mode": mode, "score": s, "threshold": thr, "is_high": s >= thr,
        "typical_price": TYPICAL_PRICE.get(category, round(_fb.global_median_price_, 2)),
        "what_if": [{"price": float(p), "score": float(v)} for p, v in zip(df["price"], scores)],
        "reasons": reasons,
        "used_defaults": [u for u in used_defaults if u],
        "artefact": ARTEFACT_CATEGORIES.get(category),
    })


@app.post("/api/predict_batch")
def api_predict_batch():
    f = request.files.get("file")
    mode = request.form.get("mode", "A")
    if f is None or mode not in MODELS:
        return jsonify(error="Please choose a CSV file."), 400
    try:
        raw = pd.read_csv(f)
    except Exception:
        return jsonify(error="Could not read the file. Use a normal CSV file."), 400
    if len(raw) > MAX_BATCH_ROWS:
        return jsonify(error=f"Too many rows (max {MAX_BATCH_ROWS:,})."), 400

    lower = {c.lower().strip(): c for c in raw.columns}
    need = ["category", "price"] + (["reviews"] if mode == "B" else [])     # title and stars are optional now
    miss = [c for c in need if c not in lower]
    if miss:
        return jsonify(error=f"Missing columns: {', '.join(miss)}. Needed: {', '.join(need)} "
                             f"(optional: title{', stars' if mode == 'B' else ''})."), 400

    n = len(raw)
    reviews = pd.to_numeric(raw[lower["reviews"]], errors="coerce").fillna(0) if mode == "B" else pd.Series(0.0, index=raw.index)
    if mode == "B" and "stars" in lower:
        stars = pd.to_numeric(raw[lower["stars"]], errors="coerce")
        stars = stars.fillna(pd.Series(np.where(reviews == 0, 0.0, DEFAULTS["stars"]), index=raw.index))
    elif mode == "B":
        stars = pd.Series(np.where(reviews == 0, 0.0, DEFAULTS["stars"]), index=raw.index)
    else:
        stars = pd.Series(0.0, index=raw.index)
    df = pd.DataFrame({
        "title": raw[lower["title"]].fillna("").astype(str) if "title" in lower else pd.Series([""] * n, index=raw.index),
        "category": raw[lower["category"]].fillna(OTHER).astype(str),
        "price": pd.to_numeric(raw[lower["price"]], errors="coerce"),
        "stars": stars, "reviews": reviews,
    })
    ok = df["price"].notna() & (df["price"] > 0)
    out = raw.copy()
    out["high_demand_score"] = np.nan
    out["prediction"] = "invalid row"
    if ok.any():
        s, thr = score(mode, df[ok])
        out.loc[ok, "high_demand_score"] = np.round(s, 4)
        out.loc[ok, "prediction"] = np.where(s >= thr, "high-demand", "not high-demand")
    buf = io.BytesIO(out.to_csv(index=False).encode("utf-8"))
    resp = send_file(buf, mimetype="text/csv", as_attachment=True, download_name="predictions.csv")
    resp.headers["X-Rows"] = str(len(out))
    resp.headers["X-High"] = str(int((out["prediction"] == "high-demand").sum()))
    resp.headers["X-Invalid"] = str(int((~ok).sum()))
    resp.headers["Access-Control-Expose-Headers"] = "X-Rows, X-High, X-Invalid"
    return resp


def warm_up():
    """One dummy prediction per model so the first click in the demo is fast. Prints the latency."""
    probe = pd.DataFrame({"title": [""], "category": [CATEGORIES[0]], "price": [12.99], "stars": [4.5], "reviews": [100.0]})
    for mode in MODELS:
        t = time.perf_counter()
        score(mode, probe)
        explain(mode, make_base(probe), "")
        print(f"  model {mode} ready, one prediction + reasons took {(time.perf_counter() - t) * 1000:.0f} ms")


if __name__ == "__main__":
    print(f"Loading done. Model set: {MODEL_SET} ({META.get('label', 'XGBoost')}). Warming up...")
    warm_up()
    print("Demo examples:", f"{len(EXAMPLES)} real test-split products" if EXAMPLES is not None
          else "NOT FOUND (outputs/demo_examples.csv is needed for the demo mode)")
    print("Open http://127.0.0.1:5000 in your browser (Ctrl+C to stop).")
    app.run(host="127.0.0.1", port=5000, debug=False)
