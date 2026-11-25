"""Web app: will this Amazon UK product be high-demand?

Run:   python app.py      then open  http://127.0.0.1:5000
Needs: outputs/models/ (made by the notebook, section 13) and demand_features.py next to this file.
"""
import io
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_file, send_from_directory

from demand_features import FeatureBuilder, build_base_frame  # noqa: F401  (needed to load the saved models)

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "outputs" / "models"
MAX_BATCH_ROWS = 50_000

STATIC = BASE / "static" if (BASE / "static" / "index.html").exists() else BASE   # index.html may sit next to app.py
app = Flask(__name__, static_folder=str(STATIC))

if not (MODEL_DIR / "model_meta.json").exists():
    sys.exit("Models not found in outputs/models/. Run the whole notebook first (section 13 saves them).")

META = json.load(open(MODEL_DIR / "model_meta.json"))
MODELS = {}
for key, info in META["models"].items():
    pipe = joblib.load(MODEL_DIR / info["file"])
    final_step = pipe.named_steps["model"]
    try:                                  # the model was trained on a GPU; predict on the CPU here
        final_step.set_params(device="cpu")
    except Exception:
        pass
    MODELS[key] = pipe

_fb = MODELS["A"].named_steps["features"]
CATEGORIES = list(_fb.top_cats_)
TYPICAL_PRICE = {c: round(float(_fb.cat_median_.get(c, _fb.global_median_price_)), 2) for c in CATEGORIES}
OTHER = "Other (not in this list)"


def score(mode, df):
    """Return (scores, threshold). df needs: title, category, price, stars, reviews."""
    pipe = MODELS[mode]
    return pipe.predict_proba(build_base_frame(df))[:, 1], META["models"][mode]["threshold"]


def clean_number(value, name, lo, hi):
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number.")
    if not (lo <= x <= hi) or np.isnan(x):
        raise ValueError(f"{name} must be between {lo} and {hi}.")
    return x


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
        "models": {k: {"name": v["name"], "threshold": v["threshold"], "metrics": v["metrics"]}
                   for k, v in META["models"].items()},
    })


@app.post("/api/predict")
def api_predict():
    d = request.get_json(force=True, silent=True) or {}
    mode = d.get("mode", "A")
    if mode not in MODELS:
        return jsonify(error="Unknown mode."), 400
    try:
        price = clean_number(d.get("price"), "Price", 0.01, 100000)
        stars = clean_number(d.get("stars", 0) or 0, "Star rating", 0, 5) if mode == "B" else 0.0
        reviews = clean_number(d.get("reviews", 0) or 0, "Number of reviews", 0, 10_000_000) if mode == "B" else 0.0
    except ValueError as e:
        return jsonify(error=str(e)), 400
    title = str(d.get("title", "")).strip()[:500]
    if not title:
        return jsonify(error="Please type the product title."), 400
    category = str(d.get("category", "")).strip() or OTHER

    factors = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
    df = pd.DataFrame({"title": title, "category": category, "stars": stars, "reviews": reviews,
                       "price": [round(price * f, 2) for f in factors]})
    scores, thr = score(mode, df)
    s = float(scores[factors.index(1.0)])
    return jsonify({
        "mode": mode, "score": s, "threshold": thr, "is_high": s >= thr,
        "typical_price": TYPICAL_PRICE.get(category, round(_fb.global_median_price_, 2)),
        "what_if": [{"price": float(p), "score": float(v)} for p, v in zip(df["price"], scores)],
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
    need = ["title", "category", "price"] + (["stars", "reviews"] if mode == "B" else [])
    miss = [c for c in need if c not in lower]
    if miss:
        return jsonify(error=f"Missing columns: {', '.join(miss)}. Needed: {', '.join(need)}."), 400

    df = pd.DataFrame({
        "title": raw[lower["title"]].fillna("").astype(str),
        "category": raw[lower["category"]].fillna(OTHER).astype(str),
        "price": pd.to_numeric(raw[lower["price"]], errors="coerce"),
        "stars": pd.to_numeric(raw[lower["stars"]], errors="coerce").fillna(0) if mode == "B" else 0.0,
        "reviews": pd.to_numeric(raw[lower["reviews"]], errors="coerce").fillna(0) if mode == "B" else 0.0,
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


if __name__ == "__main__":
    print("Open http://127.0.0.1:5000 in your browser (Ctrl+C to stop).")
    app.run(host="127.0.0.1", port=5000, debug=False)
