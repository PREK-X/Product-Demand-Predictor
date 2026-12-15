# Marketplace Demand Prediction (Amazon UK, 2023)

Machine Learning Fundamentals, Assignment 03. COMSATS University Islamabad, Wah Campus.

## Team
| Member | ID | Part |
|---|---|---|
| Masab | FA24-BAI-007 | Model training, tuning and comparison; web app |
| Hanaf Yaseen | FA24-BAI-031 | Data cleaning and preprocessing |
| Zaina | FA24-BAI-065 | EDA, visuals, evaluation, slides |

Instructor: Ma'am Sania Umer. COMSATS University Islamabad, Wah Campus.

Predicts whether an Amazon UK product listing is **high-demand** (200 or more units bought in the past month).
Five models (Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM) are compared in two experiments:
**A** = listing details only (title, category, price), **B** = listing details + star rating and review count.

## Files
| File | What it is |
|---|---|
| `ml_demand_prediction.ipynb` | Course report: cleaning, EDA, 5 models compared (A and B), charts, saved report model. Saved results are shown in the notebook. |
| `final_model.ipynb` | **Final model**: data loading and split, features, training, threshold, test results, what drives predictions, how features and settings were chosen |
| `demand_features.py` | Basic features (price, title stats, top categories, stars/reviews). The saved models need this file to load. |
| `s2_model.py` | Final model features (brand/category rate, text score, title words) and model wrapper. The saved final model needs this file to load. |
| `app.py`, `static/index.html` | Web app (Flask) that predicts demand for one product or a CSV list |
| `outputs/` | Results, figures, saved models (`models/` = report, `models_s2/` = final), final model results (`s2_results/`), demo products |
| `sample_products.csv` | 60 real test-set products to upload in the web app (last two columns are the true answers) |
| `requirements.txt` | Python packages |

## Reproduce the results
1. Download the dataset from Kaggle: **Amazon UK Products Dataset 2023** by *asaniczka*. Unzip it and put the CSV next to the notebook. The notebook expects `amz_uk_processed_data.csv`; change `DATA_PATH` if your file name is different. The dataset is not in this repository because it is about 600 MB.
2. Create a virtual environment and install the packages:
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Open `ml_demand_prediction.ipynb` (VS Code or Jupyter) and choose **Run All**.
   - `QUICK_RUN = True` gives a fast test (a few minutes). `QUICK_RUN = False` is the real run (about 20 to 30 minutes on a Ryzen 5 8645HS with an RTX 4050).
   - All random seeds are fixed (`SEED = 42`). XGBoost uses the GPU if it can, otherwise the CPU.
   - Results are written to `outputs/`.

## Final model
LightGBM + title words + brand/text stacking (see `final_model.ipynb`):
- title words (TF-IDF), out-of-fold brand and category rates (target encoding)
- A: a stacked text score; B: a sales-level text score
- settings tuned with Optuna and confirmed with 5-fold CV; every feature block had to beat the noise level on validation rows

Test PR-AUC: A **0.707** (report 0.655), B **0.759** (report 0.733). Accuracy: A 70.1%, B 75.3%.
`final_model.ipynb` loads the saved model by default (`TRAIN = False`, about 1 minute); `TRAIN = True` retrains it (20-30 minutes).
The first run builds a data cache in `outputs/cache/` from the Kaggle CSV (not in the repository).

## Run the web app
```bash
python app.py                    # final model (outputs/models_s2)
MODEL_SET=report python app.py   # report model (outputs/models)
```
Open http://127.0.0.1:5000 in your browser. You can predict one product or upload a CSV with the columns `category` and `price` (plus `reviews` for the 'Already on sale' mode). `title` and `stars` are optional.
Demo mode uses real test-set products from `outputs/demo_examples.csv`.
To try the CSV upload, use `sample_products.csv`: the downloaded `predictions.csv` shows each prediction next to the real answer (about 77% correct in mode A, 80% in mode B).

## Honest limits
- The label only exists for the 7% of listings where Amazon shows a sales figure.
- "High-demand" here means 200+ units a month; the other class is 50 to 199.
- Listing details alone are a weak signal. The app is a screening aid, not a guarantee.
