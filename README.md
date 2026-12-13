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
| `ml_demand_prediction.ipynb` | The whole experiment: cleaning, features, tuning, evaluation, charts, saved models |
| `demand_features.py` | Feature code shared by the notebook and the web app |
| `app.py`, `static/index.html` | Web app (Flask) that predicts demand for a product or a CSV list |
| `outputs/` | Results tables, figures and the saved models (`outputs/models/`) |
| `requirements.txt` | Python packages |
| `make_demo_examples.py` | Builds `outputs/demo_examples.csv` (real test-set products for the app demo) |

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

## Run the web app
After the notebook has finished (it saves the models in `outputs/models/`):
Optional, for the demo mode with real test products: `python make_demo_examples.py` (needs the Kaggle CSV and `outputs/test_predictions.npz`).
```bash
python app.py
```
Open http://127.0.0.1:5000 in your browser. You can predict one product or upload a CSV with the columns `category` and `price` (plus `reviews` for the 'Already on sale' mode). `title` and `stars` are optional.

## Honest limits
- The label only exists for the 7% of listings where Amazon shows a sales figure.
- "High-demand" here means 200+ units a month; the other class is 50 to 199.
- Listing details alone are a weak signal. The app is a screening aid, not a guarantee.
