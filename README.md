# Breast Cancer Classification

A small, beginner-friendly machine learning project that classifies breast tumours as **malignant** or **benign** from 30 numeric measurements.

> **Educational project only.** This is not a clinically validated diagnosis tool and must never be used to make medical decisions.

## Project structure

```
train.py            EDA, preprocessing, model comparison, test evaluation, saving
predict.py          command line inference for one sample (30 numbers)
app.py              FastAPI app with POST /predict (bonus)
requirements.txt    pinned dependencies
example_input.json  valid example input with the feature order documented
model.joblib        saved fitted pipeline (created by train.py)
metrics.json        all CV and test results (created by train.py)
training_log.txt    console output of the training run used for this README
figures/
  class_distribution.png
  correlation_heatmap.png
  confusion_matrix.png
```

## Dataset

`sklearn.datasets.load_breast_cancer()`, the Breast Cancer Wisconsin (Diagnostic) dataset: 569 samples, 30 numeric features computed from digitised images of breast mass samples. Labels: **0 = malignant (212 samples), 1 = benign (357 samples)**. There are no missing values and no duplicate rows, so no cleaning was needed (see "Data handling" below).

## Installation

Tested with Python 3.13.

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate
# Windows (PowerShell)
venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

If a pinned version does not install on an older Python, relax the pins in `requirements.txt` and re-run `train.py` (a saved `model.joblib` should only be loaded with the scikit-learn version that created it).

## Training

```bash
python train.py
```

This prints the EDA, cross-validation table and test results, saves the three figures, `model.joblib` and `metrics.json`. Everything uses `random_state=42`, so a re-run on the same library versions gives the same numbers.

## Prediction

```bash
# from the example file
python predict.py --file example_input.json

# or by typing the 30 numbers (same order as example_input.json)
python predict.py 17.99 10.38 122.8 1001.0 0.1184 0.2776 0.3001 0.1471 0.2419 0.07871 1.095 0.9053 8.589 153.4 0.006399 0.04904 0.05373 0.01587 0.03003 0.006193 25.38 17.33 184.6 2019.0 0.1622 0.6656 0.7119 0.2654 0.4601 0.1189
```

Output:

```json
{
  "predicted_class": 0,
  "class_label": "malignant",
  "probabilities": {
    "malignant": 1.0,
    "benign": 0.0
  }
}
```

`example_input.json` holds `features` (the 30 values) and `feature_order` (the feature names in the exact order the model expects). The values are sample 0 of the dataset. Probabilities are rounded to 4 decimals, so `1.0` means "very close to 1".

Invalid input is rejected with a clear message and exit code 1: wrong number of values, missing (`null`) values, non-numeric values (including strings and booleans), `NaN` and infinity.

## FastAPI (bonus)

```bash
uvicorn app:app --reload
```

**Test it with Swagger:**

1. Open http://127.0.0.1:8000/docs
2. Expand `POST /predict` and click **Try it out**. The request body is pre-filled with the example input.
3. Click **Execute** and read the response below (status 200 with the prediction).
4. To see validation, delete one number from the list (or replace one with text) and execute again. You get status 422 and a message naming the field.

**Or with curl:**

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d @example_input.json
```

The request body is `{"features": [30 numbers]}`. Extra keys (like `feature_order` in the example file) are ignored. The response has the same shape as `predict.py`. Input is validated with Pydantic: exactly 30 items, each a real finite number.

## Method

**Data handling.** Missing values and duplicates are checked. None were found. If duplicates ever appear they are dropped before the split (so a row cannot land in both train and test); if missing values appear the script stops and asks for an imputer inside the pipeline.

**Preprocessing and leakage prevention.**
- 80/20 stratified split, `random_state=42` (455 train / 114 test). The malignant share is 0.374 in train and 0.368 in test.
- The split happens first. The correlation heatmap, the "informative features" analysis, cross-validation and model selection use training data only. The test set is used once, at the end.
- `StandardScaler` sits inside a `Pipeline` with Logistic Regression, so inside cross-validation it is re-fitted on each training fold only. The Dummy model and Random Forest do not need scaling.
- The saved pipeline is the one fitted on the training set and evaluated on the test set.

## EDA results

- **Class balance:** 37.3% malignant, 62.7% benign (`figures/class_distribution.png`). A model that always says "benign" is already 62.6% accurate.
- **Five most informative features** (absolute correlation with the target, training data):

| Feature | Corr. with target | Mean (malignant) | Mean (benign) |
|---|---|---|---|
| worst concave points | -0.798 | 0.183 | 0.073 |
| worst perimeter | -0.783 | 140.258 | 86.564 |
| mean concave points | -0.780 | 0.088 | 0.025 |
| worst radius | -0.776 | 20.967 | 13.320 |
| mean perimeter | -0.745 | 114.831 | 77.675 |

- **Observation 1:** All five have |r| between 0.75 and 0.80 with the diagnosis, and the class averages are far apart (for example worst concave points: 0.183 for malignant vs 0.073 for benign).
- **Observation 2:** 21 of the 435 feature pairs have |correlation| above 0.9 in the training data, the strongest being mean radius and mean perimeter (r = 0.998). Many features carry almost the same information (`figures/correlation_heatmap.png`).

## Cross-validation results

`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the training set. Values are mean ± standard deviation over the 5 folds. Precision, recall and F1 treat **benign (1)** as the positive class; the malignant columns use `pos_label=0`. "Benign false alarm rate" is the share of benign cases predicted as malignant.

| Model | Accuracy | Precision | Recall | F1 | **Malignant recall** | Malignant precision | Benign false alarm rate |
|---|---|---|---|---|---|---|---|
| DummyClassifier | 0.6264 ± 0.0000 | 0.6264 ± 0.0000 | 1.0000 ± 0.0000 | 0.7703 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| LogisticRegression | 0.9780 ± 0.0098 | 0.9795 ± 0.0162 | 0.9860 ± 0.0131 | 0.9825 ± 0.0078 | **0.9647 ± 0.0288** | 0.9770 ± 0.0214 | 0.0140 ± 0.0131 |
| RandomForestClassifier | 0.9626 ± 0.0179 | 0.9722 ± 0.0172 | 0.9684 ± 0.0258 | 0.9700 ± 0.0146 | 0.9529 ± 0.0300 | 0.9493 ± 0.0405 | 0.0316 ± 0.0258 |

The Dummy model's 0.0000 false alarm rate is meaningless: it never predicts malignant, so it catches 0% of malignant cases.

## Model selection

Rule (fixed before looking at results, uses training CV only):

1. Ignore the Dummy baseline.
2. Find the best mean malignant recall among the real models.
3. Keep every model within 0.01 of that best recall.
4. Among those, pick the lowest benign false alarm rate.

Logistic Regression has the best malignant recall (0.9647) and Random Forest is 0.0118 behind, outside the 0.01 margin, so only Logistic Regression remained. It also has the lower false alarm rate (0.0140 vs 0.0316). **Selected model: Logistic Regression** (StandardScaler + LogisticRegression, default settings, `max_iter=1000`).

## Test set results (untouched 114 samples)

| Metric | Value |
|---|---|
| Accuracy | 0.9825 |
| Precision (benign) | 0.9861 |
| Recall (benign) | 0.9861 |
| F1 (benign) | 0.9861 |
| **Malignant recall (pos_label=0)** | **0.9762** (41 of 42) |
| Malignant cases predicted as benign | **1** of 42 |
| Benign cases predicted as malignant | 1 of 72 |

```
              precision    recall  f1-score   support

   malignant       0.98      0.98      0.98        42
      benign       0.99      0.99      0.99        72

    accuracy                           0.98       114
   macro avg       0.98      0.98      0.98       114
weighted avg       0.98      0.98      0.98       114
```

Confusion matrix (rows = true, columns = predicted):

| | Predicted malignant | Predicted benign |
|---|---|---|
| **True malignant** | 41 | 1 |
| **True benign** | 1 | 71 |

See `figures/confusion_matrix.png`.

## Why accuracy alone is not enough for clinical screening

- The classes are imbalanced, and a model that always predicts "benign" scores 62.6% accuracy here while finding 0% of the malignant cases. A high accuracy number can hide that.
- Accuracy counts every mistake the same. In screening, telling a patient with a malignant tumour that it is benign (a missed cancer) is far more harmful than flagging a benign tumour for further checks. So the malignant recall and the number of missed malignant cases matter more than the overall percentage.

## Trade-off: malignant recall vs benign false alarms

Making the model more eager to say "malignant" catches more real cancers (higher malignant recall) but also flags more healthy patients (more benign false alarms: extra tests, cost, worry). Making it more cautious does the opposite. For screening, a few extra false alarms are usually accepted to avoid missing cancers, which is why the selection rule puts malignant recall first and uses false alarms as the tie-breaker. On this test set the chosen model made one error of each kind.

## Limitations

- Small dataset (569 samples) from a single source, with no external validation on other hospitals or populations.
- The test set has only 42 malignant cases, so one missed case moves malignant recall by about 2.4 percentage points. The test numbers are an estimate with real uncertainty.
- In cross-validation the gap between Logistic Regression and Random Forest on malignant recall (0.0118) is smaller than the fold-to-fold standard deviation (about 0.03), so the preference for Logistic Regression is not strong evidence.
- Models use default settings: no hyperparameter tuning, no class weights, and the fixed 0.5 decision threshold. Lowering the threshold would raise malignant recall at the cost of more false alarms; this was not explored.
- Probabilities are not calibrated.
- The features are pre-computed measurements, not raw images, and a real system would need clinical validation, regulatory approval and expert oversight.

## Verified behaviour

I ran these checks on the final code.

| Check | Result |
|---|---|
| `predict.py` with the example file or 30 typed numbers | prediction returned |
| 29 or 31 values, `null`, text, string number, `true`, `NaN`, `Infinity`, `-Infinity`, bad JSON, missing file | clear error message, exit code 1 |
| `POST /predict` with valid input (full example file or just `features`) | 200 with prediction and probabilities |
| `POST /predict` with 29 or 31 values, text, `null`, `true`, `NaN`, `Infinity`, missing key, malformed JSON | 422 naming the field |

## AI assistance

This project was built with substantial help from Claude (Anthropic's AI assistant). Claude wrote the code and this README from the assessment brief, ran the training and tests in a sandbox, and fixed problems found during testing (for example a feature-name warning in `predict.py` and a server error on `NaN`/`Infinity` input in `app.py`). All numbers in this README were copied from the actual run (`training_log.txt` and `metrics.json`), not written by hand.
