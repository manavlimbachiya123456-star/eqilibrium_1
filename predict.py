"""
predict.py
----------
Predict benign / malignant for ONE sample using the saved pipeline (model.joblib).
The input must be exactly 30 numbers, in the same order as the training features
(the order is listed in example_input.json).

Usage:
    python predict.py --file example_input.json
    python predict.py 17.99 10.38 122.8 ... (30 numbers)

Educational project only - not a clinical diagnosis tool.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer

MODEL_PATH = Path(__file__).parent / "model.joblib"

# Same feature order that train.py used (converted to plain str so sklearn
# recognises them as valid feature names)
FEATURE_NAMES = [str(name) for name in load_breast_cancer().feature_names]
N_FEATURES = len(FEATURE_NAMES)  # 30
CLASS_LABELS = {0: "malignant", 1: "benign"}


class InputError(ValueError):
    """Raised when the 30 input values are not valid."""


def load_model(path=MODEL_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run 'python train.py' first to create it.")
    return joblib.load(path)


def validate_features(values):
    """Check the input and return it as a clean list of 30 floats."""
    if not isinstance(values, (list, tuple)):
        raise InputError("Input must be a list of 30 numbers.")

    if len(values) != N_FEATURES:
        raise InputError(f"Expected exactly {N_FEATURES} values, got {len(values)}.")

    clean = []
    for i, value in enumerate(values):
        name = FEATURE_NAMES[i]
        if value is None:
            raise InputError(f"Missing value for feature {i + 1} ({name}).")
        # bool is a subclass of int in Python, so it has to be rejected explicitly
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InputError(f"Feature {i + 1} ({name}) must be a number, got {value!r}.")
        if not math.isfinite(value):
            raise InputError(f"Feature {i + 1} ({name}) must not be NaN or infinity, got {value}.")
        clean.append(float(value))
    return clean


def predict_sample(values, model=None):
    features = validate_features(values)
    if model is None:
        model = load_model()

    # A DataFrame with column names keeps the feature order exactly as in training
    sample = pd.DataFrame([features], columns=FEATURE_NAMES)

    predicted_class = int(model.predict(sample)[0])
    probabilities = model.predict_proba(sample)[0]

    return {
        "predicted_class": predicted_class,
        "class_label": CLASS_LABELS[predicted_class],
        # model.classes_ is [0, 1], so this lines up probabilities with the right class
        "probabilities": {
            CLASS_LABELS[int(c)]: round(float(p), 4) for c, p in zip(model.classes_, probabilities)
        },
    }


def read_values(args):
    """Get the raw values either from a JSON file or from the command line."""
    if args.file and args.values:
        raise InputError("Give either --file or the 30 values, not both.")

    if args.file:
        try:
            with open(args.file) as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as err:
            raise InputError(f"Could not read {args.file}: {err}")
        # accept {"features": [...]} or a plain list
        if isinstance(data, dict):
            if "features" not in data:
                raise InputError('The JSON file must contain a "features" list.')
            return data["features"]
        return data

    if not args.values:
        raise InputError("No input given. Use --file example_input.json or pass 30 numbers.")

    values = []
    for i, text in enumerate(args.values, start=1):
        try:
            values.append(float(text))
        except ValueError:
            raise InputError(f"Value {i} ({text!r}) is not a number.")
    return values


def main():
    parser = argparse.ArgumentParser(description="Predict benign/malignant from 30 feature values.")
    parser.add_argument("values", nargs="*", help="30 numbers, in training feature order")
    parser.add_argument("--file", "-f", help='JSON file with a "features" list of 30 numbers')
    args = parser.parse_args()

    try:
        result = predict_sample(read_values(args))
    except (InputError, FileNotFoundError) as err:
        print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
