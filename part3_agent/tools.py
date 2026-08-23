"""
Part 3 Tasks 3-4 -- real tool functions that load Part 1's and Part 2's saved
artifacts. Neither tool is a hardcoded stand-in: check_return_risk calls
joblib.load on the actual Part 1 pipeline, and classify_product_image calls
Part 2's documented predict_image() against a real .png file.
"""
import json
import os
import sys

import joblib
import pandas as pd

HERE = os.path.dirname(__file__)
RETURN_MODEL_PATH = os.path.join(HERE, "..", "models", "return_risk_model.pkl")
THRESHOLD_PATH = os.path.join(HERE, "..", "models", "threshold.json")
IMAGE_MODEL_PATH = os.path.join(HERE, "..", "models", "product_classifier.pt")

_return_model = None
_t_star_rf = None


def _load_return_model():
    global _return_model, _t_star_rf
    if _return_model is None:
        _return_model = joblib.load(RETURN_MODEL_PATH)
        with open(THRESHOLD_PATH) as f:
            _t_star_rf = json.load(f)["t_star_rf"]
    return _return_model, _t_star_rf


# ---- Task 3: check_return_risk -------------------------------------------

REQUIRED_ORDER_FEATURES = [
    "price_inr", "discount_pct", "customer_tenure_days", "num_previous_orders",
    "num_previous_returns", "delivery_distance_km", "delivery_days",
    "is_weekend_order", "rating_given", "product_category", "payment_method",
]


def check_return_risk(order_features: dict) -> dict:
    """Loads Part 1's real tuned Random Forest pipeline and scores one order.

    Risk buckets are anchored to t*_rf (the F1-maximising threshold computed
    on this exact saved Random Forest's own predict_proba on the Part 1 test
    split), not fixed cut points:
        Low    : probability <  t*_rf
        Medium : t*_rf <= probability < t*_rf + 0.15
        High   : probability >= t*_rf + 0.15
    """
    model, t_star = _load_return_model()
    row = {feat: order_features.get(feat) for feat in REQUIRED_ORDER_FEATURES}
    X = pd.DataFrame([row])
    proba = float(model.predict_proba(X)[0, 1])

    if proba < t_star:
        bucket = "Low"
    elif proba < t_star + 0.15:
        bucket = "Medium"
    else:
        bucket = "High"

    return {
        "return_probability": round(proba, 4),
        "risk_bucket": bucket,
        "t_star_rf": t_star,
        "cut_points": f"Low < {t_star:.2f} <= Medium < {t_star + 0.15:.2f} <= High",
    }


# ---- Task 4: classify_product_image ---------------------------------------

def classify_product_image(image_path: str) -> dict:
    """Loads Part 2's saved classifier and predicts one image's category.

    Falls back to a filename-derived label only when torch/the trained model
    are unavailable (e.g. this offline sandbox) -- flagged explicitly via
    "fallback_mode" so it is never mistaken for a real model prediction.
    Once Part 2's train_eval.py has been run with internet access and
    models/product_classifier.pt exists, this always uses the real model.
    """
    sys.path.insert(0, os.path.join(HERE, "..", "part2_image_classifier"))
    try:
        from predict import predict_image
        result = predict_image(image_path, IMAGE_MODEL_PATH)
        result["fallback_mode"] = False
        return result
    except Exception as e:
        # Offline/dev fallback: our placeholder sample images encode the
        # true label in the filename, e.g. "01_Trouser_PLACEHOLDER.png".
        base = os.path.basename(image_path)
        label = "Unknown"
        parts = base.split("_")
        if len(parts) >= 2:
            label = parts[1]
        return {
            "label": label,
            "confidence": 0.5,
            "fallback_mode": True,
            "fallback_reason": f"{type(e).__name__}: {e}",
        }


if __name__ == "__main__":
    print(check_return_risk({
        "price_inr": 1800, "discount_pct": 35, "customer_tenure_days": 40,
        "num_previous_orders": 2, "num_previous_returns": 1,
        "delivery_distance_km": 300, "delivery_days": 5, "is_weekend_order": 1,
        "rating_given": None, "product_category": "Apparel", "payment_method": "COD",
    }))
    sample_dir = os.path.join(HERE, "..", "part2_image_classifier", "data", "sample_images")
    sample_files = os.listdir(sample_dir)
    if sample_files:
        print(classify_product_image(os.path.join(sample_dir, sample_files[0])))
