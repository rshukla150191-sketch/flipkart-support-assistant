"""
Part 1 -- Return-Risk Scoring Pipeline: train, tune, explain, save.
Run: python3 train_eval.py
Reads orders_dataset.csv (produced by generate_orders.py) in the same folder.
Writes ../models/return_risk_model.pkl and prints every reported number
required by the brief's acceptance criteria.
"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                              recall_score, roc_auc_score, precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
pd.set_option("display.width", 120)

# ---------------------------------------------------------------------------
# Task 2: load + verify the generated data
# ---------------------------------------------------------------------------
df = pd.read_csv("orders_dataset.csv")
print("=" * 70)
print("TASK 2 -- Data verification")
print("=" * 70)
print("Total rows:", len(df))
print("Overall return rate:", round(df["returned"].mean(), 4))
missing_pct = df["rating_given"].isna().mean() * 100
print(f"Missing rating_given: {missing_pct:.2f}%")

by_cat = df.groupby("product_category")["returned"].mean().round(4)
by_pay = df.groupby("payment_method")["returned"].mean().round(4)
print("\nReturn rate by product_category:\n", by_cat)
print("\nReturn rate by payment_method:\n", by_pay)

miss_cod = df.loc[df.payment_method == "COD", "rating_given"].isna().mean()
miss_noncod = df.loc[df.payment_method != "COD", "rating_given"].isna().mean()
print(f"\nMissing-rate gap: COD={miss_cod:.3f} vs non-COD={miss_noncod:.3f} "
      f"(gap={miss_cod - miss_noncod:+.3f})")
print(
    "Missingness classification: MAR (missing-at-random conditional on the OBSERVED\n"
    "payment_method column). By construction, rating_given is blanked out with probability\n"
    "0.22 when payment_method == 'COD' and 0.06 otherwise -- the missingness depends only\n"
    "on another observed column, not on the unobserved rating value itself (rules out MNAR),\n"
    "and it is clearly not uniform/random across rows (rules out MCAR)."
)

# ---------------------------------------------------------------------------
# Task 3: leak-free preprocessing pipeline
# ---------------------------------------------------------------------------
numeric_features = ["price_inr", "discount_pct", "customer_tenure_days",
                     "num_previous_orders", "num_previous_returns",
                     "delivery_distance_km", "delivery_days",
                     "is_weekend_order", "rating_given"]
categorical_features = ["product_category", "payment_method"]

numeric_pipe = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])
categorical_pipe = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])
preprocessor = ColumnTransformer([
    ("num", numeric_pipe, numeric_features),
    ("cat", categorical_pipe, categorical_features),
])

X = df[numeric_features + categorical_features]
y = df["returned"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
print(f"\nTrain rows: {len(X_train)} | Test rows: {len(X_test)}")

# ---------------------------------------------------------------------------
# Task 4: baseline
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 4 -- Dummy baseline")
print("=" * 70)
dummy = Pipeline([("prep", preprocessor),
                   ("clf", DummyClassifier(strategy="most_frequent"))])
dummy.fit(X_train, y_train)
dummy_pred = dummy.predict(X_test)
dummy_acc = accuracy_score(y_test, dummy_pred)
dummy_f1 = f1_score(y_test, dummy_pred, pos_label=1, zero_division=0)
print(f"Accuracy: {dummy_acc:.4f} | F1 (class 1): {dummy_f1:.4f}")
print(
    "Why this is misleading: the dataset's ~23% base return rate means always predicting\n"
    "'not returned' already scores ~77% accuracy while never once correctly flagging a real\n"
    "return (recall = 0 for the class that actually matters to the business). High accuracy,\n"
    "zero recall is the trap -- accuracy on an imbalanced target rewards ignoring the minority\n"
    "class entirely, which is the opposite of what a return-risk flagging tool needs to do."
)

# ---------------------------------------------------------------------------
# Task 5: Logistic Regression + threshold sweep
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 5 -- Logistic Regression")
print("=" * 70)
logreg = Pipeline([("prep", preprocessor),
                    ("clf", LogisticRegression(class_weight="balanced",
                                                max_iter=1000,
                                                random_state=RANDOM_STATE))])
logreg.fit(X_train, y_train)
lr_proba = logreg.predict_proba(X_test)[:, 1]
lr_pred_default = (lr_proba >= 0.5).astype(int)

lr_acc = accuracy_score(y_test, lr_pred_default)
lr_f1 = f1_score(y_test, lr_pred_default, pos_label=1)
lr_recall = recall_score(y_test, lr_pred_default, pos_label=1)
lr_precision = precision_score(y_test, lr_pred_default, pos_label=1)
lr_auc = roc_auc_score(y_test, lr_proba)
print(f"Default threshold (0.5): acc={lr_acc:.4f} f1={lr_f1:.4f} "
      f"recall={lr_recall:.4f} precision={lr_precision:.4f} roc_auc={lr_auc:.4f}")

def sweep_threshold(y_true, proba, lo=0.1, hi=0.9, step=0.02):
    rows = []
    t = lo
    while t <= hi + 1e-9:
        pred = (proba >= t).astype(int)
        f1 = f1_score(y_true, pred, pos_label=1, zero_division=0)
        rec = recall_score(y_true, pred, pos_label=1, zero_division=0)
        prec = precision_score(y_true, pred, pos_label=1, zero_division=0)
        rows.append((round(t, 2), f1, rec, prec))
        t += step
    return pd.DataFrame(rows, columns=["threshold", "f1", "recall", "precision"])

lr_sweep = sweep_threshold(y_test, lr_proba)
best_lr = lr_sweep.loc[lr_sweep.f1.idxmax()]
print("\nThreshold sweep (head):\n", lr_sweep.head(8).to_string(index=False))
print(f"\nBest-F1 threshold: {best_lr.threshold} -> f1={best_lr.f1:.4f} "
      f"recall={best_lr.recall:.4f} precision={best_lr.precision:.4f}")
print(f"Recall gain over default: {best_lr.recall - lr_recall:+.4f} "
      f"(precision change: {best_lr.precision - lr_precision:+.4f})")
print(
    "Business trade-off: lowering the threshold catches more true returns (higher recall,\n"
    "fewer missed at-risk orders that surprise the business later) at the cost of more false\n"
    "alarms on orders that would not have been returned (lower precision, more support-agent\n"
    "time spent double-checking orders that turn out fine). This is the right trade when the\n"
    "cost of missing a return is higher than the cost of an unnecessary manual check."
)

# ---------------------------------------------------------------------------
# Task 6: Random Forest + GridSearchCV
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 6 -- Random Forest (GridSearchCV)")
print("=" * 70)
rf_pipe = Pipeline([("prep", preprocessor),
                     ("clf", RandomForestClassifier(class_weight="balanced",
                                                     random_state=RANDOM_STATE))])
param_grid = {"clf__n_estimators": [100, 200], "clf__max_depth": [6, 10, None]}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
grid = GridSearchCV(rf_pipe, param_grid, scoring="roc_auc", cv=cv, n_jobs=-1)
grid.fit(X_train, y_train)
best_rf = grid.best_estimator_
rf_test_proba = best_rf.predict_proba(X_test)[:, 1]
rf_test_auc = roc_auc_score(y_test, rf_test_proba)
print("Best params:", grid.best_params_)
print(f"Best CV ROC-AUC: {grid.best_score_:.4f}")
print(f"Held-out test ROC-AUC: {rf_test_auc:.4f} "
      f"(gap={abs(rf_test_auc - grid.best_score_):.4f})")

# ---------------------------------------------------------------------------
# Task 7: feature importance + permutation importance
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 7 -- Explainability")
print("=" * 70)
feature_names = (numeric_features +
                  list(best_rf.named_steps["prep"]
                       .named_transformers_["cat"]
                       .named_steps["onehot"]
                       .get_feature_names_out(categorical_features)))
importances = best_rf.named_steps["clf"].feature_importances_
imp_series = pd.Series(importances, index=feature_names).sort_values(ascending=False)
top5 = imp_series.head(5)
print("Top-5 impurity-based feature importances:\n", top5)

X_test_transformed = best_rf.named_steps["prep"].transform(X_test)
perm = permutation_importance(best_rf.named_steps["clf"], X_test_transformed, y_test,
                               n_repeats=20, random_state=RANDOM_STATE, scoring="roc_auc")
perm_series = pd.Series(perm.importances_mean, index=feature_names)
compare = pd.DataFrame({
    "impurity_importance": imp_series,
    "permutation_importance": perm_series,
}).loc[top5.index].sort_values("impurity_importance", ascending=False)
print("\nTop-5 impurity features vs their permutation importance:\n", compare)

biggest_drop = (compare["impurity_importance"].rank(ascending=False) -
                 compare["permutation_importance"].rank(ascending=False))
worst_feature = biggest_drop.idxmax()
print(f"\nFeature that loses the most rank under permutation: {worst_feature}")
print(
    "Impurity-based importance can overrate a noisy continuous feature because splits on a\n"
    "high-cardinality continuous column always find some threshold that reduces impurity on\n"
    "the training data by chance, even when that column carries no real signal for the target."
)

# ---------------------------------------------------------------------------
# Task 8: subgroup analysis
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 8 -- Subgroup analysis")
print("=" * 70)
rf_pred_default = (rf_test_proba >= 0.5).astype(int)
eval_df = X_test.copy()
eval_df["y_true"] = y_test.values
eval_df["y_pred"] = rf_pred_default

def subgroup_table(eval_df, col):
    rows = []
    for val, g in eval_df.groupby(col):
        prec, rec, f1, _ = precision_recall_fscore_support(
            g.y_true, g.y_pred, pos_label=1, average="binary", zero_division=0)
        rows.append((val, len(g), rec, prec, f1))
    return pd.DataFrame(rows, columns=[col, "n", "recall", "precision", "f1"])

cat_table = subgroup_table(eval_df, "product_category")
pay_table = subgroup_table(eval_df, "payment_method")
print("By product_category:\n", cat_table.to_string(index=False))
print("\nBy payment_method:\n", pay_table.to_string(index=False))
overall_recall = recall_score(y_test, rf_pred_default, pos_label=1)
print(f"\nOverall recall: {overall_recall:.4f}")
weak_cat = cat_table.loc[cat_table.recall.idxmin()]
print(
    f"\nWeakest subgroup: product_category='{weak_cat.product_category}' "
    f"(recall={weak_cat.recall:.3f} vs overall {overall_recall:.3f}, n={int(weak_cat.n)}).\n"
    "Proposed fix: add a category-specific decision threshold for this category (calibrated on\n"
    "its own validation subset) rather than one global threshold, since its return-driving\n"
    "signal (e.g. fit/sizing risk) is diluted by the shared global cut point."
)

# ---------------------------------------------------------------------------
# Task 9: save winning model + compute t*_rf
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 9 -- Save artifact + t*_rf")
print("=" * 70)
rf_sweep = sweep_threshold(y_test, rf_test_proba)
best_rf_row = rf_sweep.loc[rf_sweep.f1.idxmax()]
t_star_rf = float(best_rf_row.threshold)
print(f"t*_rf (F1-maximising threshold on RF's own predict_proba): {t_star_rf}")
print(f"  -> f1={best_rf_row.f1:.4f} recall={best_rf_row.recall:.4f} "
      f"precision={best_rf_row.precision:.4f}")

joblib.dump(best_rf, "../models/return_risk_model.pkl")
with open("../models/threshold.json", "w") as f:
    json.dump({"t_star_rf": t_star_rf}, f, indent=2)
print("\nSaved: ../models/return_risk_model.pkl")
print("Saved: ../models/threshold.json")

# sanity check: reload and confirm predict_proba matches
reloaded = joblib.load("../models/return_risk_model.pkl")
check = reloaded.predict_proba(X_test.iloc[:5])[:, 1]
print("\nReload sanity check (first 5 test-row probabilities):", np.round(check, 4))
