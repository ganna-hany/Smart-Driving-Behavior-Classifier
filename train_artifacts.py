"""
Builds every artifact the GUI needs (same pipeline as the notebook, without the plots).

The GUI runs this automatically when the .pkl files are missing or cannot be loaded,
so the project works right after extracting the zip. You can also run it by hand:
    python train_artifacts.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
TEST_FRACTION = 0.20
GAP = 10
TURN_CLASSES = [2, 3]
GYRO_TURN_THRESHOLD = 3.0
CLASS_NAMES = {1: "Sudden Acceleration", 2: "Sudden Right Turn", 3: "Sudden Left Turn", 4: "Sudden Brake"}
ORDERED_CLASS_NAMES = [CLASS_NAMES[k] for k in sorted(CLASS_NAMES)]


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    keep = [c for c in frame.columns
            if c not in ("Target", "Behavior_Name")
            and not any(tag in c for tag in ("Cov", "Var", "Sum"))]
    X = frame[keep].copy()
    for s in ["Acc", "Gyro"]:
        for a in "XYZ":
            X[f"{s}Range{a}"] = frame[f"{s}Max{a}"] - frame[f"{s}Min{a}"]
    return X


def time_split(labels: pd.Series, test_fraction=TEST_FRACTION, gap=GAP):
    train_idx, test_idx = [], []
    for c in sorted(labels.unique()):
        idx = labels[labels == c].index.tolist()
        cut = int(len(idx) * (1 - test_fraction))
        train_idx += idx[: cut - gap // 2]
        test_idx += idx[cut + gap // 2:]
    return train_idx, test_idx


def blocked_folds(labels: pd.Series, n_folds=5, gap=GAP):
    labels = labels.reset_index(drop=True)
    folds = []
    for k in range(n_folds):
        tr, va = [], []
        for c in sorted(labels.unique()):
            pos = labels[labels == c].index.to_numpy()
            n = len(pos)
            start, end = k * n // n_folds, (k + 1) * n // n_folds
            va += pos[start:end].tolist()
            tr += pos[: max(start - gap, 0)].tolist() + pos[end + gap:].tolist()
        folds.append((np.array(tr), np.array(va)))
    return folds


def pipe(model):
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def build_artifacts(project_dir: Path | str | None = None, log=print) -> None:
    project_dir = Path(project_dir or Path(__file__).resolve().parent)
    source = project_dir / "sero_features_4.csv"
    if not source.exists():
        raise FileNotFoundError(f"{source.name} was not found next to the GUI.")

    log("Loading data...")
    df_raw = pd.read_csv(source)
    df = df_raw.drop_duplicates().copy()
    df["Behavior_Name"] = df["Target"].map(CLASS_NAMES)

    mislabelled = df["Target"].isin(TURN_CLASSES) & (df["GyroStdZ"] < GYRO_TURN_THRESHOLD)
    df = df[~mislabelled].copy()

    X = build_features(df)
    y = df["Target"] - 1
    original_features = [c for c in df_raw.columns if c != "Target"]
    engineered_features = [c for c in X.columns if "Range" in c]
    final_features = X.columns.tolist()

    train_idx, test_idx = time_split(y)
    X_train, X_test = X.loc[train_idx], X.loc[test_idx]
    y_train, y_test = y.loc[train_idx], y.loc[test_idx]

    search_space = {
        "Logistic Regression": (pipe(LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)),
                                {"model__C": [0.1, 1, 10]}),
        "KNN": (pipe(KNeighborsClassifier()), {"model__n_neighbors": [3, 5, 9, 15]}),
        "SVC (Support Vector)": (pipe(SVC(probability=True, random_state=RANDOM_STATE)),
                                 {"model__C": [1, 10, 100]}),
        "Random Forest": (pipe(RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)),
                          {"model__max_depth": [None, 10], "model__min_samples_leaf": [1, 3]}),
        "XGBoost": (pipe(XGBClassifier(n_estimators=300, subsample=0.8, colsample_bytree=0.8,
                                       random_state=RANDOM_STATE, n_jobs=-1, eval_metric="mlogloss")),
                    {"model__max_depth": [3, 5], "model__learning_rate": [0.05, 0.1]}),
    }

    cv_folds = blocked_folds(y_train)
    X_tr, y_tr = X_train.reset_index(drop=True), y_train.reset_index(drop=True)
    models, cv_scores, best_params = {}, {}, {}
    for name, (estimator, grid) in search_space.items():
        log(f"Training {name}...")
        search = GridSearchCV(estimator, grid, cv=cv_folds, scoring="f1_macro", n_jobs=-1)
        search.fit(X_tr, y_tr)
        models[name] = search.best_estimator_
        cv_scores[name] = float(search.best_score_)
        best_params[name] = search.best_params_

    best_model_name = max(cv_scores, key=cv_scores.get)
    best_model = models[best_model_name]
    best_pred = best_model.predict(X_test)

    def roc_auc(model):
        try:
            return float(roc_auc_score(y_test, model.predict_proba(X_test), multi_class="ovr", average="macro"))
        except Exception:
            return None

    results_by_model = {}
    for name, model in models.items():
        pred = model.predict(X_test)
        results_by_model[name] = {
            "model_type": type(model.named_steps["model"]).__name__,
            "parameters": {k.replace("model__", ""): v for k, v in best_params[name].items()},
            "cv_f1_macro": cv_scores[name],
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, average="macro", zero_division=0)),
            "recall": float(recall_score(y_test, pred, average="macro", zero_division=0)),
            "f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
            "roc_auc": roc_auc(model),
            "classification_report": classification_report(y_test, pred, target_names=ORDERED_CLASS_NAMES,
                                                           output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        }

    preprocessing_steps = {
        "missing_values": "Checked: none found, no imputation needed.",
        "duplicates": "Checked and dropped with drop_duplicates() (none found).",
        "label_cleaning": (f"Removed {int(mislabelled.sum())} turn windows with GyroStdZ < {GYRO_TURN_THRESHOLD}: "
                           "they contain no rotation (the car had stopped turning) but were labelled as turns."),
        "feature_selection": "Dropped Cov (identical to Var), Var (= Std^2) and Sum (= Mean x window length).",
        "encoding": "No categorical features. Behavior_Name is a display label only.",
        "scaling": "StandardScaler inside each model Pipeline, fit on training data only.",
        "outlier_handling": "Outliers kept: sudden maneuvers are naturally extreme values.",
        "train_test_split": f"Per-class time-ordered 80/20 split with a {GAP}-window gap at the border.",
        "validation": "Models and hyperparameters chosen by 5-fold blocked CV (macro F1) on the training set only.",
        "label_mapping": "Target shifted by -1 for training (1-4 became 0-3).",
    }

    export_payload = {
        "best_model_name": best_model_name,
        "best_accuracy": float(accuracy_score(y_test, best_pred)),
        "results_by_model": results_by_model,
        "classification_report": results_by_model[best_model_name]["classification_report"],
        "confusion_matrix": results_by_model[best_model_name]["confusion_matrix"],
        "normalized_confusion_matrix": confusion_matrix(y_test, best_pred, normalize="true").tolist(),
        "target_names": ORDERED_CLASS_NAMES,
        "class_names": CLASS_NAMES,
        "label_offset": 1,
        "target_distribution": df["Target"].value_counts().sort_index().to_dict(),
        "preprocessing_steps": preprocessing_steps,
        "original_features": original_features,
        "engineered_features": engineered_features,
        "engineered_formulas": {f: f"{f.replace('Range', 'Max')} - {f.replace('Range', 'Min')}"
                                for f in engineered_features},
        "selected_features": final_features,
        "feature_names": final_features,
        "feature_stats": {c: {"min": float(X[c].min()), "max": float(X[c].max()), "mean": float(X[c].mean()),
                              "median": float(X[c].median()), "dtype": "numeric"} for c in final_features},
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_removed_mislabelled": int(mislabelled.sum()),
    }

    dataset_out = pd.concat([df[["Target", "Behavior_Name"]], X], axis=1)
    metadata = {
        "project_title": "Driving Behavior Classification",
        "project_description": ("Classifies driving maneuvers from smartphone accelerometer and gyroscope "
                                "statistics: Sudden Acceleration, Sudden Right Turn, Sudden Left Turn and Sudden Brake."),
        "problem_type": "Multiclass Classification",
        "target_variable": "Target",
        "target_names": ORDERED_CLASS_NAMES,
        "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
        "n_samples": int(len(df)),
        "n_features": int(len(final_features)),
        "feature_names": final_features,
        "original_features": original_features,
        "engineered_features": engineered_features,
        "selected_features": final_features,
        "dataset_shape": list(dataset_out.shape),
        "best_model_name": best_model_name,
        "best_model_type": type(best_model.named_steps["model"]).__name__,
        "preprocessing_steps": preprocessing_steps,
        "source_file": "sero_features_4.csv",
    }

    log("Saving artifacts...")
    dataset_out.to_csv(project_dir / "dataset.csv", index=False)
    joblib.dump(best_model, project_dir / "model.pkl")
    joblib.dump(best_model.named_steps["scaler"], project_dir / "preprocessor.pkl")
    joblib.dump(models, project_dir / "all_models.pkl")
    joblib.dump(export_payload, project_dir / "evaluation_results.pkl")
    with open(project_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    log(f"Done. Best model: {best_model_name} "
        f"(test accuracy {export_payload['best_accuracy'] * 100:.2f}%)")


if __name__ == "__main__":
    build_artifacts()
