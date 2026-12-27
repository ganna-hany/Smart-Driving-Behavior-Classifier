# Smart Driving Behavior Classifier

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-boosting-2C8EBB)
![pandas](https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white)
![GUI](https://img.shields.io/badge/GUI-CustomTkinter-1f6feb)

A **Python** project that recognises sudden driving maneuvers from smartphone **accelerometer and gyroscope** data.
It covers the full workflow: data checking and cleaning, feature engineering, leak-free evaluation, model comparison and tuning, and a desktop app that predicts maneuvers.

The four classes are **Sudden Acceleration**, **Sudden Brake**, **Sudden Right Turn** and **Sudden Left Turn**.

| Best model | Test accuracy | Macro F1 | Test windows |
| --- | --- | --- | --- |
| Random Forest | **96.83%** | 0.965 | 189 |

## Screenshots

<!-- Add your own screenshots to a docs/ folder with these names -->
![Prediction page](docs/gui_prediction.png)
![Model evaluation page](docs/gui_evaluation.png)

## Python in this project

Everything is written in Python. The parts below are plain Python code, not notebook output.

| Area | What was written in Python |
| --- | --- |
| Data pipeline | `pandas` and `NumPy` for validation (`assert` checks that columns are duplicates), label cleaning, and a reusable `build_features()` function |
| Leak-free evaluation | A custom `time_split()` (time-ordered split with a gap) and a custom `blocked_folds()` generator passed to `GridSearchCV` |
| Machine learning | `scikit-learn` `Pipeline` objects (scaler + model) for 5 models, hyperparameter search, macro F1 scoring, and `XGBoost` |
| Reusable module | `train_artifacts.py`: a standalone script with typed functions that rebuilds all models and result files |
| Desktop application | `GUI.py` (about 750 lines): an `ArtifactStore` class that loads data and models, and an `App` class with 9 pages, embedded `matplotlib` charts, input validation and a session history |
| Robustness | The app detects missing or incompatible saved models and rebuilds them automatically with a clear error message if that fails |
| Packaging | `requirements.txt`, a `run.bat` launcher, `pathlib` paths and `joblib` model persistence |

### Code highlights

A time-ordered split with a gap, so overlapping sensor windows never fall on both sides of the train/test border:

```python
def time_split(labels: pd.Series, test_fraction=TEST_FRACTION, gap=GAP):
    train_idx, test_idx = [], []
    for c in sorted(labels.unique()):
        idx = labels[labels == c].index.tolist()
        cut = int(len(idx) * (1 - test_fraction))
        train_idx += idx[: cut - gap // 2]
        test_idx += idx[cut + gap // 2:]
    return train_idx, test_idx
```

Feature selection and engineering in one function:

```python
def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    keep = [c for c in frame.columns
            if c not in ("Target", "Behavior_Name")
            and not any(tag in c for tag in ("Cov", "Var", "Sum"))]
    X = frame[keep].copy()
    for s in ["Acc", "Gyro"]:
        for a in "XYZ":
            X[f"{s}Range{a}"] = frame[f"{s}Max{a}"] - frame[f"{s}Min{a}"]
    return X
```

## How it works

1. **Check the data.** No missing values or duplicates. Plotting rotation strength in recording order showed that the end of the Left Turn recording has almost no rotation, so 67 mislabelled turn windows were removed.
2. **Select features.** 18 columns that duplicate others (`Cov`, `Var`, `Sum`) were dropped and 6 range features (`Max - Min`) were added, giving 48 features.
3. **Split without leakage.** Each class is split in time order (first 80% train, last 20% test) with a 10-window gap.
4. **Compare five models** inside pipelines: Logistic Regression, KNN, SVC, Random Forest and XGBoost.
5. **Tune and choose** with `GridSearchCV` and 5-fold blocked cross-validation on the training set only. The test set is used once.
6. **Predict** with the desktop app, which shows the maneuver, the confidence and the probability of every class.

### Results (189 held-out test windows)

| Model | CV macro F1 | Accuracy | F1 (macro) |
| --- | --- | --- | --- |
| Logistic Regression | 0.903 | 94.18% | 0.941 |
| KNN | 0.916 | 94.71% | 0.947 |
| SVC | 0.912 | 95.77% | 0.958 |
| **Random Forest** | **0.920** | **96.83%** | **0.965** |
| XGBoost | 0.853 | 87.30% | 0.872 |

Fixing the labels mattered more than the algorithm: the first version of the project reached about 76% accuracy.

## Dataset

Kaggle: [Driving Behavior](https://www.kaggle.com/datasets/outofskills/driving-behavior).
1,102 rows, 60 sensor features and the target label. Each row summarises a window of about 14 phone readings with statistics per axis (mean, std, min, max, median, skew, kurtosis and more) for both sensors.

## Quick start

Requires Python 3.10 or newer.

```bash
git clone https://github.com/ganna-hany/Smart-Driving-Behavior-Classifier.git
cd Smart-Driving-Behavior-Classifier
pip install -r requirements.txt
python GUI.py
```

On Windows you can also double-click `run.bat`. On the first launch the app trains the models automatically (about one minute) and then opens.
To repeat the full analysis, open `Driving_Behavior_Classification.ipynb` and run all cells.

## Project structure

| File | Purpose |
| --- | --- |
| `GUI.py` | Desktop application |
| `train_artifacts.py` | Rebuilds the saved models and results |
| `Driving_Behavior_Classification.ipynb` | Analysis, cleaning, training and evaluation |
| `sero_features_4.csv` | Original dataset |
| `dataset.csv`, `metadata.json` | Cleaned data and project information used by the app |
| `requirements.txt`, `run.bat` | Dependencies and Windows launcher |

The `.pkl` model files are generated on the first run.


**Ganna Hany**: [github.com/ganna-hany](https://github.com/ganna-hany)
