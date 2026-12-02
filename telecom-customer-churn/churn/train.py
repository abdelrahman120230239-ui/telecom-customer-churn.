"""Tune four preprocessing pipelines, calibrate the winner and fix the policy."""
import argparse
import json
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.data import ARTIFACTS, REPORTS, SEED, SHA256, SOURCE, load_data, make_splits
from churn.policy import choose_threshold
from churn.schema import CATEGORICAL, FEATURES, NUMERIC, FeatureEngineering


def preprocessing():
    return ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), list(NUMERIC)),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), list(CATEGORICAL)),
    ])


def candidate_grids():
    return {
        "Dummy Classifier": (DummyClassifier(strategy="prior"), {}),
        "Logistic Regression": (LogisticRegression(max_iter=1000, random_state=SEED), {
            "C": [0.03, 0.1, 0.3, 1.0, 3.0],
            "class_weight": [None, "balanced"],
        }),
        "Random Forest": (RandomForestClassifier(n_estimators=150, random_state=SEED), {
            "max_depth": [5, 9, None],
            "min_samples_leaf": [5, 20],
            "class_weight": [None, "balanced"],
        }),
        "Gradient Boosting": (GradientBoostingClassifier(random_state=SEED), {
            "n_estimators": [100, 200],
            "learning_rate": [0.03, 0.08],
            "max_depth": [1, 2, 3],
        }),
    }


def train(jobs: int):
    partitions = make_splits(load_data())
    fit, calibration, policy = partitions.fit, partitions.calibration, partitions.policy
    ARTIFACTS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {"ap": "average_precision", "roc_auc": "roc_auc", "neg_brier": "neg_brier_score"}
    tuned, summaries, searches = {}, [], []
    for name, (estimator, grid) in candidate_grids().items():
        print(f"Tuning {name}", flush=True)
        pipeline = Pipeline([
            ("features", FeatureEngineering()),
            ("preprocessing", preprocessing()),
            ("model", estimator),
        ])
        search = GridSearchCV(
            pipeline, {f"model__{k}": v for k, v in grid.items()}, scoring=scoring,
            refit="ap", cv=cv, n_jobs=jobs, error_score="raise",
        ).fit(fit.loc[:, list(FEATURES)], fit["Churn"])
        tuned[name] = search.best_estimator_
        results = pd.DataFrame(search.cv_results_)
        columns = [
            column for column in results
            if column in {"params", "mean_fit_time"} or "_test_" in column
        ]
        results = results[columns].copy()
        results.insert(0, "model", name)
        results["params"] = results["params"].map(lambda params: json.dumps(params, sort_keys=True))
        searches.append(results)
        best = results.iloc[search.best_index_]
        summaries.append({
            "model": name, "cv_average_precision": search.best_score_,
            "cv_ap_std": best["std_test_ap"], "cv_roc_auc": best["mean_test_roc_auc"],
            "cv_brier": -best["mean_test_neg_brier"], "best_params": best["params"],
        })
    leaderboard = pd.DataFrame(summaries).sort_values(
        ["cv_average_precision", "model"], ascending=[False, True],
    )
    winner = leaderboard.iloc[0]["model"]
    calibrated = CalibratedClassifierCV(FrozenEstimator(tuned[winner]), method="sigmoid")
    calibrated.fit(calibration.loc[:, list(FEATURES)], calibration["Churn"])
    probabilities = calibrated.predict_proba(policy.loc[:, list(FEATURES)])[:, 1]
    threshold, sweep = choose_threshold(policy["Churn"], probabilities)
    background = fit.loc[:, list(FEATURES)].sample(n=24, random_state=SEED)
    metadata = {
        "winner": winner, "threshold": threshold, "seed": SEED,
        "source_url": SOURCE, "source_sha256": SHA256,
        "partitions": {
            name: {"rows": len(part), "churners": int(part["Churn"].sum())}
            for name, part in vars(partitions).items()
        },
        "versions": {
            "python": platform.python_version(), "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__, "numpy": np.__version__, "joblib": joblib.__version__,
        },
    }
    pd.concat(searches, ignore_index=True).to_csv(REPORTS / "hyperparameter_search.csv", index=False)
    leaderboard.to_csv(REPORTS / "cv_model_comparison.csv", index=False)
    sweep.to_csv(REPORTS / "threshold_policy_validation.csv", index=False)
    (REPORTS / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    joblib.dump(
        {"model": calibrated, "background": background, "metadata": metadata},
        ARTIFACTS / "churn_pipeline.joblib", compress=3,
    )
    joblib.dump(tuned, ARTIFACTS / "comparison_pipelines.joblib", compress=3)
    print(f"Selected {winner}, threshold {threshold:.2f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2, help="Parallel grid-search workers.")
    train(parser.parse_args().jobs)
