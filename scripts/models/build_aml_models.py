from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRANSACTIONS_PATH = PROJECT_ROOT / "data/processed/aml_transactions.parquet"
ACCOUNTS_PATH = PROJECT_ROOT / "data/processed/aml_account_risk_features.parquet"
MODEL_ROOT = PROJECT_ROOT / "models"
METRICS_PATH = PROJECT_ROOT / "outputs/evaluation/aml_model_metrics.csv"
IMPORTANCE_PATH = (
    PROJECT_ROOT / "outputs/explanations/aml_feature_importance.csv"
)
REGISTRY_PATH = MODEL_ROOT / "model_registry.json"
RANDOM_STATE = 20260804

TRANSACTION_NUMERIC_COLUMNS = [
    "amount_received",
    "amount_paid",
    "amount_difference",
    "conversion_ratio",
    "log_amount_paid",
    "hour",
    "is_weekend",
    "same_bank",
    "same_account",
    "cross_currency",
]
TRANSACTION_CATEGORICAL_COLUMNS = [
    "from_bank",
    "to_bank",
    "payment_format",
    "payment_currency",
    "receiving_currency",
    "day_of_week",
]
TRANSACTION_FEATURE_COLUMNS = (
    TRANSACTION_NUMERIC_COLUMNS + TRANSACTION_CATEGORICAL_COLUMNS
)
ANOMALY_FEATURE_COLUMNS = TRANSACTION_NUMERIC_COLUMNS
ACCOUNT_FEATURE_COLUMNS = [
    "total_transactions",
    "outgoing_events",
    "incoming_events",
    "total_outgoing_amount",
    "total_incoming_amount",
    "average_outgoing_amount",
    "average_incoming_amount",
    "maximum_transaction_amount",
    "unique_counterparties",
    "cross_currency_transaction_count",
    "cross_bank_transaction_count",
    "activity_duration_days",
]


def _escape(path: Path) -> str:
    return str(path.resolve()).replace("'", "''")


def _require_data() -> None:
    missing = [
        str(path.relative_to(PROJECT_ROOT))
        for path in (TRANSACTIONS_PATH, ACCOUNTS_PATH)
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Prepared data is missing: " + ", ".join(missing)
        )


def _load_transaction_sample(
    connection: duckdb.DuckDBPyConnection,
) -> tuple[pd.DataFrame, float]:
    relation = f"read_parquet('{_escape(TRANSACTIONS_PATH)}')"
    positive_count, negative_count = connection.execute(
        f"""
        SELECT
            SUM(CASE WHEN is_laundering = 1 THEN 1 ELSE 0 END),
            SUM(CASE WHEN is_laundering = 0 THEN 1 ELSE 0 END)
        FROM {relation}
        """
    ).fetchone()

    selected_columns = [
        "timestamp",
        "is_laundering",
        *TRANSACTION_FEATURE_COLUMNS,
    ]
    select_list = ", ".join(f'"{column}"' for column in selected_columns)

    # Retain every positive record and a deterministic 4% sample of negatives.
    frame = connection.execute(
        f"""
        SELECT {select_list}
        FROM {relation}
        WHERE is_laundering = 1
           OR MOD(hash(transaction_id), 1000000) < 40000
        ORDER BY timestamp
        """
    ).fetch_df()

    sampled_negative_count = int((frame["is_laundering"] == 0).sum())
    negative_weight = (
        float(negative_count) / sampled_negative_count
        if sampled_negative_count
        else 1.0
    )

    frame["sample_weight"] = np.where(
        frame["is_laundering"].astype(int) == 1,
        1.0,
        negative_weight,
    )

    return frame, float(positive_count + negative_count)


def _transaction_splits(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ordered = frame.sort_values("timestamp").reset_index(drop=True)
    first_cut = int(len(ordered) * 0.70)
    second_cut = int(len(ordered) * 0.85)

    return (
        ordered.iloc[:first_cut].copy(),
        ordered.iloc[first_cut:second_cut].copy(),
        ordered.iloc[second_cut:].copy(),
    )


def _prepare_transaction_types(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = frame.copy()

    for column in TRANSACTION_NUMERIC_COLUMNS:
        prepared[column] = pd.to_numeric(
            prepared[column],
            errors="coerce",
        )

    for column in TRANSACTION_CATEGORICAL_COLUMNS:
        prepared[column] = prepared[column].astype("string").fillna("Unknown")

    prepared["is_laundering"] = prepared["is_laundering"].astype(int)

    return prepared


def _tune_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> float:
    positive_probabilities = probabilities[probabilities > 0]
    minimum = (
        max(float(positive_probabilities.min()), 1e-7)
        if positive_probabilities.size
        else 1e-7
    )
    candidates = np.unique(
        np.concatenate(
            [
                np.geomspace(
                    minimum,
                    max(float(probabilities.max()), 1e-5),
                    250,
                ),
                np.quantile(
                    probabilities,
                    np.linspace(0.50, 0.9995, 250),
                ),
            ]
        )
    )
    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in candidates:
        predictions = (probabilities >= threshold).astype(int)
        score = f1_score(
            labels,
            predictions,
            sample_weight=sample_weight,
            zero_division=0,
        )

        if score > best_f1:
            best_f1 = float(score)
            best_threshold = float(threshold)

    return best_threshold


def _metric_rows(
    model_name: str,
    task: str,
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    sample_weight: np.ndarray | None = None,
) -> list[dict[str, object]]:
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
        sample_weight=sample_weight,
    )
    values = {
        "accuracy": accuracy_score(
            labels,
            predictions,
            sample_weight=sample_weight,
        ),
        "precision": precision_score(
            labels,
            predictions,
            sample_weight=sample_weight,
            zero_division=0,
        ),
        "recall": recall_score(
            labels,
            predictions,
            sample_weight=sample_weight,
            zero_division=0,
        ),
        "f1": f1_score(
            labels,
            predictions,
            sample_weight=sample_weight,
            zero_division=0,
        ),
        "roc_auc": roc_auc_score(
            labels,
            probabilities,
            sample_weight=sample_weight,
        ),
        "pr_auc": average_precision_score(
            labels,
            probabilities,
            sample_weight=sample_weight,
        ),
        "threshold": threshold,
        "true_negative": matrix[0, 0],
        "false_positive": matrix[0, 1],
        "false_negative": matrix[1, 0],
        "true_positive": matrix[1, 1],
    }

    return [
        {
            "model_name": model_name,
            "task": task,
            "split": "test",
            "metric": metric,
            "value": float(value),
        }
        for metric, value in values.items()
    ]


def _train_transaction_models(
    connection: duckdb.DuckDBPyConnection,
) -> tuple[list[dict[str, object]], list[pd.DataFrame], dict]:
    frame, population_rows = _load_transaction_sample(connection)
    train, validation, test = _transaction_splits(frame)
    train = _prepare_transaction_types(train)
    validation = _prepare_transaction_types(validation)
    test = _prepare_transaction_types(test)

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                TRANSACTION_NUMERIC_COLUMNS,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        (
                            "imputer",
                            SimpleImputer(strategy="most_frequent"),
                        ),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="infrequent_if_exist",
                                min_frequency=10,
                            ),
                        ),
                    ]
                ),
                TRANSACTION_CATEGORICAL_COLUMNS,
            ),
        ],
        sparse_threshold=0.3,
    )
    classifier = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                LogisticRegression(
                    max_iter=400,
                    solver="liblinear",
                    C=1.0,
                ),
            ),
        ]
    )
    classifier.fit(
        train[TRANSACTION_FEATURE_COLUMNS],
        train["is_laundering"],
        model__sample_weight=train["sample_weight"],
    )
    validation_probability = classifier.predict_proba(
        validation[TRANSACTION_FEATURE_COLUMNS]
    )[:, 1]
    classification_threshold = _tune_threshold(
        validation["is_laundering"].to_numpy(),
        validation_probability,
        validation["sample_weight"].to_numpy(),
    )
    test_probability = classifier.predict_proba(
        test[TRANSACTION_FEATURE_COLUMNS]
    )[:, 1]

    classifier_artifact = {
        "artifact_version": "1.0",
        "model_name": "transaction_risk_classifier",
        "task": "classification",
        "pipeline": classifier,
        "feature_columns": TRANSACTION_FEATURE_COLUMNS,
        "numeric_columns": TRANSACTION_NUMERIC_COLUMNS,
        "categorical_columns": TRANSACTION_CATEGORICAL_COLUMNS,
        "threshold": classification_threshold,
        "medium_threshold": classification_threshold * 0.5,
        "training_rows": len(train),
        "population_rows": int(population_rows),
    }
    joblib.dump(
        classifier_artifact,
        MODEL_ROOT / "transaction_classifier.joblib",
        compress=3,
    )

    feature_names = classifier.named_steps[
        "preprocessor"
    ].get_feature_names_out()
    coefficients = classifier.named_steps["model"].coef_[0]
    classifier_importance = pd.DataFrame(
        {
            "model_name": "Transaction Risk Classifier",
            "task": "classification",
            "feature": feature_names,
            "importance": np.abs(coefficients),
            "direction": np.sign(coefficients),
            "coefficient": coefficients,
        }
    )

    normal_train = train.loc[
        train["is_laundering"] == 0,
        ANOMALY_FEATURE_COLUMNS,
    ]

    if len(normal_train) > 120000:
        normal_train = normal_train.sample(
            120000,
            random_state=RANDOM_STATE,
        )

    anomaly_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                IsolationForest(
                    n_estimators=160,
                    max_samples=4096,
                    contamination="auto",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    anomaly_pipeline.fit(normal_train)
    raw_train_scores = -anomaly_pipeline.decision_function(normal_train)
    quantile_probabilities = np.linspace(0.0, 1.0, 1001)
    quantile_scores = np.quantile(
        raw_train_scores,
        quantile_probabilities,
    )
    raw_test_scores = -anomaly_pipeline.decision_function(
        test[ANOMALY_FEATURE_COLUMNS]
    )
    anomaly_probability = np.interp(
        raw_test_scores,
        quantile_scores,
        quantile_probabilities,
        left=0.0,
        right=1.0,
    )
    anomaly_threshold = 0.995

    # Convert boolean-style anomaly features to ordinary float values before
    # calculating robust distribution statistics. This keeps the model inputs
    # unchanged while avoiding pandas/NumPy quantile interpolation errors on
    # boolean dtypes.
    robust_statistics_frame = normal_train.apply(
        pd.to_numeric,
        errors="coerce",
    ).astype("float64")

    medians = robust_statistics_frame.median().to_dict()
    first_quartile = robust_statistics_frame.quantile(0.25).to_dict()
    third_quartile = robust_statistics_frame.quantile(0.75).to_dict()

    anomaly_artifact = {
        "artifact_version": "1.0",
        "model_name": "transaction_anomaly_detector",
        "task": "anomaly_detection",
        "pipeline": anomaly_pipeline,
        "feature_columns": ANOMALY_FEATURE_COLUMNS,
        "quantile_probabilities": quantile_probabilities,
        "quantile_scores": quantile_scores,
        "threshold": anomaly_threshold,
        "robust_median": medians,
        "robust_iqr": {
            column: max(
                float(third_quartile[column] - first_quartile[column]),
                1e-9,
            )
            for column in medians
        },
    }
    joblib.dump(
        anomaly_artifact,
        MODEL_ROOT / "transaction_anomaly_detector.joblib",
        compress=3,
    )

    top_count = max(100, len(test) // 200)
    top_anomalies = test.iloc[
        np.argsort(anomaly_probability)[-top_count:]
    ]
    anomaly_importance_rows = []

    for column in ANOMALY_FEATURE_COLUMNS:
        values = pd.to_numeric(
            top_anomalies[column],
            errors="coerce",
        ).fillna(medians.get(column, 0.0))
        iqr = anomaly_artifact["robust_iqr"].get(column, 1.0)
        importance = float(
            np.mean(np.abs((values - medians.get(column, 0.0)) / iqr))
        )
        anomaly_importance_rows.append(
            {
                "model_name": "Transaction Anomaly Detector",
                "task": "anomaly_detection",
                "feature": column,
                "importance": importance,
                "direction": 1.0,
                "coefficient": np.nan,
            }
        )

    metrics = _metric_rows(
        "Transaction Risk Classifier",
        "classification",
        test["is_laundering"].to_numpy(),
        test_probability,
        classification_threshold,
        test["sample_weight"].to_numpy(),
    )
    metrics.extend(
        _metric_rows(
            "Transaction Anomaly Detector",
            "anomaly_detection",
            test["is_laundering"].to_numpy(),
            anomaly_probability,
            anomaly_threshold,
            test["sample_weight"].to_numpy(),
        )
    )

    metadata = {
        "transaction_classifier_threshold": classification_threshold,
        "transaction_anomaly_threshold": anomaly_threshold,
        "transaction_population_rows": int(population_rows),
        "transaction_development_sample_rows": int(len(frame)),
        "transaction_training_sample_rows": int(len(train)),
        "transaction_validation_sample_rows": int(len(validation)),
        "transaction_test_sample_rows": int(len(test)),
        "transaction_negative_sampling_rule": (
            "retain every positive transaction and a deterministic 4% sample "
            "of negative transactions"
        ),
        "transaction_split_rule": (
            "chronological 70% train / 15% validation / 15% test"
        ),
        "transaction_test_weighted_rows": float(
            test["sample_weight"].sum()
        ),
        "transaction_anomaly_training_normal_rows": int(len(normal_train)),
        "transaction_outcome_counts_are_weighted": True,
    }

    return (
        metrics,
        [classifier_importance, pd.DataFrame(anomaly_importance_rows)],
        metadata,
    )


def _load_accounts(
    connection: duckdb.DuckDBPyConnection,
) -> pd.DataFrame:
    relation = f"read_parquet('{_escape(ACCOUNTS_PATH)}')"

    return connection.execute(
        f"""
        SELECT
            total_transactions,
            outgoing_events,
            incoming_events,
            total_outgoing_amount,
            total_incoming_amount,
            average_outgoing_amount,
            average_incoming_amount,
            maximum_transaction_amount,
            unique_counterparties,
            cross_currency_transaction_count,
            cross_bank_transaction_count,
            date_diff(
                'second',
                first_activity_timestamp,
                last_activity_timestamp
            ) / 86400.0 AS activity_duration_days,
            has_laundering_activity
        FROM {relation}
        """
    ).fetch_df()


def _train_account_model(
    connection: duckdb.DuckDBPyConnection,
) -> tuple[list[dict[str, object]], pd.DataFrame, dict]:
    frame = _load_accounts(connection)
    features = frame[ACCOUNT_FEATURE_COLUMNS]
    labels = frame["has_laundering_activity"].astype(int).to_numpy()
    indexes = np.arange(len(frame))
    train_indexes, temporary_indexes = train_test_split(
        indexes,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=labels,
    )
    validation_indexes, test_indexes = train_test_split(
        temporary_indexes,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=labels[temporary_indexes],
    )
    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=250,
                    solver="lbfgs",
                    class_weight="balanced",
                    C=0.5,
                ),
            ),
        ]
    )
    pipeline.fit(features.iloc[train_indexes], labels[train_indexes])
    validation_probability = pipeline.predict_proba(
        features.iloc[validation_indexes]
    )[:, 1]
    threshold = _tune_threshold(
        labels[validation_indexes],
        validation_probability,
    )
    test_probability = pipeline.predict_proba(
        features.iloc[test_indexes]
    )[:, 1]
    artifact = {
        "artifact_version": "1.0",
        "model_name": "account_risk_model",
        "task": "account_risk",
        "pipeline": pipeline,
        "feature_columns": ACCOUNT_FEATURE_COLUMNS,
        "threshold": threshold,
        "medium_threshold": threshold * 0.5,
        "training_rows": len(train_indexes),
    }
    joblib.dump(
        artifact,
        MODEL_ROOT / "account_risk_model.joblib",
        compress=3,
    )
    coefficients = pipeline.named_steps["model"].coef_[0]
    importance = pd.DataFrame(
        {
            "model_name": "Account Risk Model",
            "task": "account_risk",
            "feature": ACCOUNT_FEATURE_COLUMNS,
            "importance": np.abs(coefficients),
            "direction": np.sign(coefficients),
            "coefficient": coefficients,
        }
    )
    metrics = _metric_rows(
        "Account Risk Model",
        "account_risk",
        labels[test_indexes],
        test_probability,
        threshold,
    )
    metadata = {
        "account_model_threshold": threshold,
        "account_source_rows": int(len(frame)),
        "account_training_rows": int(len(train_indexes)),
        "account_validation_rows": int(len(validation_indexes)),
        "account_test_rows": int(len(test_indexes)),
        "account_split_rule": (
            "stratified random 70% train / 15% validation / 15% test"
        ),
        "account_outcome_counts_are_weighted": False,
    }

    return metrics, importance, metadata


def main() -> None:
    _require_data()
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    IMPORTANCE_PATH.parent.mkdir(parents=True, exist_ok=True)

    with duckdb.connect(database=":memory:") as connection:
        transaction_metrics, transaction_importance, transaction_metadata = (
            _train_transaction_models(connection)
        )
        account_metrics, account_importance, account_metadata = (
            _train_account_model(connection)
        )

    metrics = pd.DataFrame(transaction_metrics + account_metrics)
    importance = pd.concat(
        [*transaction_importance, account_importance],
        ignore_index=True,
    )
    metrics.to_csv(METRICS_PATH, index=False)
    importance.to_csv(IMPORTANCE_PATH, index=False)
    registry = {
        "artifact_version": "1.0",
        "built_at": datetime.now(timezone.utc).isoformat(),
        "models": {
            "transaction_classifier": transaction_metadata,
            "transaction_anomaly_detector": {
                "transaction_anomaly_threshold": transaction_metadata[
                    "transaction_anomaly_threshold"
                ]
            },
            "account_risk_model": account_metadata,
        },
    }
    REGISTRY_PATH.write_text(
        json.dumps(registry, indent=2),
        encoding="utf-8",
    )

    print("AML model artifacts were created successfully.")
    print(f"Models: {MODEL_ROOT.relative_to(PROJECT_ROOT)}")
    print(f"Metrics: {METRICS_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Importance: {IMPORTANCE_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
