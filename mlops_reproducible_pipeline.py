from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import train_test_split

FEATURE_COLS = ["temperature_c", "vibration_mms", "current_a"]
TARGET_COL = "failure"


def lock_global_seeds(seed: int = 42) -> None:
    """Khóa đồng bộ các nguồn sinh số ngẫu nhiên để đảm bảo tái lập 100%."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def load_params(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Đọc siêu tham số huấn luyện từ tệp cấu hình YAML."""
    path = Path(params_path)
    if not path.exists():
        return {
            "n_samples": 1000,
            "seed": 42,
            "n_estimators": 100,
            "max_depth": 6,
            "min_pr_auc": 0.70,
            "model_name": "aiot-failure-detector",
        }
    loaded: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return dict(loaded.get("train", {}))


def generate_aiot_dataset(
    n_samples: int = 1000,
    seed: int = 42,
    temp_shift: float = 0.0,
) -> pd.DataFrame:
    """Tạo tập dữ liệu cảm biến động cơ AIoT có thể tái lập hoàn toàn."""
    rng = np.random.default_rng(seed)
    temperature_c = rng.normal(loc=70.0 + temp_shift, scale=12.0, size=n_samples)
    vibration_mms = np.clip(
        rng.normal(loc=4.5 + temp_shift * 0.15, scale=1.8, size=n_samples),
        0.1,
        None,
    )
    current_a = rng.normal(loc=15.0, scale=2.5, size=n_samples)

    logits = 0.18 * (temperature_c - 85.0) + 0.9 * (vibration_mms - 6.5) + 0.15 * (current_a - 16.0)
    probs = 1.0 / (1.0 + np.exp(-logits))
    failure = (rng.random(n_samples) < probs).astype(int)

    return pd.DataFrame(
        {
            "temperature_c": temperature_c,
            "vibration_mms": vibration_mms,
            "current_a": current_a,
            "failure": failure,
        }
    )


def validate_dataset(df: pd.DataFrame) -> None:
    """Tầng 1 Kiểm thử ML: Kiểm tra Schema, NaN/Inf và biên vật lý."""
    required = set(FEATURE_COLS + [TARGET_COL])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột bắt buộc: {missing}")
    if df[FEATURE_COLS + [TARGET_COL]].isna().any().any():
        raise ValueError("Dữ liệu chứa giá trị NaN!")
    if not np.isfinite(df[FEATURE_COLS].to_numpy()).all():
        raise ValueError("Dữ liệu chứa giá trị vô cực (Inf)!")
    if not df["temperature_c"].between(-20.0, 200.0).all():
        raise ValueError("Nhiệt độ vượt ngoài biên vật lý [-20, 200] °C!")
    if df[TARGET_COL].nunique() < 2:
        raise ValueError("Nhãn mục tiêu bị suy biến về 1 lớp duy nhất!")


def compute_psi(
    baseline: np.ndarray[Any, Any],
    current: np.ndarray[Any, Any],
    n_bins: int = 10,
    eps: float = 1e-4,
) -> float:
    """Tính chỉ số PSI bằng biên phân vị cố định từ tập Baseline và làm mượt eps."""
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    bin_edges = np.quantile(baseline, quantiles)
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf
    bin_edges = np.unique(bin_edges)

    base_counts, _ = np.histogram(baseline, bins=bin_edges)
    curr_counts, _ = np.histogram(current, bins=bin_edges)

    expected = np.clip(base_counts / len(baseline), eps, None)
    actual = np.clip(curr_counts / len(current), eps, None)

    psi_value = float(np.sum((actual - expected) * np.log(actual / expected)))
    return round(psi_value, 4)


def check_data_drift(
    baseline_df: pd.DataFrame,
    prod_df: pd.DataFrame,
) -> dict[str, Any]:
    """Đo đồng thời PSI và KS-Test (ngưỡng kép) cho từng cảm biến."""
    report: dict[str, Any] = {}
    for col in FEATURE_COLS:
        base_vals = baseline_df[col].to_numpy()
        prod_vals = prod_df[col].to_numpy()
        psi = compute_psi(base_vals, prod_vals, n_bins=10)
        ks_stat, p_val = ks_2samp(base_vals, prod_vals)
        is_critical = bool((psi >= 0.25) or (p_val < 0.05 and ks_stat >= 0.15))
        report[col] = {
            "psi": psi,
            "ks_stat": round(float(ks_stat), 4),
            "p_value": round(float(p_val), 6),
            "status": ("CRITICAL_DRIFT" if is_critical else ("WARNING" if psi >= 0.10 else "STABLE")),
        }
    return report


def run_reproducible_training(
    n_samples: int = 1000,
    seed: int = 42,
    n_estimators: int = 100,
    max_depth: int = 6,
    min_pr_auc: float = 0.70,
    model_name: str = "aiot-failure-detector",
    tracking_uri: str = "sqlite:///mlflow.db",
    metrics_path: str | Path = "metrics_week7.json",
) -> dict[str, Any]:
    """Quy trình huấn luyện tái lập + Quality Gate + Đăng ký MLflow Model Registry."""
    lock_global_seeds(seed)
    df = generate_aiot_dataset(n_samples=n_samples, seed=seed, temp_shift=0.0)
    validate_dataset(df)

    x_train, x_test, y_train, y_test = train_test_split(
        df[FEATURE_COLS],
        df[TARGET_COL],
        test_size=0.2,
        stratify=df[TARGET_COL],
        random_state=seed,
    )

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=seed,
        n_jobs=1,
    )
    model.fit(x_train, y_train)

    y_prob = model.predict_proba(x_test)[:, 1]
    pr_auc = float(average_precision_score(y_test, y_prob))
    brier = float(brier_score_loss(y_test, y_prob))

    # Tầng 3: Quality Gate
    passed_gate = pr_auc >= min_pr_auc

    # Tầng 4: Behavioral Test (Directional Expectation)
    sample_normal = pd.DataFrame([{"temperature_c": 65.0, "vibration_mms": 3.5, "current_a": 14.0}])
    sample_overheat = pd.DataFrame([{"temperature_c": 115.0, "vibration_mms": 9.5, "current_a": 14.0}])
    p_normal = float(model.predict_proba(sample_normal)[0, 1])
    p_overheat = float(model.predict_proba(sample_overheat)[0, 1])
    passed_behavior = bool(p_overheat >= p_normal)

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("week7_mlops_reproducible")

    registered_version: str | None = None
    with mlflow.start_run(run_name=f"rf_seed{seed}_d{max_depth}") as run:
        mlflow.log_params(
            {
                "seed": seed,
                "n_estimators": n_estimators,
                "max_depth": max_depth,
            }
        )
        mlflow.log_metrics(
            {
                "pr_auc": pr_auc,
                "brier_score": brier,
                "p_normal": p_normal,
                "p_overheat": p_overheat,
            }
        )

        signature = infer_signature(x_train, model.predict_proba(x_train))
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            serialization_format="cloudpickle",
            registered_model_name=(model_name if (passed_gate and passed_behavior) else None),
        )

        if passed_gate and passed_behavior:
            client = MlflowClient(tracking_uri=tracking_uri)
            versions = client.search_model_versions(f"name='{model_name}' and run_id='{run.info.run_id}'")
            if versions:
                registered_version = str(versions[0].version)
                client.set_registered_model_alias(model_name, "challenger", registered_version)
                client.set_model_version_tag(model_name, registered_version, "quality_gate", "passed")

    prod_summer_df = generate_aiot_dataset(n_samples=n_samples, seed=seed + 1, temp_shift=12.0)
    drift_report = check_data_drift(df, prod_summer_df)

    result = {
        "pr_auc": round(pr_auc, 4),
        "brier_score": round(brier, 4),
        "passed_gate": passed_gate,
        "passed_behavior": passed_behavior,
        "registered_version": registered_version,
        "drift_report": drift_report,
    }
    Path(metrics_path).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    cfg = load_params()
    summary = run_reproducible_training(**cfg)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
