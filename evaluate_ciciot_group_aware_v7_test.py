from pathlib import Path
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "independent_fl_v6" / "CICIoT2023"
MODEL_PATH = ROOT / "models" / "independent_fl_v7" / "CICIoT2023" / "ciciot_group_aware_v7_federated_mlp.keras"
SCALER_PATH = DATA_DIR / "scaler_group_aware_v7.npz"
RESULT_DIR = ROOT / "results" / "independent_fl_v7" / "CICIoT2023"
TEST_PATH = DATA_DIR / "test.csv"

def main():
    required = [MODEL_PATH, SCALER_PATH, TEST_PATH, DATA_DIR / "metadata.json"]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    metrics_path = RESULT_DIR / "group_aware_v7_test_metrics.json"
    if metrics_path.exists():
        raise FileExistsError(
            f"V7 test metrics already exist: {metrics_path}\n"
            "Refusing to evaluate the test set again. Preserve the first result."
        )

    metadata = json.loads((DATA_DIR / "metadata.json").read_text(encoding="utf-8"))
    features = metadata["feature_columns"]
    classes = metadata["class_names"]
    if len(features) != 39 or len(classes) != 34:
        raise ValueError(f"Unexpected schema: {len(features)} features, {len(classes)} classes")

    scaler = np.load(SCALER_PATH, allow_pickle=False)
    mean, std = scaler["mean"], scaler["std"]
    if scaler["features"].tolist() != features:
        raise ValueError("V7 scaler feature order does not match metadata")

    print("Loading frozen V7 best-validation checkpoint...", flush=True)
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    print("Evaluating the V7 test set once. Do not use these results to tune V7.", flush=True)

    y_parts, pred_parts = [], []
    total_loss, total_rows = 0.0, 0
    for chunk_no, frame in enumerate(
        pd.read_csv(TEST_PATH, usecols=features + ["label_id"],
                    chunksize=20000, low_memory=False), 1
    ):
        x = frame[features].apply(pd.to_numeric, errors="coerce")
        x = x.replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy("float32")
        x = (x - mean) / std
        np.clip(x, -15, 15, out=x)
        y = frame["label_id"].to_numpy("int32")
        if np.any((y < 0) | (y >= len(classes))):
            raise ValueError("Invalid label_id in test data")
        probabilities = model.predict(x, batch_size=256, verbose=0)
        predictions = probabilities.argmax(axis=1).astype("int32")
        losses = tf.keras.losses.sparse_categorical_crossentropy(y, probabilities).numpy()
        total_loss += float(losses.sum())
        total_rows += len(y)
        y_parts.append(y)
        pred_parts.append(predictions)
        print(f"  Evaluated {total_rows:,} test records", flush=True)

    y_true = np.concatenate(y_parts)
    y_pred = np.concatenate(pred_parts)
    labels = np.arange(len(classes))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    metrics = {
        "loss": total_loss / total_rows,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "weighted_precision": precision_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
        "weighted_recall": recall_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
        "dataset": "CICIoT2023",
        "experiment": "group_aware_v7_equal_natural_sqrt_sampling",
        "model": "Tabular MLP",
        "federated_method": "sample-count-weighted FedAvg, three clients",
        "best_round": 9,
        "test_records": int(total_rows),
        "number_of_classes": len(classes),
        "scaler_fit": "training clients only",
        "sampling": "50% natural class frequency + 50% square-root frequency",
        "checkpoint_selection": "0.5 * validation_accuracy + 0.5 * validation_macro_f1",
        "test_used_for_selection": False
    }

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=classes,
        output_dict=True, zero_division=0
    )
    pd.DataFrame(report).T.to_csv(
        RESULT_DIR / "group_aware_v7_test_classification_report.csv",
        index_label="class"
    )
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(
        RESULT_DIR / "group_aware_v7_test_confusion_matrix.csv",
        index_label="actual_class"
    )
    print("\n========== V7 FINAL TEST RESULTS ==========")
    print(json.dumps(metrics, indent=2))
    print("\nSaved:")
    print(metrics_path)
    print(RESULT_DIR / "group_aware_v7_test_classification_report.csv")
    print(RESULT_DIR / "group_aware_v7_test_confusion_matrix.csv")
    print("\nV7 test evaluation complete. Do not use the test set for further tuning.")

if __name__ == "__main__":
    main()
