from pathlib import Path
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "independent_fl_v6" / "CICIoT2023"
MODEL_PATH = ROOT / "models" / "independent_fl_v6" / "CICIoT2023" / "ciciot_group_aware_v6_federated_mlp.keras"
RESULT_DIR = ROOT / "results" / "independent_fl_v6" / "CICIoT2023"
VAL_PATH = DATA_DIR / "validation.csv"
SCALER_PATH = DATA_DIR / "scaler_group_aware_v6.npz"

def main():
    for p in (MODEL_PATH, VAL_PATH, SCALER_PATH, DATA_DIR / "metadata.json"):
        if not p.exists():
            raise FileNotFoundError(p)

    meta = json.loads((DATA_DIR / "metadata.json").read_text(encoding="utf-8"))
    features = meta["feature_columns"]
    classes = meta["class_names"]
    if len(features) != 39 or len(classes) != 34:
        raise ValueError(f"Unexpected schema: {len(features)} features, {len(classes)} classes")

    scaler = np.load(SCALER_PATH, allow_pickle=False)
    mean, std = scaler["mean"], scaler["std"]
    saved_features = scaler["features"].tolist()
    if saved_features != features:
        raise ValueError("Scaler feature order does not match metadata feature order")

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    ys, preds = [], []
    print("Evaluating validation.csv only. The test set will NOT be opened.", flush=True)
    for i, df in enumerate(pd.read_csv(VAL_PATH, usecols=features + ["label_id"],
                                       chunksize=20000, low_memory=False), 1):
        x = df[features].apply(pd.to_numeric, errors="coerce")
        x = x.replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy("float32")
        x = (x - mean) / std
        np.clip(x, -15, 15, out=x)
        y = df["label_id"].to_numpy("int32")
        if np.any((y < 0) | (y >= len(classes))):
            raise ValueError("Invalid label_id in validation data")
        prob = model.predict(x, batch_size=256, verbose=0)
        ys.append(y)
        preds.append(prob.argmax(axis=1).astype("int32"))
        print(f"  Processed {sum(len(a) for a in ys):,} validation rows", flush=True)

    y = np.concatenate(ys)
    pred = np.concatenate(preds)
    labels = np.arange(len(classes))
    report = classification_report(y, pred, labels=labels, target_names=classes,
                                   output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report).T
    cm = confusion_matrix(y, pred, labels=labels)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = RESULT_DIR / "v6_validation_classification_report.csv"
    cm_path = RESULT_DIR / "v6_validation_confusion_matrix.csv"
    report_df.to_csv(report_path, index_label="class")
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(cm_path, index_label="actual_class")

    rows = []
    for i, actual in enumerate(classes):
        for j, predicted in enumerate(classes):
            if i != j and cm[i, j] > 0:
                rows.append((actual, predicted, int(cm[i, j]), int(cm[i].sum()),
                             float(cm[i, j] / max(cm[i].sum(), 1))))
    conf = pd.DataFrame(rows, columns=["actual_class", "predicted_as", "misclassified_records",
                                      "actual_class_support", "share_of_actual_class"])
    if not conf.empty:
        conf = conf.sort_values("misclassified_records", ascending=False)
    conf_path = RESULT_DIR / "v6_validation_top_confusions.csv"
    conf.head(50).to_csv(conf_path, index=False)

    class_df = report_df.loc[classes, ["precision", "recall", "f1-score", "support"]].copy()
    class_df["support"] = class_df["support"].astype(int)
    print("\n========== V6 VALIDATION DIAGNOSTICS ==========")
    print(f"Validation records: {len(y):,}")
    print(f"Accuracy: {accuracy_score(y, pred):.4%}")
    print(f"Macro-F1: {f1_score(y, pred, labels=labels, average='macro', zero_division=0):.4f}")
    print("\nLowest 10 class F1 scores:")
    print(class_df.sort_values(["f1-score", "recall"]).head(10).to_string())
    print("\nTop 20 confusions (actual -> predicted):")
    print(conf.head(20).to_string(index=False) if not conf.empty else "None")
    print("\nSaved:")
    print(report_path)
    print(cm_path)
    print(conf_path)
    print("\nValidation-only analysis complete. No test data was read.")

if __name__ == "__main__":
    main()
