#!/usr/bin/env python
"""
CICIoT2023 V4: controlled class-aware federated MLP (FedAvg).

This is a new experiment. It does not overwrite V1/V2/V3 outputs.
Validation is used for checkpoint selection; the test set is evaluated once
after training. No test data is used for fitting, sampling, or model selection.

Run from the project root:
python -u train_ciciot_class_aware_fl_v4.py --rounds 10 --local-steps 300 --batch-size 256 --learning-rate 0.0003
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score
)
from sklearn.preprocessing import StandardScaler


SEED = 42
np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/independent_fl_v1/CICIoT2023")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--local-steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--learning-rate", type=float, default=0.0003)
    p.add_argument("--natural-mix", type=float, default=0.70,
                   help="Share of natural-frequency sampling; remainder uses sqrt-frequency sampling.")
    p.add_argument("--max-train-rows-per-client", type=int, default=0,
                   help="Optional cap for debugging only; 0 uses all client rows.")
    p.add_argument("--weight-cap", type=float, default=3.0,
                   help="Maximum class loss weight. Keep modest to reduce overfitting.")
    p.add_argument("--output-dir", default="results/independent_fl_v1/CICIoT2023")
    p.add_argument("--model-dir", default="models/independent_fl_v1/CICIoT2023")
    return p.parse_args()


def load_metadata(data_dir):
    path = data_dir / "metadata.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def detect_label_column(df, metadata):
    candidates = [
        metadata.get("label_column"),
        metadata.get("target_column"),
        "label", "Label", "class", "Class", "target", "Target"
    ]
    for c in candidates:
        if c and c in df.columns:
            return c
    raise ValueError(
        "Could not identify label column. Set metadata['label_column'] "
        "or rename the target column to 'label'."
    )


def metadata_features(metadata, columns, label_col):
    for key in ("feature_columns", "selected_features", "features"):
        value = metadata.get(key)
        if isinstance(value, list) and value:
            cols = [c for c in value if c in columns and c != label_col]
            if cols:
                return cols
    excluded = {label_col, "label", "Label", "class", "Class", "target", "Target"}
    return [c for c in columns if c not in excluded]


def clean_features(df, feature_cols):
    x = df[feature_cols].copy()
    for c in feature_cols:
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x = x.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return x.to_numpy(dtype=np.float32, copy=True)


def build_model(input_dim, num_classes):
    inputs = tf.keras.Input(shape=(input_dim,), name="network_features")
    x = tf.keras.layers.Dense(256, activation="relu")(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.20)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.10)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs)


def get_weights(model):
    return [w.copy() for w in model.get_weights()]


def fedavg(client_weights, client_sizes):
    total = float(sum(client_sizes))
    result = []
    for layer_i in range(len(client_weights[0])):
        layer = np.zeros_like(client_weights[0][layer_i], dtype=np.float64)
        for weights, n in zip(client_weights, client_sizes):
            layer += weights[layer_i].astype(np.float64) * (n / total)
        result.append(layer.astype(client_weights[0][layer_i].dtype))
    return result


def make_sampling_distribution(y, n_classes, natural_mix):
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    if np.any(counts == 0):
        missing = np.where(counts == 0)[0].tolist()
        raise ValueError(f"Client is missing class IDs {missing}; inspect client partitioning.")
    natural = counts / counts.sum()
    sqrt_dist = np.sqrt(counts)
    sqrt_dist /= sqrt_dist.sum()
    probs = natural_mix * natural + (1.0 - natural_mix) * sqrt_dist
    probs /= probs.sum()
    return probs, counts


def build_class_indices(y, n_classes):
    return [np.flatnonzero(y == cls) for cls in range(n_classes)]


def sample_indices(class_indices, probs, batch_size, rng):
    chosen_classes = rng.choice(len(probs), size=batch_size, p=probs)
    indices = np.empty(batch_size, dtype=np.int64)
    for cls in np.unique(chosen_classes):
        positions = np.flatnonzero(chosen_classes == cls)
        candidates = class_indices[int(cls)]
        indices[positions] = rng.choice(candidates, size=len(positions), replace=True)
    return indices


def evaluate(model, x, y, class_names, batch_size):
    probs = model.predict(x, batch_size=batch_size, verbose=0)
    pred = np.argmax(probs, axis=1)
    metrics = {
        "loss": float(tf.keras.losses.sparse_categorical_crossentropy(y, probs).numpy().mean()),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_precision": float(precision_score(y, pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y, pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "weighted_precision": float(precision_score(y, pred, average="weighted", zero_division=0)),
        "weighted_recall": float(recall_score(y, pred, average="weighted", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
    }
    report = classification_report(
        y, pred, labels=np.arange(len(class_names)), target_names=class_names,
        output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y, pred, labels=np.arange(len(class_names)))
    return metrics, pd.DataFrame(report).T, pd.DataFrame(cm, index=class_names, columns=class_names)


def main():
    args = parse_args()
    if not 0.0 <= args.natural_mix <= 1.0:
        raise ValueError("--natural-mix must be between 0 and 1.")
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    model_dir = Path(args.model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    print("TensorFlow:", tf.__version__)
    print("Physical GPUs:", tf.config.list_physical_devices("GPU"))
    print("Loading metadata and CSV files...")
    metadata = load_metadata(data_dir)

    client_frames = [
        pd.read_csv(data_dir / f"train_client_{i:02d}.csv")
        for i in range(1, 4)
    ]
    val_df = pd.read_csv(data_dir / "validation.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

    label_col = detect_label_column(client_frames[0], metadata)
    feature_cols = metadata_features(metadata, client_frames[0].columns, label_col)

    # Consistent class mapping across all clients, validation and test.
    raw_labels = pd.concat(
        [df[label_col].astype(str) for df in client_frames] +
        [val_df[label_col].astype(str), test_df[label_col].astype(str)],
        ignore_index=True
    )
    declared = metadata.get("class_names")
    class_names = list(map(str, declared)) if isinstance(declared, list) and declared else sorted(raw_labels.unique())
    if set(raw_labels.unique()) - set(class_names):
        class_names = sorted(raw_labels.unique())
    label_to_id = {name: i for i, name in enumerate(class_names)}
    n_classes = len(class_names)

    # Fit scaler on training clients only; validation and test never influence it.
    scaler = StandardScaler()
    client_x_raw, client_y = [], []
    for df in client_frames:
        if args.max_train_rows_per_client and len(df) > args.max_train_rows_per_client:
            df = df.sample(args.max_train_rows_per_client, random_state=SEED)
        x = clean_features(df, feature_cols)
        y = df[label_col].astype(str).map(label_to_id).to_numpy(dtype=np.int32)
        client_x_raw.append(x)
        client_y.append(y)
        scaler.partial_fit(x)

    client_x = [scaler.transform(x).astype(np.float32) for x in client_x_raw]
    del client_x_raw

    x_val = scaler.transform(clean_features(val_df, feature_cols)).astype(np.float32)
    y_val = val_df[label_col].astype(str).map(label_to_id).to_numpy(dtype=np.int32)
    x_test = scaler.transform(clean_features(test_df, feature_cols)).astype(np.float32)
    y_test = test_df[label_col].astype(str).map(label_to_id).to_numpy(dtype=np.int32)

    # Mild capped inverse-square-root weights. The sampling distribution already
    # increases minority exposure, so weights are deliberately conservative.
    global_counts = np.zeros(n_classes, dtype=np.float64)
    for y in client_y:
        global_counts += np.bincount(y, minlength=n_classes)
    raw_weights = np.sqrt(global_counts.sum() / (n_classes * np.maximum(global_counts, 1)))
    class_weights = np.minimum(raw_weights, args.weight_cap)
    class_weights /= np.mean(class_weights)

    print(f"Features: {len(feature_cols)} | Classes: {n_classes}")
    print("Client rows:", [len(y) for y in client_y])
    print("Class weight range:", float(class_weights.min()), "to", float(class_weights.max()))

    global_model = build_model(len(feature_cols), n_classes)
    global_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss="sparse_categorical_crossentropy"
    )

    best_score = -np.inf
    best_round = 0
    history = []
    best_path = model_dir / "ciciot_class_aware_federated_mlp_v4.keras"
    scaler_path = model_dir / "scaler_class_aware_fl_v4.npz"

    for rnd in range(1, args.rounds + 1):
        print(f"\n========== FEDERATED ROUND {rnd}/{args.rounds} ==========")
        client_weights, client_sizes = [], []
        for client_i, (cx, cy) in enumerate(zip(client_x, client_y), start=1):
            local_model = build_model(len(feature_cols), n_classes)
            local_model.set_weights(global_model.get_weights())
            local_model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
                loss="sparse_categorical_crossentropy"
            )
            probs, counts = make_sampling_distribution(cy, n_classes, args.natural_mix)
            class_indices = build_class_indices(cy, n_classes)
            rng = np.random.default_rng(SEED + rnd * 100 + client_i)
            steps = args.local_steps
            for step in range(steps):
                idx = sample_indices(class_indices, probs, args.batch_size, rng)
                xb, yb = cx[idx], cy[idx]
                sw = class_weights[yb].astype(np.float32)
                local_model.train_on_batch(xb, yb, sample_weight=sw)
                if (step + 1) % 100 == 0 or step + 1 == steps:
                    print(f"Client {client_i}: {step + 1}/{steps} steps", flush=True)
            client_weights.append(get_weights(local_model))
            client_sizes.append(len(cy))
            del local_model
        global_model.set_weights(fedavg(client_weights, client_sizes))

        val_metrics, _, _ = evaluate(global_model, x_val, y_val, class_names, args.batch_size)
        score = 0.5 * val_metrics["accuracy"] + 0.5 * val_metrics["macro_f1"]
        row = {"round": rnd, **{f"val_{k}": v for k, v in val_metrics.items()}, "selection_score": score}
        history.append(row)
        print(
            f"Round {rnd}: val_acc={val_metrics['accuracy']:.4f}, "
            f"val_macro_f1={val_metrics['macro_f1']:.4f}, score={score:.4f}",
            flush=True
        )
        if score > best_score:
            best_score, best_round = score, rnd
            global_model.save(best_path)

    # Evaluate only the selected validation checkpoint on the untouched test set.
    best_model = tf.keras.models.load_model(best_path)
    test_metrics, report, cm = evaluate(best_model, x_test, y_test, class_names, args.batch_size)
    test_metrics.update({
        "best_round": best_round,
        "test_records": int(len(y_test)),
        "num_classes": int(n_classes),
        "num_features": int(len(feature_cols)),
        "selection_score": float(best_score),
        "experiment": "CICIoT2023 class-aware federated MLP V4"
    })

    prefix = "class_aware_v4"
    with open(output_dir / f"{prefix}_test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)
    report.index.name = "class"
    report.to_csv(output_dir / f"{prefix}_classification_report.csv")
    cm.to_csv(output_dir / f"{prefix}_confusion_matrix.csv")
    pd.DataFrame(history).to_csv(output_dir / f"{prefix}_round_history.csv", index=False)
    np.savez(
        scaler_path, mean=scaler.mean_, scale=scaler.scale_,
        feature_columns=np.array(feature_cols), class_names=np.array(class_names)
    )

    print("\n========== V4 FINAL TEST RESULTS ==========")
    for k, v in test_metrics.items():
        if isinstance(v, float):
            print(f"{k}: {v:.6f} ({v * 100:.2f}%)" if "accuracy" in k or "f1" in k or "precision" in k or "recall" in k else f"{k}: {v:.6f}")
        else:
            print(f"{k}: {v}")
    print("\nSaved model:", best_path)
    print("Saved metrics:", output_dir / f"{prefix}_test_metrics.json")
    print("Saved class report:", output_dir / f"{prefix}_classification_report.csv")
    print("Saved confusion matrix:", output_dir / f"{prefix}_confusion_matrix.csv")
    print("Saved round history:", output_dir / f"{prefix}_round_history.csv")


if __name__ == "__main__":
    main()
