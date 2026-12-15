#!/usr/bin/env python
"""
CICIoT2023 V5 - robust three-client federated MLP (FedAvg).

Uses the already-prepared CICIoT2023 10% dataset:
  data/independent_fl_v1/CICIoT2023/
    train_client_01.csv, train_client_02.csv, train_client_03.csv
    validation.csv, test.csv, metadata.json

Important:
- Does NOT take another 10% sample.
- Uses every row in the prepared client training CSVs.
- Fits preprocessing on training data only.
- Validation selects the checkpoint; test is evaluated only at the end.
- Does not promise a target accuracy. Rare classes with very few examples
  cannot be made reliably learnable just by changing the loss function.
- Writes V5 outputs to separate filenames; V1-V4 remain unchanged.
"""

import argparse
import json
import random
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


def args_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/independent_fl_v1/CICIoT2023")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--local-steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--learning-rate", type=float, default=0.0003)
    p.add_argument("--natural-mix", type=float, default=0.85,
                   help="Natural-frequency share; remaining share is sqrt-frequency.")
    p.add_argument("--output-dir", default="results/independent_fl_v1/CICIoT2023")
    p.add_argument("--model-dir", default="models/independent_fl_v1/CICIoT2023")
    return p.parse_args()


def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Required dataset file not found: {path}")
    return pd.read_csv(path, low_memory=False)


def find_label_column(frame, metadata):
    for key in ("label_column", "target_column"):
        name = metadata.get(key)
        if name in frame.columns:
            return name
    for name in ("label", "Label", "class", "Class", "target", "Target"):
        if name in frame.columns:
            return name
    raise ValueError(
        "Cannot identify the target column. Add label_column to metadata.json "
        "or rename the target column to 'label'."
    )


def find_features(metadata, columns, label_col):
    for key in ("feature_columns", "selected_features", "features"):
        values = metadata.get(key)
        if isinstance(values, list) and values:
            result = [c for c in values if c in columns and c != label_col]
            if result:
                return result
    excluded = {label_col, "label", "Label", "class", "Class", "target", "Target"}
    return [c for c in columns if c not in excluded]


def to_features(frame, feature_cols):
    x = frame.loc[:, feature_cols].copy()
    for col in feature_cols:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    return x.replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(np.float32)


def build_model(n_features, n_classes):
    # LayerNormalization avoids aggregating client-specific BatchNorm moving
    # statistics during FedAvg.
    inp = tf.keras.Input(shape=(n_features,), name="features")
    x = tf.keras.layers.Dense(256, activation="relu")(inp)
    x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.Dropout(0.20)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.Dropout(0.15)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.10)(x)
    out = tf.keras.layers.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(inp, out)


def fedavg(weights_by_client, sizes):
    total = float(sum(sizes))
    averaged = []
    for layer_idx in range(len(weights_by_client[0])):
        accum = np.zeros_like(weights_by_client[0][layer_idx], dtype=np.float64)
        for client_weights, n in zip(weights_by_client, sizes):
            accum += client_weights[layer_idx].astype(np.float64) * (n / total)
        averaged.append(accum.astype(weights_by_client[0][layer_idx].dtype))
    return averaged


def class_sampler_setup(y, n_classes, natural_mix):
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    if np.any(counts == 0):
        absent = np.flatnonzero(counts == 0).tolist()
        raise ValueError(
            f"At least one class is absent from a client: IDs {absent}. "
            "Use a partition in which each client has the required classes."
        )
    natural = counts / counts.sum()
    sqrt_freq = np.sqrt(counts)
    sqrt_freq /= sqrt_freq.sum()
    probabilities = natural_mix * natural + (1.0 - natural_mix) * sqrt_freq
    probabilities /= probabilities.sum()
    indices_by_class = [np.flatnonzero(y == c) for c in range(n_classes)]
    return probabilities, indices_by_class, counts


def draw_batch(indices_by_class, probabilities, batch_size, rng):
    selected_classes = rng.choice(len(probabilities), size=batch_size, p=probabilities)
    result = np.empty(batch_size, dtype=np.int64)
    for cls in np.unique(selected_classes):
        positions = np.flatnonzero(selected_classes == cls)
        pool = indices_by_class[int(cls)]
        result[positions] = rng.choice(pool, size=len(positions), replace=True)
    return result


def evaluate(model, x, y, class_names, batch_size):
    probabilities = model.predict(x, batch_size=batch_size, verbose=0)
    predictions = probabilities.argmax(axis=1)
    metrics = {
        "loss": float(np.mean(
            tf.keras.losses.sparse_categorical_crossentropy(y, probabilities).numpy()
        )),
        "accuracy": float(accuracy_score(y, predictions)),
        "macro_precision": float(precision_score(y, predictions, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y, predictions, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y, predictions, average="macro", zero_division=0)),
        "weighted_precision": float(precision_score(y, predictions, average="weighted", zero_division=0)),
        "weighted_recall": float(recall_score(y, predictions, average="weighted", zero_division=0)),
        "weighted_f1": float(f1_score(y, predictions, average="weighted", zero_division=0)),
    }
    report = classification_report(
        y, predictions, labels=np.arange(len(class_names)),
        target_names=class_names, output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(y, predictions, labels=np.arange(len(class_names)))
    return metrics, pd.DataFrame(report).T, pd.DataFrame(
        matrix, index=class_names, columns=class_names
    )


def main():
    args = args_parser()
    if not 0 <= args.natural_mix <= 1:
        raise ValueError("--natural-mix must be between 0 and 1.")
    if args.rounds < 1 or args.local_steps < 1 or args.batch_size < 2:
        raise ValueError("Rounds/local-steps must be positive and batch-size >= 2.")

    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    model_dir = Path(args.model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    with open(data_dir / "metadata.json", encoding="utf-8") as f:
        metadata = json.load(f)

    client_frames = [
        read_csv(data_dir / f"train_client_{i:02d}.csv") for i in range(1, 4)
    ]
    val_frame = read_csv(data_dir / "validation.csv")
    test_frame = read_csv(data_dir / "test.csv")

    label_col = find_label_column(client_frames[0], metadata)
    feature_cols = find_features(metadata, client_frames[0].columns, label_col)
    if not feature_cols:
        raise ValueError("No feature columns were found.")

    # Prefer metadata's declared class order, but verify that it covers all labels.
    all_labels = set()
    for frame in client_frames + [val_frame, test_frame]:
        if label_col not in frame.columns:
            raise ValueError(f"Target column '{label_col}' missing from a CSV.")
        all_labels.update(frame[label_col].astype(str).unique())

    declared_classes = metadata.get("class_names")
    class_names = list(map(str, declared_classes)) if isinstance(declared_classes, list) else []
    if not class_names or not all_labels.issubset(set(class_names)):
        class_names = sorted(all_labels)
    label_to_id = {name: i for i, name in enumerate(class_names)}
    n_classes = len(class_names)

    client_y, client_x_raw = [], []
    scaler = StandardScaler()
    for i, frame in enumerate(client_frames, start=1):
        y = frame[label_col].astype(str).map(label_to_id)
        if y.isna().any():
            raise ValueError(f"Unknown label found in client {i}.")
        y = y.to_numpy(np.int32)
        x = to_features(frame, feature_cols)
        if len(x) != len(y):
            raise ValueError(f"Feature/label row mismatch in client {i}.")
        scaler.partial_fit(x)
        client_x_raw.append(x)
        client_y.append(y)
        print(f"Client {i}: {len(y):,} rows")

    client_x = [scaler.transform(x).astype(np.float32) for x in client_x_raw]
    del client_x_raw

    x_val = scaler.transform(to_features(val_frame, feature_cols)).astype(np.float32)
    y_val = val_frame[label_col].astype(str).map(label_to_id).to_numpy(np.int32)
    x_test = scaler.transform(to_features(test_frame, feature_cols)).astype(np.float32)
    y_test = test_frame[label_col].astype(str).map(label_to_id).to_numpy(np.int32)

    # Save the training distribution so the class probabilities are explicit
    # and auditable. The 85:15 mix changes sampling, not the original dataset.
    global_counts = np.zeros(n_classes, dtype=np.int64)
    client_sampler_info = []
    for i, y in enumerate(client_y, start=1):
        probs, pools, counts = class_sampler_setup(y, n_classes, args.natural_mix)
        global_counts += counts.astype(np.int64)
        client_sampler_info.append((probs, pools))
    class_distribution = pd.DataFrame({
        "class": class_names,
        "train_count": global_counts,
        "natural_probability": global_counts / global_counts.sum(),
    })
    sqrt_counts = np.sqrt(global_counts.astype(np.float64))
    sqrt_probs = sqrt_counts / sqrt_counts.sum()
    class_distribution["sqrt_probability"] = sqrt_probs
    class_distribution["v5_sampling_probability"] = (
        args.natural_mix * class_distribution["natural_probability"]
        + (1.0 - args.natural_mix) * class_distribution["sqrt_probability"]
    )
    class_distribution.to_csv(output_dir / "class_aware_v5_class_distribution.csv", index=False)

    print(f"\nFeatures: {len(feature_cols)} | Classes: {n_classes}")
    print(f"Train rows: {int(global_counts.sum()):,}")
    print(f"Validation rows: {len(y_val):,} | Test rows: {len(y_test):,}")
    print("Sampling mixture: "
          f"{args.natural_mix:.0%} natural + {1-args.natural_mix:.0%} sqrt-frequency")
    print("Class distribution saved to class_aware_v5_class_distribution.csv")

    global_model = build_model(len(feature_cols), n_classes)
    global_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss="sparse_categorical_crossentropy"
    )

    best_score = -np.inf
    best_round = 0
    history = []
    model_path = model_dir / "ciciot_federated_mlp_v5.keras"

    for rnd in range(1, args.rounds + 1):
        print(f"\n========== V5 ROUND {rnd}/{args.rounds} ==========")
        local_weights, client_sizes = [], []

        for client_i, (cx, cy, sampler) in enumerate(
            zip(client_x, client_y, client_sampler_info), start=1
        ):
            probs, class_pools = sampler
            local_model = build_model(len(feature_cols), n_classes)
            local_model.set_weights(global_model.get_weights())
            local_model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
                loss="sparse_categorical_crossentropy"
            )
            rng = np.random.default_rng(SEED + rnd * 1000 + client_i)
            for step in range(1, args.local_steps + 1):
                idx = draw_batch(class_pools, probs, args.batch_size, rng)
                local_model.train_on_batch(cx[idx], cy[idx])
                if step % 100 == 0 or step == args.local_steps:
                    print(f"Client {client_i}: {step}/{args.local_steps}", flush=True)
            local_weights.append([w.copy() for w in local_model.get_weights()])
            client_sizes.append(len(cy))
            del local_model

        global_model.set_weights(fedavg(local_weights, client_sizes))
        val_metrics, _, _ = evaluate(global_model, x_val, y_val, class_names, args.batch_size)

        # Equal emphasis on overall accuracy and class-balanced macro-F1.
        score = 0.5 * val_metrics["accuracy"] + 0.5 * val_metrics["macro_f1"]
        history.append({
            "round": rnd, **{f"val_{k}": v for k, v in val_metrics.items()},
            "selection_score": score
        })
        print(
            f"Round {rnd}: val_accuracy={val_metrics['accuracy']:.5f}, "
            f"val_macro_f1={val_metrics['macro_f1']:.5f}, score={score:.5f}",
            flush=True
        )
        if score > best_score:
            best_score, best_round = score, rnd
            global_model.save(model_path)

    # Test data is accessed only after validation checkpoint selection.
    best_model = tf.keras.models.load_model(model_path, compile=False)
    test_metrics, report, cm = evaluate(
        best_model, x_test, y_test, class_names, args.batch_size
    )
    test_metrics.update({
        "experiment": "CICIoT2023 V5 conservative class-aware FedAvg MLP",
        "best_round": int(best_round),
        "selection_score": float(best_score),
        "test_records": int(len(y_test)),
        "num_classes": int(n_classes),
        "num_features": int(len(feature_cols)),
        "sampling_natural_mix": float(args.natural_mix),
        "sampling_sqrt_mix": float(1.0 - args.natural_mix),
        "clients": 3,
        "rounds": int(args.rounds),
        "local_steps": int(args.local_steps),
        "batch_size": int(args.batch_size),
        "learning_rate": float(args.learning_rate),
    })

    prefix = "class_aware_v5"
    with open(output_dir / f"{prefix}_test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)
    report.index.name = "class"
    report.to_csv(output_dir / f"{prefix}_classification_report.csv")
    cm.to_csv(output_dir / f"{prefix}_confusion_matrix.csv")
    pd.DataFrame(history).to_csv(output_dir / f"{prefix}_round_history.csv", index=False)

    np.savez(
        model_dir / "scaler_class_aware_v5.npz",
        mean=scaler.mean_, scale=scaler.scale_,
        feature_columns=np.array(feature_cols), class_names=np.array(class_names)
    )

    print("\n========== V5 FINAL TEST RESULTS ==========")
    for key, value in test_metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")
    print("\nSaved model:", model_path)
    print("Saved metrics:", output_dir / f"{prefix}_test_metrics.json")
    print("Saved class report:", output_dir / f"{prefix}_classification_report.csv")
    print("Saved confusion matrix:", output_dir / f"{prefix}_confusion_matrix.csv")
    print("Saved round history:", output_dir / f"{prefix}_round_history.csv")


if __name__ == "__main__":
    main()
