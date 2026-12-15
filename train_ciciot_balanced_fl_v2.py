from __future__ import annotations

import argparse
import gc
import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "independent_fl_v1" / "CICIoT2023"
MODEL_DIR = ROOT / "models" / "independent_fl_v1" / "CICIoT2023"
RESULT_DIR = ROOT / "results" / "independent_fl_v1" / "CICIoT2023"
CHUNK = 100_000
SEED = 42

# Deliberately moderate: class weights are capped to reduce overfitting on
# extremely rare classes that have only a few dozen training records.
CLASS_WEIGHT_MIN = 0.50
CLASS_WEIGHT_MAX = 3.00
FOCAL_GAMMA = 1.5


def setup(seed: int) -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.threading.set_intra_op_parallelism_threads(4)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    except RuntimeError:
        pass


def build_model(n_features: int, n_classes: int, learning_rate: float) -> tf.keras.Model:
    # Keep the same compact MLP family as v1 so the experiment mainly tests
    # the revised loss and balanced checkpoint selection.
    inputs = tf.keras.Input(shape=(n_features,), name="iot_features")
    x = tf.keras.layers.Dense(256, activation="relu")(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.20)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.15)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    outputs = tf.keras.layers.Dense(n_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="CICIoT_Balanced_Federated_MLP_v2")

    def sparse_focal_loss(y_true, y_pred):
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        indices = tf.stack([tf.range(tf.shape(y_true)[0]), y_true], axis=1)
        p_t = tf.gather_nd(y_pred, indices)
        return -tf.pow(1.0 - p_t, FOCAL_GAMMA) * tf.math.log(p_t)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=sparse_focal_loss,
    )
    return model


def fit_scaler(files: list[Path], features: list[str]) -> tuple[np.ndarray, np.ndarray]:
    count = 0
    mean = np.zeros(len(features), dtype=np.float64)
    m2 = np.zeros(len(features), dtype=np.float64)

    for file in files:
        for frame in pd.read_csv(file, usecols=features, chunksize=CHUNK, low_memory=False):
            values = (
                frame.apply(pd.to_numeric, errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .fillna(0)
                .to_numpy(dtype=np.float64)
            )
            n = len(values)
            if n == 0:
                continue
            batch_mean = values.mean(axis=0)
            batch_m2 = ((values - batch_mean) ** 2).sum(axis=0)
            if count == 0:
                mean, m2, count = batch_mean, batch_m2, n
            else:
                delta = batch_mean - mean
                total = count + n
                m2 += batch_m2 + delta * delta * count * n / total
                mean += delta * n / total
                count = total

    std = np.sqrt(m2 / max(count, 1))
    std[std < 1e-12] = 1.0
    return mean.astype("float32"), std.astype("float32")


def cache_client(
    csv_file: Path,
    cache_folder: Path,
    features: list[str],
    mean: np.ndarray,
    std: np.ndarray,
    n_classes: int,
) -> dict:
    cache_folder.mkdir(parents=True, exist_ok=True)
    rows = sum(
        len(frame)
        for frame in pd.read_csv(csv_file, usecols=["label_id"], chunksize=CHUNK)
    )
    x_map = np.memmap(
        cache_folder / "X.dat", mode="w+", dtype="float32", shape=(rows, len(features))
    )
    y_map = np.memmap(cache_folder / "y.dat", mode="w+", dtype="int32", shape=(rows,))
    pos = 0

    for frame in pd.read_csv(
        csv_file, usecols=features + ["label_id"], chunksize=CHUNK, low_memory=False
    ):
        x = (
            frame[features]
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0)
            .to_numpy(dtype="float32")
        )
        x = (x - mean) / std
        np.clip(x, -15, 15, out=x)
        y = frame["label_id"].to_numpy(dtype="int32")
        if np.any((y < 0) | (y >= n_classes)):
            raise ValueError(f"Invalid label_id found in {csv_file}")
        end = pos + len(y)
        x_map[pos:end] = x
        y_map[pos:end] = y
        pos = end

    if pos != rows:
        raise RuntimeError(f"Cached row count mismatch for {csv_file}: {pos} != {rows}")

    x_map.flush()
    y_map.flush()
    indices = [np.flatnonzero(np.asarray(y_map) == cls) for cls in range(n_classes)]
    counts = np.asarray([len(ix) for ix in indices], dtype=np.int64)

    # Keep square-root class-aware sampling, but use bounded class weights too.
    # This is intentionally less aggressive than full inverse-frequency weighting.
    probs = np.sqrt(counts.astype(np.float64))
    if probs.sum() == 0:
        raise ValueError(f"No labelled records found in {csv_file}")
    probs /= probs.sum()

    return {
        "X": x_map,
        "y": y_map,
        "indices": indices,
        "probs": probs,
        "rows": rows,
        "counts": counts,
    }


def make_class_weights(global_counts: np.ndarray) -> np.ndarray:
    positive = global_counts > 0
    if not np.any(positive):
        raise ValueError("No training labels found.")
    reference = np.median(global_counts[positive])
    weights = np.ones_like(global_counts, dtype=np.float32)
    weights[positive] = np.sqrt(reference / global_counts[positive].astype(np.float64))
    weights = np.clip(weights, CLASS_WEIGHT_MIN, CLASS_WEIGHT_MAX)
    weights[~positive] = 0.0
    # Normalize over present classes so the overall loss scale remains stable.
    weights[positive] /= weights[positive].mean()
    return weights.astype("float32")


def batch_generator(cache: dict, batch_size: int, seed: int):
    rng = np.random.default_rng(seed)
    n_classes = len(cache["indices"])
    while True:
        chosen = rng.choice(n_classes, size=batch_size, p=cache["probs"])
        ix = np.empty(batch_size, dtype=np.int64)
        for cls in np.unique(chosen):
            positions = np.flatnonzero(chosen == cls)
            available = cache["indices"][int(cls)]
            if len(available) == 0:
                # This client does not contain this class; redraw those slots
                # using the client's non-empty class distribution.
                replacement_classes = rng.choice(
                    n_classes, size=len(positions), p=cache["probs"]
                )
                for pos, replacement_class in zip(positions, replacement_classes):
                    pool = cache["indices"][int(replacement_class)]
                    ix[pos] = rng.choice(pool)
            else:
                ix[positions] = rng.choice(available, size=len(positions), replace=True)
        rng.shuffle(ix)
        xb = np.asarray(cache["X"][ix], dtype="float32")
        yb = np.asarray(cache["y"][ix], dtype="int32")
        yield xb, yb


def fedavg(weight_sets: list[list[np.ndarray]], sizes: list[int]) -> list[np.ndarray]:
    total = float(sum(sizes))
    averaged = []
    for layer_index in range(len(weight_sets[0])):
        acc = np.zeros_like(weight_sets[0][layer_index], dtype=np.float64)
        for weights, size in zip(weight_sets, sizes):
            acc += weights[layer_index].astype(np.float64) * (size / total)
        averaged.append(acc.astype(weight_sets[0][layer_index].dtype))
    return averaged


def evaluate(
    model: tf.keras.Model,
    csv_file: Path,
    features: list[str],
    mean: np.ndarray,
    std: np.ndarray,
    batch_size: int,
    n_classes: int,
) -> dict:
    y_parts, pred_parts = [], []
    total_loss, total = 0.0, 0

    for frame in pd.read_csv(
        csv_file,
        usecols=features + ["label_id"],
        chunksize=max(batch_size * 100, 10_000),
        low_memory=False,
    ):
        x = (
            frame[features]
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0)
            .to_numpy(dtype="float32")
        )
        x = (x - mean) / std
        np.clip(x, -15, 15, out=x)
        y = frame["label_id"].to_numpy(dtype="int32")
        probs = model.predict(x, batch_size=batch_size, verbose=0)
        pred = probs.argmax(axis=1)

        p_t = np.clip(probs[np.arange(len(y)), y], 1e-7, 1.0)
        focal_losses = -np.power(1.0 - p_t, FOCAL_GAMMA) * np.log(p_t)
        total_loss += float(focal_losses.sum())
        total += len(y)
        y_parts.append(y)
        pred_parts.append(pred.astype("int32"))

    y_all = np.concatenate(y_parts)
    pred_all = np.concatenate(pred_parts)
    cm = confusion_matrix(y_all, pred_all, labels=np.arange(n_classes))
    return {
        "loss": total_loss / max(total, 1),
        "accuracy": accuracy_score(y_all, pred_all),
        "macro_f1": f1_score(y_all, pred_all, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_all, pred_all, average="weighted", zero_division=0),
        "y": y_all,
        "pred": pred_all,
        "cm": cm,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CICIoT2023 three-client FedAvg with moderate class-balanced focal training."
    )
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--local-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    if args.rounds < 1 or args.local_steps < 1 or args.batch_size < 1:
        parser.error("--rounds, --local-steps and --batch-size must be positive.")

    setup(args.seed)
    metadata_path = DATA_DIR / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"{metadata_path} not found. Prepare CICIoT2023 independent-FL data first."
        )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    features = metadata["feature_columns"]
    classes = metadata["class_names"]
    n_classes = len(classes)
    client_files = [DATA_DIR / f"train_client_{i:02d}.csv" for i in range(1, 4)]
    validation_file = DATA_DIR / "validation.csv"
    test_file = DATA_DIR / "test.csv"
    for file in client_files + [validation_file, test_file]:
        if not file.exists():
            raise FileNotFoundError(file)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # Separate v2 outputs: v1 checkpoint, scaler, metrics and reports are untouched.
    model_path = MODEL_DIR / "ciciot_balanced_federated_mlp_v2.keras"
    scaler_path = DATA_DIR / "scaler_balanced_fl_v2.npz"
    history_path = RESULT_DIR / "balanced_fl_v2_round_history.csv"
    metrics_path = RESULT_DIR / "balanced_fl_v2_test_metrics.json"
    report_path = RESULT_DIR / "balanced_fl_v2_classification_report.csv"
    matrix_path = RESULT_DIR / "balanced_fl_v2_confusion_matrix.csv"
    config_path = RESULT_DIR / "balanced_fl_v2_experiment_config.json"

    mean, std = fit_scaler(client_files, features)
    np.savez(scaler_path, mean=mean, std=std, features=np.asarray(features, dtype=str))

    client_sizes: list[int] = []
    client_counts: list[np.ndarray] = []
    best_score = -1.0
    best_round = 0
    history: list[dict] = []

    with tempfile.TemporaryDirectory(prefix="ciciot_balanced_fl_v2_") as temp_dir:
        caches = []
        for client_id, csv_file in enumerate(client_files, start=1):
            print(f"Preparing client {client_id}/3 cache...", flush=True)
            cache = cache_client(
                csv_file, Path(temp_dir) / f"client_{client_id}",
                features, mean, std, n_classes
            )
            caches.append(cache)
            client_sizes.append(cache["rows"])
            client_counts.append(cache["counts"])
            print(
                f"  rows={cache['rows']:,}; present_classes="
                f"{int(np.count_nonzero(cache['counts']))}/{n_classes}",
                flush=True,
            )

        global_counts = np.sum(np.stack(client_counts), axis=0)
        class_weights = make_class_weights(global_counts)
        class_weight_table = [
            {
                "class_id": int(i),
                "class_name": classes[i],
                "training_records": int(global_counts[i]),
                "loss_weight": float(class_weights[i]),
            }
            for i in range(n_classes)
        ]
        print("\nModerate class weights (capped):", flush=True)
        print(
            "  min={:.3f}; max={:.3f}; focal_gamma={:.1f}".format(
                float(class_weights[global_counts > 0].min()),
                float(class_weights[global_counts > 0].max()),
                FOCAL_GAMMA,
            ),
            flush=True,
        )

        global_model = build_model(len(features), n_classes, args.learning_rate)

        for round_number in range(1, args.rounds + 1):
            print(f"\nFederated round {round_number}/{args.rounds}", flush=True)
            local_weight_sets = []

            for client_id, cache in enumerate(caches, start=1):
                local_model = build_model(len(features), n_classes, args.learning_rate)
                local_model.set_weights(global_model.get_weights())
                generator = batch_generator(
                    cache, args.batch_size, args.seed + round_number * 100 + client_id
                )
                running_loss = 0.0

                for _ in range(args.local_steps):
                    xb, yb = next(generator)
                    sample_weights = class_weights[yb]
                    result = local_model.train_on_batch(
                        xb, yb, sample_weight=sample_weights, return_dict=True
                    )
                    running_loss += float(result["loss"])

                local_weight_sets.append(local_model.get_weights())
                print(
                    f"  Client {client_id}: weighted_focal_loss="
                    f"{running_loss / args.local_steps:.5f}; updates={args.local_steps}",
                    flush=True,
                )
                del local_model, generator
                gc.collect()

            global_model.set_weights(fedavg(local_weight_sets, client_sizes))
            validation = evaluate(
                global_model, validation_file, features, mean, std,
                args.batch_size, n_classes
            )

            # Balanced selection criterion: equal importance to overall accuracy
            # and macro-F1. Validation only; test set is not used for selection.
            balanced_score = 0.5 * validation["accuracy"] + 0.5 * validation["macro_f1"]
            row = {
                "round": round_number,
                "validation_loss": validation["loss"],
                "validation_accuracy": validation["accuracy"],
                "validation_macro_f1": validation["macro_f1"],
                "validation_weighted_f1": validation["weighted_f1"],
                "validation_balanced_score": balanced_score,
            }
            history.append(row)
            pd.DataFrame(history).to_csv(history_path, index=False)

            print(
                "  Validation: loss={:.5f}; accuracy={:.3%}; macro_F1={:.5f}; "
                "balanced_score={:.5f}".format(
                    validation["loss"], validation["accuracy"],
                    validation["macro_f1"], balanced_score
                ),
                flush=True,
            )

            if balanced_score > best_score:
                best_score = balanced_score
                best_round = round_number
                global_model.save(model_path)
                print("  Saved best balanced-validation checkpoint.", flush=True)

        # Explicitly release memory maps before TemporaryDirectory cleanup on Windows.
        for cache in caches:
            cache["X"].flush()
            cache["y"].flush()
            del cache["X"]
            del cache["y"]
        del caches
        gc.collect()

    config = {
        "dataset": "CICIoT2023",
        "experiment": "balanced_fl_v2",
        "model": "Compact tabular MLP with sparse focal loss",
        "federated_method": "sample-count-weighted FedAvg, three independent clients",
        "sampling": "per-client square-root class-frequency sampling with replacement",
        "loss": "sparse focal loss, gamma=1.5, capped inverse-square-root class sample weights",
        "class_weight_min": CLASS_WEIGHT_MIN,
        "class_weight_max": CLASS_WEIGHT_MAX,
        "checkpoint_selection": "0.5 * validation_accuracy + 0.5 * validation_macro_f1",
        "rounds": args.rounds,
        "local_steps_per_client_per_round": args.local_steps,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "feature_count": len(features),
        "class_count": n_classes,
        "scaler_fit": "training clients only",
        "test_used_for_selection": False,
        "global_training_class_counts": {
            classes[i]: int(global_counts[i]) for i in range(n_classes)
        },
        "class_loss_weights": class_weight_table,
    }
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    best_model = tf.keras.models.load_model(model_path, compile=False)
    test = evaluate(
        best_model, test_file, features, mean, std, args.batch_size, n_classes
    )
    metrics = {
        key: value for key, value in test.items() if key not in ("y", "pred", "cm")
    }
    metrics.update({
        "dataset": "CICIoT2023",
        "experiment": "balanced_fl_v2",
        "model": "Compact tabular MLP with sparse focal loss",
        "federated_method": "sample-count-weighted FedAvg, three clients",
        "best_round": best_round,
        "validation_balanced_score_at_best_round": best_score,
        "rounds": args.rounds,
        "local_steps_per_client_per_round": args.local_steps,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "test_records": int(len(test["y"])),
        "number_of_classes": n_classes,
        "scaler_fit": "training clients only",
        "test_used_for_selection": False,
    })
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    report = pd.DataFrame(
        classification_report(
            test["y"], test["pred"], labels=np.arange(n_classes),
            target_names=classes, output_dict=True, zero_division=0
        )
    ).T
    report.index.name = "class"
    report.to_csv(report_path, index=True)

    matrix = pd.DataFrame(test["cm"], index=classes, columns=classes)
    matrix.index.name = "actual_class"
    matrix.to_csv(matrix_path, index=True)

    print("\nFINAL UNTOUCHED TEST RESULTS (BALANCED FL V2)")
    print(json.dumps(metrics, indent=2))
    print("\nSaved files:")
    print("Model:", model_path)
    print("Scaler:", scaler_path)
    print("Metrics:", metrics_path)
    print("Class report:", report_path)
    print("Confusion matrix:", matrix_path)
    print("Round history:", history_path)
    print("Experiment config:", config_path)

    tf.keras.backend.clear_session()
    gc.collect()


if __name__ == "__main__":
    main()
