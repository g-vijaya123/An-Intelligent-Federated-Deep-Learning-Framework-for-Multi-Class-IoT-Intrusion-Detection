#!/usr/bin/env python
"""
Prepare a group-aware CICIoT2023 dataset for independent federated learning.

Input:
  data/independent_fl_v1/CICIoT2023/
    train_client_01.csv
    train_client_02.csv
    train_client_03.csv
    validation.csv
    test.csv
    metadata.json

Output:
  data/independent_fl_v6/CICIoT2023/

This script reuses the existing selected records. It does NOT read the
45-million-row original dataset and does NOT modify V1-V5.

Grouping uses the exact 39-feature float32 row bytes as a SQLite BLOB key.
Therefore, equal feature rows are grouped by exact byte equality after the
same float32 conversion used by the original preparation pipeline. The
split is selected deterministically from a row hash, but the hash is NOT
used as the group identity. Conflicting labels are preserved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


FEATURES = [
    "Header_Length", "Protocol Type", "Time_To_Live", "Rate",
    "fin_flag_number", "syn_flag_number", "rst_flag_number",
    "psh_flag_number", "ack_flag_number", "ece_flag_number",
    "cwr_flag_number", "ack_count", "syn_count", "fin_count",
    "rst_count", "HTTP", "HTTPS", "DNS", "Telnet", "SMTP",
    "SSH", "IRC", "TCP", "UDP", "DHCP", "ARP", "ICMP",
    "IGMP", "IPv", "LLC", "Tot sum", "Min", "Max", "AVG",
    "Std", "Tot size", "IAT", "Number", "Variance",
]

INPUT_FILES = [
    ("train_client_01.csv", 1),
    ("train_client_02.csv", 2),
    ("train_client_03.csv", 3),
    ("validation.csv", None),
    ("test.csv", None),
]

HASH_KEY_1 = "0123456789abcdef"
HASH_KEY_2 = "fedcba9876543210"
CHUNK_SIZE = 50_000
SPLIT_NAMES = ("train", "validation", "test")


def row_hashes(frame: pd.DataFrame) -> np.ndarray:
    """Return a deterministic uint64 hash used only to choose a split."""
    return pd.util.hash_pandas_object(
        frame[FEATURES], index=False, hash_key=HASH_KEY_1
    ).to_numpy(dtype=np.uint64, copy=False)


def exact_feature_keys(frame: pd.DataFrame) -> list[bytes]:
    """Return exact float32 feature-row bytes; labels are deliberately excluded."""
    values = np.ascontiguousarray(
        frame[FEATURES].to_numpy(dtype=np.float32, copy=False)
    )
    # Canonicalize signed zero so -0.0 and +0.0 are treated as the same
    # numeric feature value. Non-finite values were already replaced by zero.
    values[values == 0.0] = 0.0
    row_dtype = np.dtype((np.void, values.dtype.itemsize * values.shape[1]))
    packed = values.view(row_dtype).reshape(-1)
    return [item.tobytes() for item in packed]


def split_from_hash(h1: np.ndarray) -> np.ndarray:
    """Assign each feature group to 70/15/15 using a stable 64-bit threshold."""
    # Use the upper 53 bits so conversion to float64 is deterministic
    # without first rounding the full uint64 value.
    u = (h1 >> np.uint64(11)).astype(np.float64) / 9007199254740992.0
    result = np.empty(len(u), dtype=np.uint8)
    result[u < 0.70] = 0
    result[(u >= 0.70) & (u < 0.85)] = 1
    result[u >= 0.85] = 2
    return result


def ensure_inputs(input_dir: Path) -> tuple[list[Path], dict]:
    paths = [input_dir / name for name, _ in INPUT_FILES]
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required input files:\n" +
            "\n".join(str(p) for p in missing)
        )

    metadata_path = input_dir / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing metadata file: {metadata_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata_features = metadata.get("feature_columns")
    if metadata_features != FEATURES:
        raise ValueError(
            "The feature list in metadata.json does not exactly match "
            "the 39 features expected by this script. Stop and inspect "
            "the metadata before proceeding."
        )
    if metadata.get("number_of_features") != len(FEATURES):
        raise ValueError("metadata.json number_of_features is not 39.")

    return paths, metadata


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create a separate group-aware CICIoT2023 V6 dataset."
    )
    parser.add_argument(
        "--project-root", type=Path, default=Path.cwd(),
        help="Project root (default: current directory)."
    )
    parser.add_argument(
        "--chunk-size", type=int, default=CHUNK_SIZE,
        help=f"CSV chunk size (default: {CHUNK_SIZE})."
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Allow replacing the V6 output directory. Use only deliberately."
    )
    args = parser.parse_args()

    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive.")

    project_root = args.project_root.resolve()
    input_dir = project_root / "data" / "independent_fl_v1" / "CICIoT2023"
    output_dir = project_root / "data" / "independent_fl_v6" / "CICIoT2023"

    input_paths, source_metadata = ensure_inputs(input_dir)

    if output_dir.exists():
        existing = list(output_dir.iterdir())
        if existing and not args.overwrite:
            raise FileExistsError(
                f"Output directory already exists and is not empty:\n"
                f"{output_dir}\n"
                "Nothing was changed. Move/rename it or rerun with "
                "--overwrite only if you intentionally want to replace it."
            )
        if args.overwrite:
            # Only remove the dedicated V6 dataset folder, never V1.
            import shutil
            shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    label_to_id = source_metadata.get("label_to_id")
    if not isinstance(label_to_id, dict) or not label_to_id:
        raise ValueError("metadata.json does not contain a valid label_to_id mapping.")

    output_files = {
        "train": [
            output_dir / "train_client_01.csv",
            output_dir / "train_client_02.csv",
            output_dir / "train_client_03.csv",
        ],
        "validation": [output_dir / "validation.csv"],
        "test": [output_dir / "test.csv"],
    }

    # A temporary SQLite table records one row per exact feature group.
    # It lets the script verify that no feature group was assigned to
    # multiple splits without retaining millions of keys in Python RAM.
    db_path = output_dir / "v6_group_assignment.sqlite"
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA temp_store=FILE")
    conn.execute("""
        CREATE TABLE group_assignment (
            feature_key BLOB PRIMARY KEY,
            split_id INTEGER NOT NULL
        ) WITHOUT ROWID
    """)
    conn.execute("""
        CREATE TEMP TABLE lookup_keys (
            feature_key BLOB PRIMARY KEY
        ) WITHOUT ROWID
    """)

    total_rows = 0
    split_rows = Counter()
    split_class_counts = {name: Counter() for name in SPLIT_NAMES}
    client_rows = Counter()
    source_rows = Counter()
    source_metadata_copy = dict(source_metadata)

    try:
        # Pass 1: create deterministic feature-group -> split assignments.
        print("\n========== PASS 1: GROUP ASSIGNMENT ==========", flush=True)
        for file_name, original_client in INPUT_FILES:
            path = input_dir / file_name
            print(f"\nIndexing: {file_name}", flush=True)
            file_count = 0

            for chunk in pd.read_csv(
                path,
                chunksize=args.chunk_size,
                usecols=FEATURES + ["label"],
                low_memory=False,
            ):
                # Match the original preparation pipeline's float32 feature
                # representation before hashing.
                X = chunk[FEATURES].apply(pd.to_numeric, errors="coerce")
                X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
                X = X.astype(np.float32)

                h1 = row_hashes(X)
                split_ids = split_from_hash(h1)
                feature_keys = exact_feature_keys(X)

                unique_records = {}
                for feature_key, sid in zip(feature_keys, split_ids):
                    sid_int = int(sid)
                    previous = unique_records.get(feature_key)
                    if previous is not None and previous != sid_int:
                        raise RuntimeError(
                            "Internal error: an identical feature row received "
                            "different split assignments."
                        )
                    unique_records[feature_key] = sid_int

                conn.executemany(
                    """
                    INSERT OR IGNORE INTO group_assignment
                    (feature_key, split_id) VALUES (?, ?)
                    """,
                    unique_records.items(),
                )
                conn.commit()

                n = len(chunk)
                file_count += n
                total_rows += n
                del chunk, X, h1, split_ids, feature_keys, unique_records

                if file_count % 250_000 < args.chunk_size:
                    print(f"  Indexed {file_count:,} rows", flush=True)

            source_rows[file_name] = file_count
            print(f"  Completed: {file_count:,} rows", flush=True)

        unique_groups = conn.execute(
            "SELECT COUNT(*) FROM group_assignment"
        ).fetchone()[0]

        print(f"\nInput records: {total_rows:,}")
        print(f"Unique exact feature groups: {unique_groups:,}")

        # Verify the split assignment table has exactly one split per key.
        split_group_counts = {
            SPLIT_NAMES[sid]: count
            for sid, count in conn.execute(
                "SELECT split_id, COUNT(*) FROM group_assignment "
                "GROUP BY split_id"
            ).fetchall()
        }
        print("Unique groups by assigned split:")
        for name in SPLIT_NAMES:
            print(f"  {name}: {split_group_counts.get(name, 0):,}")

        # Build a compact lookup for each chunk from SQLite. This avoids
        # loading the complete 2.5M-group mapping into Python memory.
        print("\n========== PASS 2: WRITE V6 CSV FILES ==========", flush=True)

        headers_written = set()
        for file_name, original_client in INPUT_FILES:
            path = input_dir / file_name
            print(f"\nWriting from: {file_name}", flush=True)
            file_count = 0

            for chunk in pd.read_csv(
                path,
                chunksize=args.chunk_size,
                usecols=FEATURES + ["label"],
                low_memory=False,
            ):
                X = chunk[FEATURES].apply(pd.to_numeric, errors="coerce")
                X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
                X = X.astype(np.float32)
                labels = chunk["label"].astype(str).to_numpy()
                unknown_labels = sorted(set(labels.tolist()) - set(label_to_id))
                if unknown_labels:
                    raise ValueError(
                        f"Unknown labels found in {file_name}: {unknown_labels}"
                    )

                label_ids = np.fromiter(
                    (int(label_to_id[label]) for label in labels),
                    dtype=np.int32,
                    count=len(labels),
                )

                h1 = row_hashes(X)
                split_ids = split_from_hash(h1)
                feature_keys = exact_feature_keys(X)

                # Confirm every exact feature row has the assignment from pass 1.
                unique_keys = list(dict.fromkeys(feature_keys))
                conn.execute("DELETE FROM lookup_keys")
                conn.executemany(
                    "INSERT OR IGNORE INTO lookup_keys (feature_key) VALUES (?)",
                    ((key,) for key in unique_keys),
                )
                rows = conn.execute("""
                    SELECT g.feature_key, g.split_id
                    FROM group_assignment AS g
                    INNER JOIN lookup_keys AS k
                    ON g.feature_key = k.feature_key
                """).fetchall()
                mapping = {key: sid for key, sid in rows}

                if len(mapping) != len(unique_keys):
                    raise RuntimeError(
                        "An exact feature key is missing from the assignment database."
                    )

                assigned = np.fromiter(
                    (mapping[key] for key in feature_keys),
                    dtype=np.uint8,
                    count=len(feature_keys),
                )

                if not np.array_equal(assigned, split_ids):
                    raise RuntimeError(
                        "Fingerprint-to-split consistency check failed."
                    )

                # Keep training records distributed across three clients.
                # The source client is retained for rows originally in a
                # training client file. Rows originally in validation/test
                # are assigned deterministically by fingerprint to a client.
                for split_id, split_name in enumerate(SPLIT_NAMES):
                    mask = assigned == split_id
                    if not mask.any():
                        continue

                    part = X.loc[mask].copy()
                    part["label"] = labels[mask]
                    part["label_id"] = label_ids[mask]

                    if split_name == "train":
                        if original_client is not None:
                            client_id = original_client
                            target = output_files["train"][client_id - 1]
                            targets = [(target, np.ones(len(part), dtype=bool))]
                        else:
                            # For records moving from old validation/test
                            # into new training, use a stable fingerprint
                            # modulo three to distribute them.
                            key_values = [key for key, keep in zip(feature_keys, mask) if keep]
                            client_ids = np.fromiter(
                                (
                                    int.from_bytes(hashlib.blake2b(
                                        key,
                                        digest_size=2
                                    ).digest(), "little") % 3
                                for key in key_values),
                                dtype=np.int8,
                                count=len(key_values),
                            ) + 1
                            targets = [
                                (
                                    output_files["train"][client_id - 1],
                                    client_ids == client_id,
                                )
                                for client_id in (1, 2, 3)
                            ]

                        for target, target_mask in targets:
                            if not target_mask.any():
                                continue
                            out = part.loc[target_mask].copy()
                            if target not in headers_written:
                                out.to_csv(target, index=False, mode="w", header=True)
                                headers_written.add(target)
                            else:
                                out.to_csv(target, index=False, mode="a", header=False)

                            count = len(out)
                            client_rows[target.name] += count
                            split_rows["train"] += count
                            split_class_counts["train"].update(
                                Counter(out["label"].tolist())
                            )
                    else:
                        target = output_files[split_name][0]
                        if target not in headers_written:
                            part.to_csv(target, index=False, mode="w", header=True)
                            headers_written.add(target)
                        else:
                            part.to_csv(target, index=False, mode="a", header=False)

                        split_rows[split_name] += len(part)
                        split_class_counts[split_name].update(
                            Counter(part["label"].tolist())
                        )

                file_count += len(chunk)
                del chunk, X, labels, label_ids, h1, split_ids
                del feature_keys, unique_keys, rows, mapping, assigned

                if file_count % 250_000 < args.chunk_size:
                    print(f"  Processed {file_count:,} rows", flush=True)

            print(f"  Completed: {file_count:,} rows", flush=True)

        # Ensure all output files exist, even if a split/client is empty.
        columns = FEATURES + ["label", "label_id"]
        for split_name, paths in output_files.items():
            for path in paths:
                if path not in headers_written:
                    pd.DataFrame(columns=columns).to_csv(path, index=False)

        output_total = sum(split_rows.values())
        if output_total != total_rows:
            raise RuntimeError(
                f"Output row count mismatch: input={total_rows:,}, "
                f"output={output_total:,}"
            )

        # Re-read output headers and verify no duplicate/missing columns.
        for paths in output_files.values():
            for path in paths:
                header = pd.read_csv(path, nrows=0).columns.tolist()
                if header != columns:
                    raise RuntimeError(f"Unexpected output columns in {path}")

        metadata = {
            "dataset": "CICIoT2023",
            "experiment": "independent_federated_learning_v6_group_aware",
            "source_dataset_directory": str(input_dir),
            "source_sampling_fraction_target": source_metadata.get(
                "sample_fraction_target"
            ),
            "source_selected_records": int(total_rows),
            "number_of_features": len(FEATURES),
            "feature_columns": FEATURES,
            "number_of_classes": source_metadata.get("number_of_classes"),
            "class_names": source_metadata.get("class_names"),
            "label_to_id": source_metadata.get("label_to_id"),
            "grouping_method": (
                "Exact byte equality of each contiguous 39-column float32 feature "
                "row, stored as a SQLite BLOB key; label excluded."
            ),
            "split_method": (
                "Exact feature-group-level deterministic hash assignment: "
                "hash fraction <0.70=train, <0.85=validation, otherwise=test. "
                "Identical float32 feature rows are assigned to one split."
            ),
            "target_split_fractions": {
                "train": 0.70,
                "validation": 0.15,
                "test": 0.15,
            },
            "actual_split_records": {
                name: int(split_rows.get(name, 0)) for name in SPLIT_NAMES
            },
            "actual_split_fractions": {
                name: (
                    float(split_rows.get(name, 0) / output_total)
                    if output_total else 0.0
                )
                for name in SPLIT_NAMES
            },
            "unique_feature_groups_by_split": {
                name: int(split_group_counts.get(name, 0))
                for name in SPLIT_NAMES
            },
            "training_clients": {
                "1": output_files["train"][0].name,
                "2": output_files["train"][1].name,
                "3": output_files["train"][2].name,
            },
            "training_client_records": {
                key: int(value) for key, value in client_rows.items()
            },
            "validation_file": "validation.csv",
            "test_file": "test.csv",
            "class_counts_by_split": {
                split: {
                    str(label): int(count)
                    for label, count in split_class_counts[split].items()
                }
                for split in SPLIT_NAMES
            },
            "input_file_records": {
                key: int(value) for key, value in source_rows.items()
            },
            "all_original_records_and_labels_preserved": True,
            "conflicting_label_groups": (
                "Preserved; no records or labels are removed or relabeled."
            ),
            "split_hash_note": (
                "A deterministic pandas row hash is used only to assign an "
                "exact feature group to a split. Group identity is the full "
                "float32 feature-row byte sequence, not the hash."
            ),
            "seed": 42,
            "chunk_size": int(args.chunk_size),
        }

        metadata_path = output_dir / "metadata_v6.json"
        metadata_text = json.dumps(metadata, indent=2)
        metadata_path.write_text(metadata_text, encoding="utf-8")
        # Also provide the conventional filename expected by many training scripts.
        (output_dir / "metadata.json").write_text(
            metadata_text, encoding="utf-8"
        )

        expected_classes = set(source_metadata.get("class_names", []))
        missing_classes_by_split = {
            split: sorted(
                expected_classes - set(split_class_counts[split].keys())
            )
            for split in SPLIT_NAMES
        }

        print("\n========== V6 DATASET SUMMARY ==========")
        print(f"Total records: {output_total:,}")
        for name in SPLIT_NAMES:
            count = split_rows.get(name, 0)
            pct = count / output_total * 100 if output_total else 0
            print(f"{name:10s}: {count:,} ({pct:.2f}%)")

        print("\nTraining clients:")
        for key, value in sorted(client_rows.items()):
            print(f"  {key}: {value:,}")

        print("\nMissing classes by split:")
        for split, missing in missing_classes_by_split.items():
            print(f"  {split}: {missing if missing else 'none'}")

        print(f"\nMetadata: {metadata_path}")
        print(f"SQLite group index: {db_path}")
        print("\nSTATUS: DATASET PREPARATION COMPLETED")
        print(
            "Do not train yet. Verify overlap and class counts first."
        )

    finally:
        conn.close()

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise
