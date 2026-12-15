#!/usr/bin/env python
"""Verify CICIoT2023 V6 row counts, class counts, and exact-feature split isolation."""
from __future__ import annotations

import argparse
import json
import sqlite3
import tempfile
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
SPLITS = {
    "train_client_01.csv": "train",
    "train_client_02.csv": "train",
    "train_client_03.csv": "train",
    "validation.csv": "validation",
    "test.csv": "test",
}

def feature_keys(frame: pd.DataFrame):
    x = frame[FEATURES].apply(pd.to_numeric, errors="coerce")
    x = x.replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
    x = np.ascontiguousarray(x)
    x[x == 0.0] = 0.0
    dtype = np.dtype((np.void, x.dtype.itemsize * x.shape[1]))
    return [v.tobytes() for v in x.view(dtype).reshape(-1)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=Path, default=Path.cwd())
    ap.add_argument("--chunk-size", type=int, default=20000)
    args = ap.parse_args()
    outdir = args.project_root / "data" / "independent_fl_v6" / "CICIoT2023"
    metadata_path = outdir / "metadata_v6.json"
    if not metadata_path.exists():
        metadata_path = outdir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"V6 metadata not found in {outdir}")
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected_classes = set(meta.get("class_names") or [])
    label_to_id = meta.get("label_to_id") or {}
    expected_total = int(meta.get("source_selected_records", 0))

    with tempfile.TemporaryDirectory(prefix="ciciot_v6_verify_") as td:
        db = sqlite3.connect(str(Path(td) / "verify.sqlite"))
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA synchronous=OFF")
        db.execute("PRAGMA temp_store=FILE")
        db.execute("""CREATE TABLE seen (
            feature_key BLOB PRIMARY KEY,
            split_name TEXT NOT NULL
        ) WITHOUT ROWID""")

        split_rows = Counter()
        split_classes = {s: Counter() for s in ("train", "validation", "test")}
        file_rows = Counter()
        errors = []

        for filename, split in SPLITS.items():
            path = outdir / filename
            if not path.exists():
                errors.append(f"Missing output file: {filename}")
                continue
            print(f"\nChecking {filename} ...", flush=True)
            nfile = 0
            for chunk in pd.read_csv(path, chunksize=args.chunk_size, low_memory=False):
                missing_cols = [c for c in FEATURES + ["label", "label_id"] if c not in chunk.columns]
                if missing_cols:
                    errors.append(f"{filename}: missing columns {missing_cols}")
                    break

                labels = chunk["label"].astype(str)
                ids = pd.to_numeric(chunk["label_id"], errors="coerce")
                bad_ids = [
                    label for label, value in zip(labels, ids)
                    if label not in label_to_id or pd.isna(value) or int(value) != int(label_to_id[label])
                ]
                if bad_ids:
                    errors.append(f"{filename}: label/label_id mismatch, examples={bad_ids[:5]}")

                keys = feature_keys(chunk)
                unique_keys = list(dict.fromkeys(keys))
                db.execute("CREATE TEMP TABLE IF NOT EXISTS batch_keys (feature_key BLOB PRIMARY KEY) WITHOUT ROWID")
                db.execute("DELETE FROM batch_keys")
                db.executemany("INSERT OR IGNORE INTO batch_keys VALUES (?)", ((k,) for k in unique_keys))
                conflicts = db.execute("""
                    SELECT COUNT(*) FROM batch_keys b
                    JOIN seen s ON s.feature_key=b.feature_key
                    WHERE s.split_name != ?
                """, (split,)).fetchone()[0]
                if conflicts:
                    errors.append(f"{filename}: {conflicts:,} exact feature groups already appeared in another split")
                db.executemany(
                    "INSERT OR IGNORE INTO seen(feature_key, split_name) VALUES (?, ?)",
                    ((k, split) for k in unique_keys),
                )
                db.commit()

                n = len(chunk)
                nfile += n
                file_rows[filename] += n
                split_rows[split] += n
                split_classes[split].update(labels.tolist())
                if nfile % 250000 < args.chunk_size:
                    print(f"  Read {nfile:,} rows", flush=True)
            print(f"  Total: {nfile:,}", flush=True)

        total = sum(split_rows.values())
        unique_groups = db.execute("SELECT COUNT(*) FROM seen").fetchone()[0]
        print("\n========== V6 VERIFICATION SUMMARY ==========")
        print(f"Total output records: {total:,}")
        print(f"Expected records from metadata: {expected_total:,}")
        print(f"Unique exact feature groups across all splits: {unique_groups:,}")
        print("\nSplit counts:")
        for s in ("train", "validation", "test"):
            print(f"  {s}: {split_rows[s]:,} ({split_rows[s]/total:.2%})" if total else f"  {s}: 0")
        print("\nTraining client counts:")
        for f in ("train_client_01.csv", "train_client_02.csv", "train_client_03.csv"):
            print(f"  {f}: {file_rows[f]:,}")
        print("\nClass counts by split:")
        for s in ("train", "validation", "test"):
            found = set(split_classes[s])
            missing = sorted(expected_classes - found)
            print(f"  {s}: {len(found)}/{len(expected_classes)} classes; missing={missing if missing else 'none'}")
            print(f"    records by class: {dict(sorted(split_classes[s].items()))}")

        if total != expected_total:
            errors.append(f"Total records mismatch: output={total}, metadata={expected_total}")
        for s in ("train", "validation", "test"):
            missing = expected_classes - set(split_classes[s])
            if missing:
                errors.append(f"{s} is missing classes: {sorted(missing)}")
        client_sum = sum(file_rows[f] for f in ("train_client_01.csv", "train_client_02.csv", "train_client_03.csv"))
        if client_sum != split_rows["train"]:
            errors.append(f"Training client total {client_sum} != train split total {split_rows['train']}")

        # Close SQLite before TemporaryDirectory removes its files (required on Windows).
        db.close()

        print("\n========== RESULT ==========")
        if errors:
            print("VERIFICATION FAILED")
            for e in errors:
                print(" - " + e)
            raise SystemExit(1)
        print("VERIFICATION PASSED")
        print("- All expected records are present.")
        print("- All 34 classes are present in train, validation, and test.")
        print("- Label IDs match the metadata mapping.")
        print("- No exact 39-feature group crosses train/validation/test.")

if __name__ == "__main__":
    main()
