from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULT_DIR = ROOT / "results" / "independent_fl_v6" / "CICIoT2023"

metrics_file = RESULT_DIR / "group_aware_v6_mixed_sampling_test_metrics.json"
report_file = RESULT_DIR / "group_aware_v6_mixed_sampling_classification_report.csv"
matrix_file = RESULT_DIR / "group_aware_v6_mixed_sampling_confusion_matrix.csv"

for p in (metrics_file, report_file, matrix_file):
    if not p.exists():
        raise FileNotFoundError(
            f"Required analysis output not found: {p}\n"
            "Confirm V6 training completed and generated its report and confusion matrix."
        )

metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
report = pd.read_csv(report_file, index_col=0)
cm = pd.read_csv(matrix_file, index_col=0)

# Keep actual class rows only; sklearn's report also contains aggregate rows.
aggregate_names = {"accuracy", "macro avg", "weighted avg", "micro avg", "samples avg"}
classes = report.loc[~report.index.isin(aggregate_names)].copy()
for col in ("precision", "recall", "f1-score", "support"):
    classes[col] = pd.to_numeric(classes[col], errors="coerce")
classes = classes.dropna(subset=["f1-score", "support"])

classes["support"] = classes["support"].astype(int)
# Derive true positives and false negatives directly from the confusion matrix.
classes["true_positives"] = [int(cm.loc[c, c]) for c in classes.index]
classes["false_negatives"] = classes["support"] - classes["true_positives"]
classes["error_rate"] = classes["false_negatives"] / classes["support"].clip(lower=1)

hardest = classes.sort_values(["f1-score", "recall"], ascending=[True, True]).head(10)
best = classes.sort_values(["f1-score", "recall"], ascending=[False, False]).head(10)

# Find the most frequent off-diagonal confusions.
confusions = []
for actual in cm.index:
    for predicted in cm.columns:
        if actual != predicted:
            n = int(cm.loc[actual, predicted])
            if n:
                confusions.append({
                    "actual_class": actual,
                    "predicted_as": predicted,
                    "misclassified_records": n,
                    "actual_class_support": int(cm.loc[actual].sum()),
                    "share_of_actual_class": n / max(int(cm.loc[actual].sum()), 1),
                })
confusions = pd.DataFrame(confusions)
if not confusions.empty:
    confusions = confusions.sort_values("misclassified_records", ascending=False)

hardest.to_csv(RESULT_DIR / "v6_top_10_hardest_classes.csv", index_label="class")
best.to_csv(RESULT_DIR / "v6_top_10_best_classes.csv", index_label="class")
confusions.head(50).to_csv(RESULT_DIR / "v6_top_50_confusions.csv", index=False)

print("========== V6 TEST CLASSIFICATION ANALYSIS ==========")
print(f"Accuracy: {metrics['accuracy']:.4%}")
print(f"Macro-F1: {metrics['macro_f1']:.4f}")
print(f"Weighted-F1: {metrics['weighted_f1']:.4f}")
print(f"Test records: {metrics['test_records']:,}")
print("\nTOP 10 HARDEST CLASSES (lowest F1)")
print(hardest[["precision", "recall", "f1-score", "support", "false_negatives"]].to_string())
print("\nTOP 10 BEST CLASSES (highest F1)")
print(best[["precision", "recall", "f1-score", "support", "false_negatives"]].to_string())
print("\nTOP 20 CONFUSIONS (actual -> predicted)")
if confusions.empty:
    print("No off-diagonal confusions found.")
else:
    print(confusions.head(20).to_string(index=False))
print("\nSaved:")
print(" -", RESULT_DIR / "v6_top_10_hardest_classes.csv")
print(" -", RESULT_DIR / "v6_top_10_best_classes.csv")
print(" -", RESULT_DIR / "v6_top_50_confusions.csv")
