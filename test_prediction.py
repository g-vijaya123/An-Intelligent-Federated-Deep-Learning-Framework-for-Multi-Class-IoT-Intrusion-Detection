import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.inference.predict_iot_traffic import IoTIntrusionDetector


DATA_PATH = (
    ROOT / "data" / "independent_fl_v6" /
    "CICIoT2023" / "test.csv"
)

detector = IoTIntrusionDetector()

print("\n===== V7 MODEL LOADED SUCCESSFULLY =====")

sample = pd.read_csv(DATA_PATH, nrows=1)

features = detector.features

result = detector.predict(sample[features])

print("\n===== V7 INTRUSION DETECTION RESULT =====")
print("Predicted class:", result["predicted_class"])
print("Class ID:", result["predicted_class_id"])
print("Confidence:", f'{result["confidence"]:.4%}')

print("\n===== TOP 5 PREDICTIONS =====")

for item in result["top_5"]:
    print(
        f'{item["class"]:<30} '
        f'{item["confidence"]:.4%}'
    )

print("\n===== ACTUAL TEST LABEL =====")
print(sample["label"].iloc[0])

