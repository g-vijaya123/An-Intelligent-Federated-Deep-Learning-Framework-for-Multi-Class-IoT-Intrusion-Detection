import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf


ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    ROOT / "models" / "independent_fl_v7" /
    "CICIoT2023" / "ciciot_group_aware_v7_federated_mlp.keras"
)

SCALER_PATH = (
    ROOT / "data" / "independent_fl_v6" /
    "CICIoT2023" / "scaler_group_aware_v7.npz"
)

METADATA_PATH = (
    ROOT / "data" / "independent_fl_v6" /
    "CICIoT2023" / "metadata.json"
)


class IoTIntrusionDetector:

    def __init__(self):
        for path in [MODEL_PATH, SCALER_PATH, METADATA_PATH]:
            if not path.exists():
                raise FileNotFoundError(f"Required file not found: {path}")

        self.model = tf.keras.models.load_model(
            MODEL_PATH, compile=False
        )

        scaler = np.load(SCALER_PATH, allow_pickle=False)

        self.mean = scaler["mean"].astype(np.float32)
        self.std = scaler["std"].astype(np.float32)
        self.features = scaler["features"].tolist()

        with open(METADATA_PATH, "r", encoding="utf-8") as file:
            metadata = json.load(file)

        self.class_names = metadata["class_names"]

        if len(self.features) != 39:
            raise ValueError("Expected exactly 39 input features.")

        if len(self.class_names) != 34:
            raise ValueError("Expected exactly 34 class names.")

        if self.model.input_shape[-1] != len(self.features):
            raise ValueError("Model input and scaler feature counts differ.")

        if self.model.output_shape[-1] != len(self.class_names):
            raise ValueError("Model output and class counts differ.")

        if not np.all(np.isfinite(self.mean)):
            raise ValueError("Scaler mean contains invalid values.")

        if not np.all(np.isfinite(self.std)) or np.any(self.std <= 0):
            raise ValueError("Scaler standard deviations are invalid.")

    def predict(self, traffic):
        if isinstance(traffic, dict):
            missing = [f for f in self.features if f not in traffic]
            extra = [f for f in traffic if f not in self.features]

            if missing:
                raise ValueError(f"Missing features: {missing}")

            if extra:
                raise ValueError(f"Unexpected features: {extra}")

            values = [traffic[f] for f in self.features]

        elif isinstance(traffic, pd.DataFrame):
            missing = [f for f in self.features if f not in traffic.columns]

            if missing:
                raise ValueError(f"Missing features: {missing}")

            if len(traffic) != 1:
                raise ValueError("Pass exactly one traffic record.")

            values = traffic[self.features].iloc[0].tolist()

        else:
            values = traffic

        x = np.asarray(values, dtype=np.float32)

        if x.shape != (39,):
            raise ValueError("Input must contain exactly 39 features.")

        if not np.all(np.isfinite(x)):
            raise ValueError("Input contains NaN or infinite values.")

        x = (x - self.mean) / self.std
        x = np.clip(x, -1e6, 1e6).reshape(1, 39)

        probabilities = self.model.predict(x, verbose=0)[0]

        predicted_id = int(np.argmax(probabilities))
        predicted_class = self.class_names[predicted_id]

        top_indices = np.argsort(probabilities)[::-1][:5]

        return {
            "predicted_class": predicted_class,
            "predicted_class_id": predicted_id,
            "confidence": float(probabilities[predicted_id]),
            "top_5": [
                {
                    "class": self.class_names[int(i)],
                    "confidence": float(probabilities[i])
                }
                for i in top_indices
            ]
        }
