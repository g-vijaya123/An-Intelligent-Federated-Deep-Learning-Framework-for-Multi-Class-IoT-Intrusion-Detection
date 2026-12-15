from pathlib import Path

source = Path("train_ciciot_group_aware_v7.py")
target = Path("train_ciciot_group_aware_v8.py")

code = source.read_text(encoding="utf-8")

# Rename V7 paths and experiment identifiers.
code = code.replace("independent_fl_v7", "independent_fl_v8")
code = code.replace("group_aware_v7", "group_aware_v8")
code = code.replace("V7", "V8")
code = code.replace("v7", "v8")

# Change only the sampling mixture.
old_sampling = "0.50 * natural + 0.50 * sqrt_balanced"
new_sampling = "0.40 * natural + 0.60 * sqrt_balanced"

if old_sampling not in code:
    raise ValueError("Original V7 sampling formula was not found.")

code = code.replace(old_sampling, new_sampling)

# Update experiment descriptions.
code = code.replace(
    "50% natural + 50% square-root balancing",
    "40% natural + 60% square-root balancing"
)

code = code.replace(
    "50% natural class frequency + 50% square-root frequency",
    "40% natural class frequency + 60% square-root frequency"
)

code = code.replace(
    "sampling mixture changed from 70/30 to 50/50; other training settings retained",
    "sampling mixture changed from 50/50 to 40/60; other training settings retained"
)

code = code.replace(
    "'controlled_change_from_v6'",
    "'controlled_change_from_v7'"
)

if "0.40 * natural + 0.60 * sqrt_balanced" not in code:
    raise ValueError("V8 sampling configuration verification failed.")

if "independent_fl_v8" not in code:
    raise ValueError("V8 output directory verification failed.")

target.write_text(code, encoding="utf-8")

print("V8 training script created successfully.")
print("V7 source file remains unchanged.")
print("Sampling: 40% natural + 60% square-root.")
print("Other training parameters remain unchanged.")
