from pathlib import Path

source = Path("train_ciciot_group_aware_v7.py")
target = Path("train_ciciot_group_aware_v9.py")

code = source.read_text(encoding="utf-8")

code = code.replace("independent_fl_v7", "independent_fl_v9")
code = code.replace("group_aware_v7", "group_aware_v9")
code = code.replace("V7", "V9")
code = code.replace("v7", "v9")

code = code.replace(
    "group_aware_v9_equal_natural_sqrt_sampling",
    "group_aware_v9_lower_learning_rate"
)

code = code.replace(
    "sampling mixture changed from 70/30 to 50/50; other training settings retained",
    "learning rate reduced from 0.0003 to 0.0002; other settings retained from V7"
)

code = code.replace(
    "'controlled_change_from_v6'",
    "'controlled_change_from_v7'"
)

target.write_text(code, encoding="utf-8")

print("V9 script created.")
print("Sampling: 50/50")
print("Learning rate experiment: 0.0002")
print("V7 source remains unchanged.")
