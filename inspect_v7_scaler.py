import numpy as np

path = "data/independent_fl_v6/CICIoT2023/scaler_group_aware_v7.npz"

data = np.load(path)

print("===== V7 SCALER CONTENTS =====")
print("Keys:", data.files)

for key in data.files:
    value = data[key]
    print(f"\n{key}")
    print("Shape:", value.shape)
    print("Dtype:", value.dtype)
    print("First 10 values:", value.flatten()[:10])
