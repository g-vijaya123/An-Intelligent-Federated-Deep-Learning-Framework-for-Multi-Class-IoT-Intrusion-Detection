import tensorflow as tf

path = "models/independent_fl_v7/CICIoT2023/ciciot_group_aware_v7_federated_mlp.keras"

model = tf.keras.models.load_model(path, compile=False)

print("===== V7 MODEL INFORMATION =====")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)
model.summary()
