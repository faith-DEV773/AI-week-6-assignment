# !pip install -q tensorflow tensorflow-datasets tensorflow-model-optimization tflite-runtime
import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
import pathlib
from tensorflow import layers, models, _KerasLazyLoader
from tensorflow import QuantizeConfig
from tensorflow import quantize_model

# 1) Load or prepare dataset
# Replace with your recycled-items dataset. Here we mock with tfds 'beans' to illustrate pipeline.
# For your project, create a folder dataset_dir/class_name/*.jpg for each class.
dataset_name = 'beans'  # placeholder; swap with your own images
(ds_train, ds_val, ds_test), ds_info = tfds.load(
    dataset_name, split=['train', 'validation', 'test'], as_supervised=True, with_info=True
)

IMG_SIZE = (160, 160)
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE

def preprocess(image, label):
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

train_ds = ds_train.map(preprocess).shuffle(1000).batch(BATCH_SIZE).prefetch(AUTOTUNE)
val_ds = ds_val.map(preprocess).batch(BATCH_SIZE).prefetch(AUTOTUNE)
test_ds = ds_test.map(preprocess).batch(BATCH_SIZE).prefetch(AUTOTUNE)

num_classes = ds_info.features['label'].num_classes

# 2) Build a lightweight model (MobileNetV2 backbone)
base = tf.keras.applications.MobileNetV2(input_shape=IMG_SIZE + (3,), include_top=False, weights='imagenet')
base.trainable = False  # freeze for transfer learning

model = models.Sequential([
    base,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.2),
    layers.Dense(num_classes, activation='softmax')
])

model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

history = model.fit(train_ds, validation_data=val_ds, epochs=5)

# 3) Evaluate and export SavedModel
test_loss, test_acc = model.evaluate(test_ds)
print(f"Test accuracy: {test_acc:.4f}")

saved_dir = pathlib.Path("saved_models/mobilenetv2_recyclables")
saved_dir.mkdir(parents=True, exist_ok=True)
model.save(saved_dir.as_posix())

# 4) Convert to TFLite (float)
converter = tf.lite.TFLiteConverter.from_saved_model(saved_dir.as_posix())
tflite_model = converter.convert()
pathlib.Path("model_float.tflite").write_bytes(tflite_model)

# 5) Post-training integer quantization for edge performance
def representative_data_gen():
    for images, _ in train_ds.take(50):
        yield [tf.cast(images, tf.float32)]

converter_8 = tf.lite.TFLiteConverter.from_saved_model(saved_dir.as_posix())
converter_8.optimizations = [tf.lite.Optimize.DEFAULT]
converter_8.representative_dataset = representative_data_gen
converter_8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter_8.inference_input_type = tf.uint8
converter_8.inference_output_type = tf.uint8
tflite_int8 = converter_8.convert()
pathlib.Path("model_int8.tflite").write_bytes(tflite_int8)

# 6) TFLite inference test (on CPU)
interpreter = tf.lite.Interpreter(model_path="model_int8.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

def run_tflite_batch(images):
    # Expect uint8 input when using full int8 quantization
    inp = (images.numpy() * 255).astype(np.uint8)
    interpreter.set_tensor(input_details[0]['index'], inp)
    interpreter.invoke()
    preds = interpreter.get_tensor(output_details[0]['index'])
    return preds

# quick sanity check on a small batch
for images, labels in test_ds.take(1):
    preds = run_tflite_batch(images)
    pred_labels = preds.argmax(axis=1)
    acc = (pred_labels == labels.numpy()).mean()
    print(f"TFLite batch accuracy (approx): {acc:.4f}")