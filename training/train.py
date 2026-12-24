"""Prototype only: train a tiny CNN on augmented crops of four reference images.
No independent validation data is available. Do not interpret training accuracy as real accuracy.
"""
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance
import tensorflow as tf

root = Path(__file__).resolve().parents[1]
assets = root / 'app/src/main/assets'
files = ['001_wood.jpg', '002_marble.jpg', '003_cream.jpg', '004_orange.jpg']
labels = [0, 1, 0, 2]  # wood, marble, wood, solid
rng = np.random.default_rng(42)
tf.keras.utils.set_random_seed(42)
x, y = [], []
for filename, label in zip(files, labels):
    im = Image.open(assets / filename).convert('RGB')
    w, h = im.size
    for _ in range(350):
        side = int(rng.uniform(.35, .95) * min(w, h))
        left = int(rng.integers(0, w-side+1)); top = int(rng.integers(0, h-side+1))
        crop = im.crop((left, top, left+side, top+side)).resize((96,96))
        if rng.random() < .5: crop = crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        crop = ImageEnhance.Brightness(crop).enhance(float(rng.uniform(.92,1.08)))
        x.append(np.asarray(crop, dtype=np.float32)/255.0); y.append(label)
x=np.stack(x); y=np.array(y)
model=tf.keras.Sequential([
    tf.keras.layers.Input((96,96,3)),
    tf.keras.layers.Conv2D(16, 5, strides=2, activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(32, 3, activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(48, 3, activation='relu'),
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(3, activation='softmax')])
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(x,y,epochs=12,batch_size=32,verbose=2)
# Export a fixed inference signature, avoiding Keras 3 conversion paths.
@tf.function(input_signature=[tf.TensorSpec([1, 96, 96, 3], tf.float32)])
def infer(images):
    return model(images, training=False)

converter = tf.lite.TFLiteConverter.from_concrete_functions(
    [infer.get_concrete_function()], model)
converter.optimizations = []
output = converter.convert()
# Check the exported model before packaging it in the APK.
interpreter = tf.lite.Interpreter(model_content=output)
interpreter.allocate_tensors()
input_info = interpreter.get_input_details()[0]
output_info = interpreter.get_output_details()[0]
assert list(input_info['shape']) == [1, 96, 96, 3]
assert list(output_info['shape']) == [1, 3]
interpreter.set_tensor(input_info['index'], np.zeros((1, 96, 96, 3), dtype=np.float32))
interpreter.invoke()
assert np.isfinite(interpreter.get_tensor(output_info['index'])).all()
(assets/'motif.tflite').write_bytes(output)
print('TFLite export and smoke test passed')
