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
converter=tf.lite.TFLiteConverter.from_keras_model(model)
(assets/'motif.tflite').write_bytes(converter.convert())
