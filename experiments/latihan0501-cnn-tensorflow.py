# -*- coding: utf-8 -*-
"""
Created on Mon Oct 13 23:16:49 2025

@author: Oka Wisnawa
"""

import tensorflow as tf
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt

# === 1. Load Dataset COCO ===
dataset, info = tfds.load('coco/2017', with_info=True, as_supervised=True)
train_ds = dataset['train']
val_ds = dataset['validation']

NUM_CLASSES = info.features['objects']['label'].num_classes
IMG_SIZE = (128, 128)
BATCH_SIZE = 32

# === 2. Preprocessing ===
def preprocess(image, label):
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

train_ds = train_ds.map(preprocess).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.map(preprocess).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# === 3. CNN Model ===
model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=IMG_SIZE + (3,)),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Conv2D(128, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(NUM_CLASSES, activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# === 4. Training ===
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10
)

# === 5. Evaluasi ===
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.legend()
plt.show()

# === 6. Simpan Model ===
model.save('cnn_coco_classifier_experiment_1')