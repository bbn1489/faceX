import numpy as np
import matplotlib.pyplot as plt

from keras import layers, callbacks, models, utils
import tensorflow as tf

# ─────────────────────────────────────────────────────────────────────────────
# FER2013 — Fixed & Improved Training Script
# Bugs fixed (see comments marked BUG-N):
#   BUG-1  No validation dataset  → model trained with no val_loss to monitor
#   BUG-2  patience='1' (string)  → TypeError crash at training start
#   BUG-3  EarlyStopping kills training too fast (patience=1 even if fixed)
#   BUG-4  No data augmentation   → massive overfitting on FER2013
#   BUG-5  No Dropout             → model memorises train set, random on test
#   BUG-6  No dataset caching/prefetch → slow and not shuffled between epochs
#   BUG-7  ModelCheckpoint & EarlyStopping monitoring val_loss but no val data
#   BUG-8  EarlyStopping missing restore_best_weights=True
#   BUG-9  FER2013 class imbalance not handled (disgust has ~600 vs happy ~8k)
# ─────────────────────────────────────────────────────────────────────────────

# ── 1. Paths ──────────────────────────────────────────────────────────────────
TRAIN_DIR = r"C:\\Users\\bbnro\\Downloads\\archive (1)\\train"
VAL_DIR   = r"C:\\Users\\bbnro\\Downloads\\archive (1)\\test"   # ← use your val/test folder
# If you only have a train folder uncomment the next section instead and
# comment out the separate val dataset load below.

IMG_SIZE   = (48, 48)
BATCH_SIZE = 64
EPOCHS     = 60      # EarlyStopping will halt long before this

# ── 2. Load datasets ──────────────────────────────────────────────────────────
train_ds = utils.image_dataset_from_directory(
    TRAIN_DIR,
    labels='inferred',
    label_mode='categorical',
    color_mode='grayscale',
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,          # Important: shuffle training data each epoch
    seed=42,
)

# BUG-1 FIX: Load a separate validation dataset so val_loss is available.
# If you only have one folder, replace these two lines with:
#   train_ds, val_ds = keras.utils.split_dataset(full_ds, right_size=0.2)
val_ds = utils.image_dataset_from_directory(
    VAL_DIR,
    labels='inferred',
    label_mode='categorical',
    color_mode='grayscale',
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
    seed=42,
)

CLASS_NAMES = train_ds.class_names
NUM_CLASSES = len(CLASS_NAMES)
print("Classes:", CLASS_NAMES)

# ── 3. Quick sanity-check visualisation ──────────────────────────────────────
for img, label in train_ds.take(1):
    print("Batch shape:", img.shape)
    plt.figure(figsize=(10, 4))
    for i in range(10):
        plt.subplot(2, 5, i + 1)
        plt.imshow(img[i].numpy().astype("uint8"), cmap="gray")
        plt.title(CLASS_NAMES[np.argmax(label[i])], fontsize=8)
        plt.axis("off")
    plt.tight_layout()
    plt.savefig("sample_images.png", dpi=100)
    plt.show()

# ── 4. BUG-9 FIX: Compute class weights to handle FER2013 imbalance ──────────
# FER2013 class distribution (approximate):
#   angry ~4k, disgust ~600, fear ~4k, happy ~8k, sad ~4.5k, surprise ~3.2k, neutral ~6k
# We weight rare classes higher so the model doesn't just predict "happy".
import os
class_counts = []
for cls in CLASS_NAMES:
    cls_path = os.path.join(TRAIN_DIR, cls)
    if os.path.isdir(cls_path):
        class_counts.append(len(os.listdir(cls_path)))
    else:
        class_counts.append(1)

total_samples = sum(class_counts)
class_weights = {
    i: total_samples / (NUM_CLASSES * count)
    for i, count in enumerate(class_counts)
}
print("\nClass weights:")
for i, name in enumerate(CLASS_NAMES):
    print(f"  {name:12s}: {class_weights[i]:.3f}  ({class_counts[i]} samples)")

# ── 5. BUG-6 FIX: Cache and prefetch for performance ─────────────────────────
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(buffer_size=1000, seed=42).prefetch(AUTOTUNE)
val_ds   = val_ds.cache().prefetch(AUTOTUNE)

# ── 6. BUG-4 FIX: Data augmentation layer ────────────────────────────────────
# FER2013 images are already 48×48 cropped faces; keep augmentations mild.
data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),          # faces look the same mirrored
    layers.RandomRotation(0.08),              # ±~5 degrees
    layers.RandomZoom(0.1),                   # slight zoom
    layers.RandomTranslation(0.05, 0.05),     # tiny shifts
    layers.RandomContrast(0.1),               # brightness/contrast variation
], name="augmentation")

# ── 7. Build the CNN model ────────────────────────────────────────────────────
inputs = layers.Input(shape=(48, 48, 1))

# Augmentation only active during training (Keras handles this automatically)
x = data_augmentation(inputs)

# Normalise pixel values to [0, 1]
x = layers.Rescaling(1.0 / 255)(x)

# Block 1
x = layers.Conv2D(32, 3, padding="same")(x)
x = layers.BatchNormalization()(x)
x = layers.Activation("relu")(x)
x = layers.Conv2D(32, 3, padding="same")(x)
x = layers.BatchNormalization()(x)
x = layers.Activation("relu")(x)
x = layers.MaxPooling2D()(x)
x = layers.Dropout(0.25)(x)               # BUG-5 FIX: Dropout after pooling

# Block 2
x = layers.Conv2D(64, 3, padding="same")(x)
x = layers.BatchNormalization()(x)
x = layers.Activation("relu")(x)
x = layers.Conv2D(64, 3, padding="same")(x)
x = layers.BatchNormalization()(x)
x = layers.Activation("relu")(x)
x = layers.MaxPooling2D()(x)
x = layers.Dropout(0.25)(x)

# Block 3
x = layers.Conv2D(128, 3, padding="same")(x)
x = layers.BatchNormalization()(x)
x = layers.Activation("relu")(x)
x = layers.Conv2D(128, 3, padding="same")(x)
x = layers.BatchNormalization()(x)
x = layers.Activation("relu")(x)
x = layers.MaxPooling2D()(x)
x = layers.Dropout(0.25)(x)

# Classifier head
x = layers.Flatten()(x)
x = layers.Dense(256)(x)
x = layers.BatchNormalization()(x)
x = layers.Activation("relu")(x)
x = layers.Dropout(0.5)(x)                # BUG-5 FIX: heavy dropout before output

x = layers.Dense(128)(x)
x = layers.BatchNormalization()(x)
x = layers.Activation("relu")(x)
x = layers.Dropout(0.3)(x)

outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

cnn_model = models.Model(inputs, outputs)
cnn_model.summary()

# ── 8. Compile ────────────────────────────────────────────────────────────────
cnn_model.compile(
    loss="categorical_crossentropy",
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    metrics=["accuracy"],
)

# ── 9. Callbacks ──────────────────────────────────────────────────────────────

# BUG-7 FIX: Both callbacks now monitor val_loss, which exists because we
#             pass validation_data to fit() below.
model_checkpoint = callbacks.ModelCheckpoint(
    "trained_cnn.keras",
    monitor="val_loss",
    save_best_only=True,
    verbose=1,
)

# BUG-2 FIX: patience must be an integer, NOT a string '1'
# BUG-3 FIX: patience=10 gives the model room to improve before stopping
# BUG-8 FIX: restore_best_weights=True restores the best checkpoint on stop
earlyspot = callbacks.EarlyStopping(
    monitor="val_loss",
    patience=10,                    # was patience='1' (string) → crash + too aggressive
    restore_best_weights=True,      # loads the best weights when stopping
    verbose=1,
)

# Optional: reduce learning rate when plateauing (helps a lot on FER2013)
reduce_lr = callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=4,
    min_lr=1e-6,
    verbose=1,
)

tensorboard = callbacks.TensorBoard(log_dir="./log")

# ── 10. Train ─────────────────────────────────────────────────────────────────
history = cnn_model.fit(
    train_ds,
    epochs=EPOCHS,
    validation_data=val_ds,         # BUG-1 FIX: validation data provided
    class_weight=class_weights,     # BUG-9 FIX: class weighting for imbalance
    callbacks=[model_checkpoint, earlyspot, reduce_lr, tensorboard],
)

# ── 11. Plot training curves ──────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(history.history["accuracy"],     label="Train Accuracy")
ax1.plot(history.history["val_accuracy"], label="Val Accuracy")
ax1.set_title("Accuracy"); ax1.set_xlabel("Epoch"); ax1.legend()

ax2.plot(history.history["loss"],     label="Train Loss")
ax2.plot(history.history["val_loss"], label="Val Loss")
ax2.set_title("Loss"); ax2.set_xlabel("Epoch"); ax2.legend()

plt.tight_layout()
plt.savefig("training_curves.png", dpi=150)
plt.show()
print("Best val_accuracy:", max(history.history["val_accuracy"]))
