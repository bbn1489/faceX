import os
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf
from keras import callbacks, layers, models, utils


# Dataset and training configuration
DATASET_ROOT = Path(os.getenv("DATASET_ROOT", r"C:\Users\bbnro\Downloads"))
TRAIN_DIR = Path(os.getenv("TRAIN_DIR", str(DATASET_ROOT / "train")))
VAL_DIR = Path(os.getenv("VAL_DIR", str(DATASET_ROOT / "validation")))
CLASS_NAME_ALIASES = {"suprise": "surprise"}
IMG_SIZE = (48, 48)
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "64"))
SEED = 42
SHUFFLE_BUFFER = int(os.getenv("SHUFFLE_BUFFER", "1000"))
MAX_TRAIN_STEPS = int(os.getenv("MAX_TRAIN_STEPS", "0"))
MAX_VAL_STEPS = int(os.getenv("MAX_VAL_STEPS", "0"))
RETRAIN_FROM_SCRATCH = os.getenv("RETRAIN_FROM_SCRATCH", "0") == "1"
HEAD_TRAINABLE_LAYERS = int(os.getenv("HEAD_TRAINABLE_LAYERS", "60"))

# Fine-tuning configuration
FINETUNED_MODEL_PATH = Path(os.getenv("FINETUNED_MODEL_PATH", "trained_cnn_finetuned.keras"))
AUTO_RESUME_FROM_FINETUNED = os.getenv("AUTO_RESUME_FROM_FINETUNED", "1") == "1"
DEFAULT_BASE_MODEL = (
    str(FINETUNED_MODEL_PATH)
    if AUTO_RESUME_FROM_FINETUNED and FINETUNED_MODEL_PATH.exists()
    else "trained_cnn.keras"
)
BASE_MODEL_PATH = Path(os.getenv("BASE_MODEL_PATH", DEFAULT_BASE_MODEL))
LOG_DIR = Path(os.getenv("LOG_DIR", str(Path("log") / "finetune")))
HEAD_EPOCHS = int(os.getenv("HEAD_EPOCHS", "6"))
FINETUNE_EPOCHS = int(os.getenv("FINETUNE_EPOCHS", "30"))
INITIAL_EPOCH = int(os.getenv("INITIAL_EPOCH", "0"))
USE_EARLY_STOPPING = os.getenv("USE_EARLY_STOPPING", "0") == "1"
EARLY_STOPPING_PATIENCE = int(os.getenv("EARLY_STOPPING_PATIENCE", "8"))


def load_datasets():
    if not TRAIN_DIR.exists():
        raise FileNotFoundError(f"Train directory not found: {TRAIN_DIR}")
    if not VAL_DIR.exists():
        raise FileNotFoundError(f"Validation directory not found: {VAL_DIR}")

    train_ds = utils.image_dataset_from_directory(
        TRAIN_DIR,
        labels="inferred",
        label_mode="categorical",
        color_mode="grayscale",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=SEED,
    )

    val_ds = utils.image_dataset_from_directory(
        VAL_DIR,
        labels="inferred",
        label_mode="categorical",
        color_mode="grayscale",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
        seed=SEED,
    )

    return train_ds, val_ds


def display_class_names(class_names):
    return [CLASS_NAME_ALIASES.get(name, name) for name in class_names]


def compute_class_weights(class_names):
    counts = []
    for class_name in class_names:
        class_dir = TRAIN_DIR / class_name
        if not class_dir.exists():
            counts.append(1)
            continue
        file_count = sum(1 for p in class_dir.iterdir() if p.is_file())
        counts.append(max(file_count, 1))

    total = sum(counts)
    num_classes = len(class_names)
    weights = {idx: total / (num_classes * count) for idx, count in enumerate(counts)}
    print("classes:", class_names)
    print("Class weights:")
    for idx, class_name in enumerate(class_names):
        print(f"  {class_name:12s} -> {weights[idx]:.3f} ({counts[idx]} samples)")

    return weights


def build_model(num_classes):
    inputs = layers.Input(shape=(48, 48, 1))
    x = layers.Rescaling(1.0 / 255)(inputs)

    x = layers.Conv2D(32, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(32, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(64, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(64, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(128, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(128, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(256)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.5)(x)

    x = layers.Dense(128)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inputs, outputs)


def compile_model(model, lr):
    model.compile(
        loss="categorical_crossentropy",
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        metrics=["accuracy"],
    )


def create_callbacks():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    callbacks_list = [
        callbacks.ModelCheckpoint(
            filepath=str(FINETUNED_MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
        callbacks.TensorBoard(log_dir=str(LOG_DIR)),
    ]

    if USE_EARLY_STOPPING:
        callbacks_list.insert(
            1,
            callbacks.EarlyStopping(
                monitor="val_loss",
                patience=EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
                verbose=1,
            ),
        )
    return callbacks_list


def set_head_only_trainable(model, keep_trainable):
    for layer in model.layers:
        layer.trainable = True

    if len(model.layers) > keep_trainable:
        for layer in model.layers[:-keep_trainable]:
            layer.trainable = False


def set_all_trainable(model):
    for layer in model.layers:
        layer.trainable = True


def merge_histories(history_dicts):
    merged = {}
    for hist in history_dicts:
        for key, values in hist.items():
            merged.setdefault(key, []).extend(values)
    return merged


def attach_new_classifier_head(base_model, num_classes):
    if len(base_model.layers) < 2:
        raise ValueError("Loaded base model is too shallow to replace classifier head.")
    features = base_model.layers[-2].output
    outputs = layers.Dense(num_classes, activation="softmax", name="transfer_head")(features)
    return models.Model(inputs=base_model.input, outputs=outputs, name=f"{base_model.name}_transfer")


def plot_training_curves(history):
    if not history:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history.get("accuracy", []), label="Train Accuracy")
    ax1.plot(history.get("val_accuracy", []), label="Val Accuracy")
    ax1.set_title("Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.legend()

    ax2.plot(history.get("loss", []), label="Train Loss")
    ax2.plot(history.get("val_loss", []), label="Val Loss")
    ax2.set_title("Loss")
    ax2.set_xlabel("Epoch")
    ax2.legend()

    plt.tight_layout()
    plt.savefig("training_curves_finetune.png", dpi=150)
    plt.show()


def plot_confusion_matrix(model, dataset, class_names):
    true_labels = []
    pred_labels = []

    for images, labels in dataset:
        predictions = model.predict(images, verbose=0)
        true_labels.extend(tf.argmax(labels, axis=1).numpy())
        pred_labels.extend(tf.argmax(predictions, axis=1).numpy())

    matrix = tf.math.confusion_matrix(
        true_labels, pred_labels, num_classes=len(class_names)
    ).numpy()

    plt.figure(figsize=(9, 7))
    plt.imshow(matrix, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    plt.yticks(range(len(class_names)), class_names)
    plt.colorbar()

    threshold = matrix.max() / 2.0 if matrix.size else 0.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            color = "white" if matrix[i, j] > threshold else "black"
            plt.text(j, i, str(matrix[i, j]), ha="center", va="center", color=color)

    plt.tight_layout()
    plt.savefig("confusion_matrix_finetune.png", dpi=150)
    plt.show()


def main():
    tf.keras.utils.set_random_seed(SEED)
    if INITIAL_EPOCH < 0:
        raise ValueError("INITIAL_EPOCH must be >= 0.")
    if INITIAL_EPOCH >= FINETUNE_EPOCHS:
        raise ValueError("INITIAL_EPOCH must be less than FINETUNE_EPOCHS.")

    train_ds, val_ds = load_datasets()
    class_names = train_ds.class_names
    class_names_display = display_class_names(class_names)
    num_classes = len(class_names)

    print(f"Train dir: {TRAIN_DIR}")
    print(f"Validation dir: {VAL_DIR}")
    print("Classes:", class_names_display)
    if class_names != class_names_display:
        print("Class alias mapping applied for display only:", CLASS_NAME_ALIASES)

    data_augmentation = models.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.10),
            layers.RandomTranslation(0.05, 0.05),
            layers.RandomContrast(0.10),
        ],
        name="augmentation",
    )

    def augment_batch(images, labels):
        return data_augmentation(images, training=True), labels

    autotune = tf.data.AUTOTUNE
    train_ds = (
        train_ds.shuffle(SHUFFLE_BUFFER, seed=SEED, reshuffle_each_iteration=True)
        .map(augment_batch, num_parallel_calls=autotune)
        .prefetch(autotune)
    )
    val_ds = val_ds.prefetch(autotune)

    class_weights = compute_class_weights(class_names)

    replaced_classifier_head = False
    if BASE_MODEL_PATH.exists() and not RETRAIN_FROM_SCRATCH:
        model = tf.keras.models.load_model(BASE_MODEL_PATH)
        original_classes = int(model.output_shape[-1])
        if original_classes != num_classes:
            model = attach_new_classifier_head(model, num_classes)
            replaced_classifier_head = True
            print(
                f"Loaded base model from {BASE_MODEL_PATH} with {original_classes} classes. "
                f"Attached new classifier head for {num_classes} FERPlus classes."
            )
        else:
            print(f"Loaded existing model from: {BASE_MODEL_PATH}")
        loaded_existing_model = True
    else:
        model = build_model(num_classes)
        if RETRAIN_FROM_SCRATCH:
            print("RETRAIN_FROM_SCRATCH=1 -> ignoring base model and starting fresh.")
        else:
            print("No base model found. Starting from a newly initialized model.")
        loaded_existing_model = False

    model.summary()
    callbacks_list = create_callbacks()
    histories = []
    fit_kwargs = {}
    if MAX_TRAIN_STEPS > 0:
        fit_kwargs["steps_per_epoch"] = MAX_TRAIN_STEPS
    if MAX_VAL_STEPS > 0:
        fit_kwargs["validation_steps"] = MAX_VAL_STEPS

    if loaded_existing_model and INITIAL_EPOCH == 0:
        print("\nPhase 1: train classifier head only")
        keep_trainable = 1 if replaced_classifier_head else HEAD_TRAINABLE_LAYERS
        set_head_only_trainable(model, keep_trainable=keep_trainable)
        compile_model(model, lr=3e-4)
        head_history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=HEAD_EPOCHS,
            class_weight=class_weights,
            callbacks=callbacks_list,
            **fit_kwargs,
        )
        histories.append(head_history.history)
    elif loaded_existing_model and INITIAL_EPOCH > 0:
        print(
            f"\nSkipping Phase 1 because INITIAL_EPOCH={INITIAL_EPOCH} "
            "(resume fine-tuning mode)."
        )

    print("\nPhase 2: fine-tune full model")
    set_all_trainable(model)
    compile_model(model, lr=3e-5 if loaded_existing_model else 1e-3)
    finetune_history = model.fit(
        train_ds,
        validation_data=val_ds,
        initial_epoch=INITIAL_EPOCH,
        epochs=FINETUNE_EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks_list,
        **fit_kwargs,
    )
    histories.append(finetune_history.history)

    merged_history = merge_histories(histories)
    plot_training_curves(merged_history)
    plot_confusion_matrix(model, val_ds, class_names_display)

    if "val_accuracy" in merged_history:
        best_val = max(merged_history["val_accuracy"])
        print(f"Best val_accuracy: {best_val:.4f}")

    model.save(FINETUNED_MODEL_PATH)
    print(f"Saved fine-tuned model to: {FINETUNED_MODEL_PATH}")


if __name__ == "__main__":
    main()
