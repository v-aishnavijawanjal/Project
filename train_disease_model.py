"""
train_disease_model.py
-----------------------
Trains the real CNN (transfer learning on MobileNetV2) used for crop disease
detection from leaf images.

IMPORTANT - dataset required:
This script expects the public "PlantVillage" dataset (38 classes, ~54,000
images), arranged as one folder per class:

    dataset/
        Apple___Apple_scab/
            img1.jpg ...
        Apple___Black_rot/
            ...
        Tomato___healthy/
            ...
        ...

Download it (free, ~700 MB) from either:
    - Kaggle:  https://www.kaggle.com/datasets/emmarex/plantdisease
    - GitHub:  https://github.com/spMohanty/PlantVillage-Dataset

Place/extract it so the folder structure above sits at ./dataset relative to
this file, or pass --data /path/to/dataset.

Run:
    pip install tensorflow
    python ml/train_disease_model.py --data ./dataset --epochs 15

Produces:
    ml/disease_model.h5        -> trained Keras model
    ml/disease_classes.json    -> class index -> class name mapping (already provided)
    ml/disease_model_report.txt

Once ml/disease_model.h5 exists, app.py automatically switches from the
color-analysis demo mode to real CNN inference - no other code changes needed.
"""

import argparse
import json
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=os.path.join(BASE_DIR, "dataset"),
                         help="Path to the PlantVillage-style dataset folder")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--img_size", type=int, default=224)
    args = parser.parse_args()

    if not os.path.isdir(args.data):
        raise SystemExit(
            f"\nDataset folder not found at '{args.data}'.\n"
            "Download the PlantVillage dataset (see the docstring at the top of "
            "this file for links) and pass its path with --data, e.g.\n\n"
            "    python ml/train_disease_model.py --data ./dataset\n"
        )

    # Imports are inside main() so the rest of the Flask app can run fine
    # even on machines where tensorflow is not installed.
    import tensorflow as tf
    from tensorflow.keras import layers, models
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    img_size = (args.img_size, args.img_size)

    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        validation_split=0.15,
        rotation_range=25,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.15,
        horizontal_flip=True,
    )

    train_gen = train_datagen.flow_from_directory(
        args.data,
        target_size=img_size,
        batch_size=args.batch_size,
        subset="training",
        class_mode="categorical",
    )
    val_gen = train_datagen.flow_from_directory(
        args.data,
        target_size=img_size,
        batch_size=args.batch_size,
        subset="validation",
        class_mode="categorical",
    )

    num_classes = train_gen.num_classes

    # --- Transfer learning base ---
    base_model = MobileNetV2(
        input_shape=(args.img_size, args.img_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False  # freeze for stage 1

    inputs = layers.Input(shape=(args.img_size, args.img_size, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = models.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    print("\n--- Stage 1: training classifier head (base frozen) ---")
    model.fit(train_gen, validation_data=val_gen, epochs=max(3, args.epochs // 3))

    # --- Stage 2: fine-tune the top layers of the base model ---
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    print("\n--- Stage 2: fine-tuning top layers ---")
    history = model.fit(train_gen, validation_data=val_gen, epochs=args.epochs)

    val_loss, val_acc = model.evaluate(val_gen)
    report = f"Final validation accuracy: {val_acc:.4f}\nFinal validation loss: {val_loss:.4f}\n"
    print(report)
    with open(os.path.join(BASE_DIR, "disease_model_report.txt"), "w") as f:
        f.write(report)

    # Save class index -> class name mapping (order matters, must match model output)
    idx_to_class = {v: k for k, v in train_gen.class_indices.items()}
    ordered_classes = [idx_to_class[i] for i in range(num_classes)]
    with open(os.path.join(BASE_DIR, "disease_classes.json"), "w") as f:
        json.dump(ordered_classes, f, indent=2)

    model.save(os.path.join(BASE_DIR, "disease_model.h5"))
    print(f"\nSaved model to {os.path.join(BASE_DIR, 'disease_model.h5')}")
    print("app.py will now automatically use this trained model.")


if __name__ == "__main__":
    main()
