"""Train MobileNetV2 from class directories and optionally serve a local preview."""
import argparse
from pathlib import Path


def train(args):
    import tensorflow as tf
    from tensorflow.keras import layers
    from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2

    train_set, validation = tf.keras.utils.image_dataset_from_directory(
        args.dataset, validation_split=0.2, subset="both", seed=42,
        image_size=(224, 224), batch_size=32
    )
    classes = train_set.class_names
    backbone = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights="imagenet")
    backbone.trainable = False
    model = tf.keras.Sequential([
        layers.Input((224, 224, 3)), layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08), layers.Rescaling(1 / 127.5, offset=-1),
        backbone, layers.GlobalAveragePooling2D(), layers.Dense(128, activation="relu"),
        layers.Dropout(0.5), layers.Dense(len(classes), activation="softmax")
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_set, validation_data=validation, epochs=args.epochs)
    args.output.mkdir(exist_ok=True, parents=True)
    model.save(args.output / "waste.keras")
    (args.output / "class_names.txt").write_text("\n".join(classes), encoding="utf8")
    if args.preview:
        import gradio as gr

        def predict(image):
            batch = tf.image.resize(image, [224, 224])[None, ...]
            return dict(zip(classes, map(float, model.predict(batch, verbose=0)[0])))

        gr.Interface(predict, gr.Image(type="numpy"), gr.Label()).launch(
            server_name="127.0.0.1", share=False
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/waste"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--preview", action="store_true")
    train(parser.parse_args())
