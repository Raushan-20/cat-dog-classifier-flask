import io
import os
import numpy as np
from PIL import Image
from flask import Flask, jsonify, render_template, request
import tensorflow as tf

app = Flask(__name__)

MODEL_PATH = os.environ.get("MODEL_PATH", "best_model.keras")
model = tf.keras.models.load_model(MODEL_PATH)


def preprocess_image(file_storage) -> np.ndarray:
    image_bytes = file_storage.read()
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((256, 256))
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file part in request. Send image under key 'file'."}), 400

    file = request.files["file"]
    if not file or file.filename == "":
        return jsonify({"error": "No image selected."}), 400

    try:
        batch = preprocess_image(file)
        prob = float(model.predict(batch, verbose=0)[0][0])

        # Verify train_ds.class_names from your Colab run:
        # typically ['cats', 'dogs'] -> 0 = Cat, 1 = Dog
        if prob >= 0.5:
            label = "Dog"
            confidence = prob * 100.0
        else:
            label = "Cat"
            confidence = (1.0 - prob) * 100.0

        return jsonify({
            "prediction": label,
            "confidence": round(confidence, 2),
            "raw_score": round(prob, 4),
        })
    except Exception as exc:
        return jsonify({"error": f"Failed to process image: {str(exc)}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
