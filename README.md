# Cat vs. Dog Image Classifier (CNN)

A binary image classification project built with a **Convolutional Neural Network (CNN)** in **TensorFlow / Keras** on the `dogs-vs-cats` dataset, saved as `best_model.keras` and paired with a lightweight Flask app for visual inspection and inference testing.

## Problem & Formulation
- **Task:** Binary visual classification between **Cat** and **Dog** images.
- **Input Representation:** RGB images resized to `256 × 256` (`(256, 256, 3)`) and normalized to `[0.0, 1.0]` (`float32` divided by `255.0`).
- **Output & Decision Rule:** Sigmoid output probability `p` for a single batch item (`(1, 256, 256, 3)`):
  - `p >= 0.5` -> **Dog** (confidence `p * 100%`)
  - `p < 0.5` -> **Cat** (confidence `(1.0 - p) * 100%`)
  - *(Verify `class_names` ordering from training so class indices `0` and `1` match your dataset split.)*

## ML Workflow & Modeling Notes
1. **Data & Preprocessing Parity:** Keep training and inference aligned on image size (`256 × 256`), RGB channel order, and `[0, 1]` scaling. Avoid double-scaling if a `Rescaling` layer is already embedded inside `best_model.keras`.
2. **Model Checkpoint:** Trained CNN weights and architecture are stored in `best_model.keras` and loaded via `tf.keras.models.load_model()`.
3. **Error & Confidence Analysis:** Inspect `raw_score` alongside image previews to catch high-confidence misclassifications, borderline probabilities (`~0.45–0.55`), compressed web images (such as `.webp`), or challenging poses and backgrounds.
4. **Next Iteration Ideas:** Add/tune data augmentation, `BatchNormalization` / `Dropout`, transfer learning backbones (e.g., MobileNetV2), and Grad-CAM visualizations to examine spatial activations.

## Project Structure
```text
cat-vs-dog-cnn/
├── best_model.keras      # Saved TensorFlow/Keras CNN model
├── app.py                # Loads best_model.keras and serves / and /predict
├── requirements.txt      # Python dependencies
└── templates/
    └── index.html        # Browser UI for image preview and predictions
