from flask import Flask, render_template, request
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os

app = Flask(__name__)

MODEL_PATH = "model/deepfake_model_final.h5"
IMG_SIZE = 128

# Load model
model = load_model(MODEL_PATH)

# Ensure static folder exists
os.makedirs("static", exist_ok=True)

# Allowed formats
ALLOWED_IMAGE = {"jpg", "jpeg", "png", "webp"}
ALLOWED_VIDEO = {"mp4", "avi", "mov"}

def allowed_file(filename):
    return "." in filename

# ---------------- IMAGE PREDICTION ----------------
def predict_image(img_path):
    img = cv2.imread(img_path)

    if img is None:
        return "Error loading image"

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.reshape(img, (1, IMG_SIZE, IMG_SIZE, 3))

    pred = model.predict(img, verbose=0)[0][0]
    print("Image prediction:", pred)

    if pred > 0.85:   # tuned threshold
        return f"REAL — Confidence: {pred*100:.1f}%"
    else:
        return f"FAKE — Confidence: {(1-pred)*100:.1f}%"

# ---------------- VIDEO PREDICTION ----------------
def predict_video(video_path):
    cap = cv2.VideoCapture(video_path)

    real_count = 0
    fake_count = 0
    frame_count = 0

    frame_skip = 10  # speed vs accuracy

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_skip == 0:
            img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
            img = img / 255.0
            img = np.reshape(img, (1, IMG_SIZE, IMG_SIZE, 3))

            pred = model.predict(img, verbose=0)[0][0]

            if pred > 0.85:
                real_count += 1
            else:
                fake_count += 1

        frame_count += 1

    cap.release()

    print("Video result:", real_count, fake_count)

    if real_count > fake_count:
        return f"REAL VIDEO ({real_count} vs {fake_count})"
    else:
        return f" FAKE VIDEO ({real_count} vs {fake_count})"

# ---------------- ROUTE ----------------
@app.route("/", methods=["GET", "POST"])
def index():
    result = None

    if request.method == "POST":
        try:
            if "file" not in request.files:
                return "No file uploaded"

            file = request.files["file"]

            if file.filename == "":
                return "No file selected"

            filename = file.filename.lower()
            filepath = os.path.join("static", filename)

            file.save(filepath)
            print("Saved:", filepath)

            # Check type
            ext = filename.split(".")[-1]

            if ext in ALLOWED_IMAGE:
                result = predict_image(filepath)

            elif ext in ALLOWED_VIDEO:
                result = predict_video(filepath)

            else:
                return "Unsupported file type"

        except Exception as e:
            print("ERROR:", e)
            return f"Error: {str(e)}"

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)