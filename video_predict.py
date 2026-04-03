import cv2
import numpy as np
from tensorflow.keras.models import load_model

MODEL_PATH = "model/deepfake_model_final.h5"
IMG_SIZE = 128

model = load_model(MODEL_PATH)

def predict_frame(frame):
    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.reshape(img, (1, IMG_SIZE, IMG_SIZE, 3))

    pred = model.predict(img, verbose=0)[0][0]
    return pred

def predict_video(video_path):
    cap = cv2.VideoCapture(video_path)

    real_count = 0
    fake_count = 0
    total_frames = 0

    frame_skip = 10  # process every 10th frame

    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % frame_skip == 0:
            pred = predict_frame(frame)

            if pred > 0.5:
                real_count += 1
            else:
                fake_count += 1

            total_frames += 1

        frame_id += 1

    cap.release()

    print("\nRESULT:")
    print(f"Real frames: {real_count}")
    print(f"Fake frames: {fake_count}")

    if real_count > fake_count:
        print("FINAL: REAL VIDEO")
    else:
        print("FINAL: FAKE VIDEO")

# TEST
predict_video("test_video.mp4")import cv2
import numpy as np
from tensorflow.keras.models import load_model

MODEL_PATH = "model/deepfake_model_final.h5"
IMG_SIZE = 128

model = load_model(MODEL_PATH)

def predict_frame(frame):
    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.reshape(img, (1, IMG_SIZE, IMG_SIZE, 3))

    pred = model.predict(img, verbose=0)[0][0]
    return pred

def predict_video(video_path):
    cap = cv2.VideoCapture(video_path)

    real_count = 0
    fake_count = 0
    total_frames = 0

    frame_skip = 10  # process every 10th frame

    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % frame_skip == 0:
            pred = predict_frame(frame)

            if pred > 0.5:
                real_count += 1
            else:
                fake_count += 1

            total_frames += 1

        frame_id += 1

    cap.release()

    print("\n📊 RESULT:")
    print(f"Real frames: {real_count}")
    print(f"Fake frames: {fake_count}")

    if real_count > fake_count:
        print(" FINAL: REAL VIDEO")
    else:
        print(" FINAL: FAKE VIDEO")

# TEST
predict_video("test_video.mp4")