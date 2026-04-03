import os
import cv2
from mtcnn import MTCNN

INPUT_DIR = "dataset"
OUTPUT_DIR = "dataset_faces"

detector = MTCNN()

os.makedirs(OUTPUT_DIR, exist_ok=True)

for category in ["real", "fake"]:
    input_path = os.path.join(INPUT_DIR, category)
    output_path = os.path.join(OUTPUT_DIR, category)

    os.makedirs(output_path, exist_ok=True)

    print(f"\n Processing category: {category}")

    count = 0
    skipped = 0

    for img_name in os.listdir(input_path):
        try:
            save_path = os.path.join(output_path, img_name)

            # Skip already processed images
            if os.path.exists(save_path):
                skipped += 1
                continue

            img_path = os.path.join(input_path, img_name)
            img = cv2.imread(img_path)

            if img is None:
                continue

            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            faces = detector.detect_faces(rgb_img)

            if len(faces) > 0:
                x, y, w, h = faces[0]['box']

                # Ensure valid coordinates
                x, y = max(0, x), max(0, y)
                face = img[y:y+h, x:x+w]

                if face.size == 0:
                    continue

                face = cv2.resize(face, (128, 128))
                cv2.imwrite(save_path, face)

            count += 1

            # Progress update
            if count % 500 == 0:
                print(f"Processed {count} new images... | Skipped: {skipped}")

        except Exception as e:
            continue

    print(f" Finished {category} | New: {count}, Skipped: {skipped}")

print("\n Full face extraction completed!")