import os
import numpy as np
import cv2
from tensorflow.keras.models import load_model, Model

# Load model
model = load_model("model/model.h5")

feature_model = Model(
    inputs=model.input,
    outputs=model.layers[-2].output
)

DATASET_DIR = "dataset"

embeddings = []
labels = []
paths = []

def preprocess(img):
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    return img

# Loop through dataset
for root, dirs, files in os.walk(DATASET_DIR):
    for file in files:
        if file.endswith((".jpg", ".png", ".jpeg")):

            full_path = os.path.join(root, file)
            img = cv2.imread(full_path)

            if img is None:
                continue

            img_p = preprocess(img)
            img_p = np.expand_dims(img_p, axis=0)

            vec = feature_model.predict(img_p)
            vec = vec.flatten()

            embeddings.append(vec)
            labels.append(os.path.basename(root))
            paths.append(os.path.relpath(full_path, DATASET_DIR))

# Save
np.save("embeddings/embeddings.npy", np.array(embeddings))
np.save("embeddings/labels.npy", np.array(labels))
np.save("embeddings/paths.npy", np.array(paths))

print("✅ Embeddings generated successfully!")