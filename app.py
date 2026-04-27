import base64
import json
import os
import threading
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, flash, render_template, request
from sklearn.neighbors import NearestNeighbors


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "model.h5"
EMBEDDINGS_PATH = BASE_DIR / "embeddings" / "embeddings.npy"
LABELS_PATH = BASE_DIR / "embeddings" / "labels.npy"
PATHS_PATH = BASE_DIR / "embeddings" / "paths.npy"
KNOWLEDGE_BASE_PATH = BASE_DIR / "knowledge_base.json"
DATASET_DIR = BASE_DIR / "dataset"

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
LABEL_ALIASES = {
    "Seborrheic_Keratoses": "Keratosis",
    "Seborrheic Keratoses": "Keratosis",
}

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY", "dev-secret-key")
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024


embeddings = np.load(EMBEDDINGS_PATH, allow_pickle=True)
labels = np.load(LABELS_PATH, allow_pickle=True)
paths = np.load(PATHS_PATH, allow_pickle=True)

with KNOWLEDGE_BASE_PATH.open("r", encoding="utf-8") as kb_file:
    knowledge_base = json.load(kb_file)

neighbor_count = min(3, len(embeddings))
index = NearestNeighbors(n_neighbors=neighbor_count, metric="euclidean")
index.fit(embeddings)

feature_model = None
model_lock = threading.Lock()


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess(image):
    resized = cv2.resize(image, (224, 224))
    return resized.astype("float32") / 255.0


def fix_image_path(image_path):
    normalized = str(image_path).replace("/content/drive/MyDrive/", "")
    normalized = normalized.replace("/content/", "").replace("\\", "/")
    if normalized.startswith("dataset/"):
        normalized = normalized[len("dataset/"):]
    return normalized.replace("/", os.sep)


def pretty_label(label):
    return str(label).replace("_", " ").strip().title()


def resolve_condition_name(raw_label):
    label_text = str(raw_label).strip()
    if label_text in knowledge_base:
        return label_text

    pretty_text = pretty_label(label_text)
    if pretty_text in knowledge_base:
        return pretty_text

    return LABEL_ALIASES.get(label_text) or LABEL_ALIASES.get(pretty_text) or pretty_text


def image_to_data_url(image_rgb):
    success, buffer = cv2.imencode(".jpg", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    if not success:
        return None
    encoded = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def get_feature_model():
    global feature_model

    if feature_model is None:
        with model_lock:
            if feature_model is None:
                from tensorflow.keras.models import Model, load_model

                loaded_model = load_model(MODEL_PATH)
                feature_model = Model(
                    inputs=loaded_model.input,
                    outputs=loaded_model.layers[-2].output,
                )

    return feature_model


def file_to_data_url(image_path):
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        return None
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return image_to_data_url(image_rgb)


def analyze_image(image_bgr):
    model = get_feature_model()
    image_batch = np.expand_dims(preprocess(image_bgr), axis=0)
    query_vector = model.predict(image_batch, verbose=0).reshape(1, -1)

    _, indices = index.kneighbors(query_vector)
    retrieved_labels = [labels[i] for i in indices[0]]
    winning_label = Counter(retrieved_labels).most_common(1)[0][0]
    condition_name = resolve_condition_name(winning_label)

    similar_images = []
    for idx in indices[0]:
        relative_path = fix_image_path(paths[idx])
        full_path = DATASET_DIR / relative_path
        similar_images.append(
            {
                "label": pretty_label(labels[idx]),
                "exists": full_path.exists(),
                "url": file_to_data_url(full_path) if full_path.exists() else None,
            }
        )

    uploaded_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    info = knowledge_base.get(condition_name, {})
    return {
        "uploaded_image_url": image_to_data_url(uploaded_rgb),
        "prediction": condition_name,
        "prediction_display": pretty_label(condition_name),
        "similar_images": similar_images,
        "info": {
            "description": info.get("description", "No description available."),
            "symptoms": info.get("symptoms", []),
            "causes": info.get("causes", []),
            "guidance": info.get("guidance", []),
            "advice": info.get("advice", []),
        },
        "has_info": condition_name in knowledge_base,
    }


@app.route("/", methods=["GET", "POST"])
def home():
    result = None

    if request.method == "POST":
        uploaded_file = request.files.get("image")

        if uploaded_file is None or uploaded_file.filename == "":
            flash("Please upload a JPG or PNG image first.", "error")
        elif not allowed_file(uploaded_file.filename):
            flash("Only JPG, JPEG, and PNG files are supported.", "error")
        else:
            file_bytes = np.frombuffer(uploaded_file.read(), dtype=np.uint8)
            image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            if image_bgr is None:
                flash("The uploaded file could not be read as an image.", "error")
            else:
                result = analyze_image(image_bgr)

    return render_template("index.html", result=result)
if __name__ == "__main__":
    host = os.environ.get("HOST") or os.environ.get("FLASK_HOST", "0.0.0.0")
    port = int(os.environ.get("PORT") or os.environ.get("FLASK_PORT", "5000"))
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host=host, port=port, debug=debug_mode)
