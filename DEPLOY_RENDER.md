# Deploy on Render

This project is prepared for deployment on Render as a Flask web service.

## Before you deploy

- The app includes local assets that must be pushed with the repo:
  - `model/model.h5`
  - `embeddings/embeddings.npy`
  - `embeddings/labels.npy`
  - `embeddings/paths.npy`
  - `knowledge_base.json`
  - `dataset/`
- The dataset is part of the live app because retrieved images are displayed from it.

## Quick steps

1. Put this project in a GitHub repository.
2. Push all files, including the `model`, `embeddings`, and `dataset` folders.
3. Sign in to Render.
4. Create a new Web Service from the GitHub repo.
5. Render can detect `render.yaml` automatically. If you enter settings manually, use:
   - Build command: `pip install -r requirements.txt`
   - Start command: `gunicorn --bind 0.0.0.0:$PORT app:app`
6. Wait for the build and deploy to finish.
7. Open the generated `onrender.com` URL.

## Important notes

- Render's docs say web services must bind to `0.0.0.0` and the platform provides the port through `$PORT`.
- Render's docs also note that the default filesystem is ephemeral. This app is fine because it reads bundled files and does not depend on saving permanent uploads.
- If deployment fails because of memory or build limits, the first thing to check is the combined size of the TensorFlow dependency and dataset.

## Reference docs

- Render Flask quickstart: https://render.com/docs/deploy-flask
- Render Python version config: https://render.com/docs/python-version
- Render deploy behavior: https://render.com/docs/deploys
