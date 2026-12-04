# Deployment Guide (Vercel + Render)

## 1. Backend Deployment (Render)

1. Ensure your trained artifacts exist in `saved_models/` (`cnn_urbansound8k.keras`, `class_mapping.json`, `model_metadata.json`) and evaluation outputs exist in `evaluation_results/` before deploying, or mount persistent storage.
2. Push your repository to GitHub.
3. In Render, create a new **Web Service** from the repository (Render will detect `render.yaml`), or configure manually:
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn backend.app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120`
   - Note: Use `--workers 1 --threads 4` so TensorFlow loads the CNN model once into RAM rather than duplicating memory per worker.
4. Set environment variables in Render:
   - `CORS_ORIGINS=https://<your-frontend-domain>.vercel.app`
   - `ALERT_HIGH_THRESHOLD=0.65`
   - `ALERT_MEDIUM_THRESHOLD=0.60`
   - `ALERT_LOW_THRESHOLD=0.55`
   - `ALERT_TEMPORAL_CONFIRMATIONS=2`

## 2. Frontend Deployment (Vercel)

1. In Vercel, import the same GitHub repository and set **Root Directory** to `frontend`.
2. Framework preset: **Vite** (`npm run build`, output directory `dist`).
3. Add Environment Variable:
   - `VITE_API_BASE_URL=https://<your-render-service>.onrender.com`
4. Deploy. `frontend/vercel.json` handles SPA routing rewrites.

## 3. Hosting, HTTPS, and Microphone Limitations

- **HTTPS Requirement for Microphone**: Browsers only expose `navigator.mediaDevices.getUserMedia()` on secure origins (`https://...` or `http://localhost`). Vercel automatically serves HTTPS in production; locally use `http://localhost:5173`.
- **Render Free Tier Cold Starts & RAM**: Render's free tier (512 MB RAM) may experience tight memory headroom with TensorFlow + Librosa and sleeps after inactivity, causing a 30–50s cold start on the first API call. Using a single Gunicorn worker (`--workers 1`) or upgrading to a 1–2 GB RAM plan is recommended for smooth live streaming.
- **Ephemeral Disk on Render**: Render's free tier resets SQLite files across deploys/restarts unless a persistent disk is attached (`DATABASE_PATH=/var/data/smart_city_audio.db`).
