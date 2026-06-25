# ANPR API Backend

This is the FastAPI backend serving the ANPR pipeline. It loads YOLO weights to locate license plates, uses DeepSORT for frame-by-frame tracking, RapidOCR for parsing plate details, and custom similarity algorithms to merge fragmented tracks.

## Features
- **FastAPI Core**: REST endpoints for single-frame processing, stream processing, session finalization, and video uploads.
- **DeepSORT Tracking**: Integrates `deep-sort-realtime` for robust Kalman filter box tracking and MobileNet visual descriptors.
- **Levenshtein String Merge**: Automatically merges tracks matching the same plate number to prevent track fragmentation.
- **15-Minute Data Sweeper**: Background thread running every 5 minutes to delete output files and prune JSON records older than 15 minutes.
- **Modern Packaging**: Utilizes `pyproject.toml` dependencies manageable with **Astral `uv`**.

---

## FastAPI Endpoints

1. **`GET /health`** / **`GET /`**:
   - Diagnostic status endpoint. Returns loaded weights path.
2. **`POST /process-frame`**:
   - Input: Base64 JPEG frame.
   - Output: Direct annotated JPEG file.
3. **`POST /process-realtime-frame`**:
   - Input: Base64 JPEG frame, user `session_id`, and `finalize` flag.
   - Output: Direct annotated JPEG file (or compiled AVI video file download if `finalize` is `True`).
4. **`POST /finalize`**:
   - Input: `session_id`.
   - Output: Compiles all frames, shuts down session tracking writers, and returns the final annotated AVI video file.
5. **`POST /process-video`**:
   - Input: Uploaded video file (multipart form data).
   - Output: Annotated AVI video file download.
6. **`POST /stop-server`**:
   - Triggers graceful process termination.

---

## Setup & Running with `uv`

1. Sync dependencies:
   ```bash
   uv pip install .
   ```
2. Set Environment variables in `.env`:
   ```env
   CORS_ORIGINS=http://localhost:5173
   ```
3. Run the development server:
   ```bash
   uv run uvicorn app:app --host 0.0.0.0 --port 8000 --reload
   ```

---

## Docker Deployment
Build and run the container:
```bash
docker build -t anpr-backend .
docker run -p 8000:8000 --env-file .env -v $(pwd)/output:/app/output anpr-backend
```
