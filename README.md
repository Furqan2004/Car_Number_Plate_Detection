# Automatic Number Plate Recognition (ANPR) Control Panel

This project is a complete Automatic Number Plate Recognition (ANPR) system. It detects car license plates, tracks vehicles across frames using DeepSORT, reads text from plate crops using RapidOCR, corrects OCR misreads via string-similarity merging, and provides a real-time responsive web interface.

---

## 1. What Data is Recorded in the JSON Session File
When a video session is finalized, a structured JSON summary is saved to `backend/output/{session_id}_records.json` representing each vehicle track session.

Each record inside the JSON contains:
- `track_id`: Unique integer session ID assigned to the vehicle plate.
- `best_plate_number` / `best_tier1_text`: The corrected, most accurate license plate reading. This is decided by finding the longest text read during the track, counting occurrences, and choosing the most frequent string (with tie-breaking by OCR confidence score).
- `best_tier2_text`: Year / City classification text (if detected).
- `best_tier3_text`: Fine print details (if detected).
- `first_frame`: The frame index where the plate was first detected.
- `last_frame`: The frame index where the plate was last seen.
- `total_detections`: Total number of frames the plate was detected.
- `last_updated`: Timestamp of the latest detection update (used by the 15-minute data retention cleanup).
- `history`: A chronological list of frame-by-frame detections, each including:
  - `frame_idx`: Index of the frame.
  - `bbox`: Bounding box array `[x1, y1, x2, y2]`.
  - `confidence`: YOLO detector confidence score.
  - `raw_text`: All OCR text joined together.
  - `tier1_text` / `tier2_text` / `tier3_text`: Separated tier texts.
  - `ocr_success`: Boolean indicating if OCR succeeded in this frame.

---

## 2. Environment Variables (.env)
The project uses `.env` files to configure URLs and CORS policies.

### Backend Config (`backend/.env`)
Create a file named `.env` in the `backend/` directory:
```env
# URL of your React frontend app to authorize requests (or "*" to allow any client)
CORS_ORIGINS=http://localhost:5173
```

### Frontend Config (`frontend/.env`)
Create a file named `.env` in the `frontend/` directory:
```env
# URL of your FastAPI backend service
VITE_API_URL=http://localhost:8000
```

---

## 3. Data Retention Policy (15-Minute Flash)
The backend runs a background daemon thread that checks every 5 minutes and automatically deletes:
1. Files in `backend/output/` that have not been modified or accessed for more than 15 minutes.
2. Individual plate session records inside any output JSON files where the `last_updated` timestamp is older than 15 minutes.

---

## 4. How to Launch and Run the Project

### A. Run Backend (Using `uv`)
We use **Astral `uv`** to manage packages quickly.

1. Navigate to the backend directory:
   ```bash
   cd backend
   ```
2. Create virtual environment and sync dependencies:
   ```bash
   # Create a virtual environment (.venv)
   uv venv
   # Sync dependencies defined in pyproject.toml
   uv pip install .
   ```
3. Start the FastAPI server:
   ```bash
   uv run uvicorn app:app --host 0.0.0.0 --port 8000 --reload
   ```

### B. Run Frontend (Using `npm`)
1. Navigate to the frontend directory:
   ```bash
   cd frontend
   ```
2. Start the Vite React development server:
   ```bash
   npm run dev
   ```
3. Open the application in your browser at `http://localhost:5173`.

---

## 5. Docker Containers (Optional)

### Run Backend Container
```bash
cd backend
docker build -t anpr-backend .
docker run -p 8000:8000 anpr-backend
```

### Run Frontend Container
```bash
cd frontend
docker build -t anpr-frontend .
docker run -p 80:80 anpr-frontend
```
