"""
app.py
------
FastAPI backend for ANPR.
Placed in the backend root directory for ease of execution.
Includes 15-minute data retention cleanup policy for files and JSON records.
"""

import os
import sys

# Monkey patch torch.load to default weights_only to False to resolve PyTorch 2.6+ unpickling issues with Ultralytics YOLO
try:
    import torch
    _original_torch_load = torch.load
    def _patched_torch_load(*args, **kwargs):
        if 'weights_only' not in kwargs:
            kwargs['weights_only'] = False
        return _original_torch_load(*args, **kwargs)
    torch.load = _patched_torch_load
    print("[FASTAPI] Patched torch.load to default weights_only=False")
except ImportError:
    pass

import time
import base64
import json
import shutil
import threading
from pathlib import Path
from typing import Optional, Dict

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, BackgroundTasks, UploadFile, File, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel

# Ensure backend/src directory is in the Python path
backend_root = Path(__file__).parent
sys.path.append(str(backend_root / "src"))

from detector import PlateDetector, PlateDetection
from ocr import PlateOCR
from visualizer import PlateVisualizer
from tracker import PlateTracker, clean_plate_text

# Initialize FastAPI App
app = FastAPI(title="ANPR Pipeline API", version="1.0.0")

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Configuration
config_path = backend_root / "config.json"
cfg = {}

if config_path.exists():
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception as e:
        print(f"[WARN] Error loading config.json: {e}")

# Resolve weight path relative to backend root directory
yolo_cfg = cfg.get("yolo", {})
weights_rel = yolo_cfg.get("model_path", "weights/license_plate_detector.pt")
weights_abs = str(backend_root / weights_rel)

print(f"[FASTAPI] Loading weights from: {weights_abs}")
cfg.setdefault("yolo", {})["model_path"] = weights_abs

# Determine CPU/GPU device dynamically (Remove config hardcoding as requested)
import torch
is_cuda = torch.cuda.is_available()
device = "cuda" if is_cuda else "cpu"
print(f"[FASTAPI] Auto-selected device: {device} (CUDA Available: {is_cuda})")

if is_cuda:
    try:
        import torch.backends.cudnn as cudnn
        cudnn.benchmark = True
        print("[FASTAPI] Enabled torch.backends.cudnn.benchmark = True for optimal CUDA efficiency")
    except Exception as e:
        print(f"[FASTAPI] Could not set cudnn.benchmark: {e}")

# Initialize Models
detector = PlateDetector(
    model_path=weights_abs,
    confidence=yolo_cfg.get("confidence", 0.45),
    iou=yolo_cfg.get("iou_threshold", 0.5),
    device=device,
    classes=yolo_cfg.get("classes"),
    imgsz=yolo_cfg.get("imgsz", 640),
)

ocr = PlateOCR(
    tier1_min_pct=cfg.get("ocr", {}).get("tier1_min_pct", 80.0),
    tier2_min_pct=cfg.get("ocr", {}).get("tier2_min_pct", 50.0),
    resize_min_dim=cfg.get("ocr", {}).get("resize_min_dim", 1200),
    resize_max_dim=cfg.get("ocr", {}).get("resize_max_dim", 4000),
    use_cuda=is_cuda,
)

visualizer = PlateVisualizer(cfg.get("visualization", {}))

# In-memory dictionary to store real-time tracking sessions
sessions: Dict[str, dict] = {}
SESSION_TIMEOUT_SECONDS = cfg.get("retention", {}).get("session_timeout_seconds", 300)


# ────────────────────────────────────────────────────────────────────────────
#  Schemas
# ────────────────────────────────────────────────────────────────────────────

class SingleFrameRequest(BaseModel):
    image_base64: str


class RealtimeFrameRequest(BaseModel):
    image_base64: str
    session_id: str
    finalize: bool = False


class RealtimeBatchRequest(BaseModel):
    images_base64: list[str]
    session_id: str
    finalize: bool = False


class FinalizeRequest(BaseModel):
    session_id: str


# ────────────────────────────────────────────────────────────────────────────
#  Helpers
# ────────────────────────────────────────────────────────────────────────────

def decode_base64_image(base64_str: str) -> np.ndarray:
    """Decode a base64 string to a BGR OpenCV image."""
    try:
        if "," in base64_str:
            base64_str = base64_str.split(",")[1]
        img_data = base64.b64decode(base64_str)
        nparr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Decoded image is None")
        return img
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image data: {str(e)}")


def save_session_data(tracker: PlateTracker, session_id: str) -> list[dict]:
    """Compile final session log and write to backend/output/{session_id}_records.json."""
    output_dir = backend_root / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{session_id}_records.json"

    sessions_data = []
    for track_id, track in sorted(tracker.tracks.items()):
        best_tier1 = track.get_best_text("tier1_text")
        best_tier2 = track.get_best_text("tier2_text")
        best_tier3 = track.get_best_text("tier3_text")

        sessions_data.append({
            "track_id": track_id,
            "best_plate_number": best_tier1,
            "best_tier1_text": best_tier1,
            "best_tier2_text": best_tier2,
            "best_tier3_text": best_tier3,
            "first_frame": track.first_frame,
            "last_frame": track.last_seen_frame,
            "total_detections": len(track.detections_history),
            "last_updated": time.time(),  # 15m retention tracking timestamp
            "history": track.detections_history
        })

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(sessions_data, f, indent=2, ensure_ascii=False)

    # Append to the global records.json file if configured
    try:
        json_file_rel = cfg.get("output", {}).get("json_file", "output/records.json")
        json_file_abs = str(backend_root / json_file_rel)
        save_json(sessions_data, json_file_abs)
    except Exception as e:
        print(f"[FASTAPI] Error appending to global records.json: {e}")

    print(f"[FASTAPI] Finalized session {session_id}. Saved records to {json_path}")
    return sessions_data


def remove_file(path: str):
    """Safely delete a file from disk."""
    try:
        if os.path.exists(path):
            os.remove(path)
            print(f"[FASTAPI] Cleaned up temporary file: {path}")
    except Exception as e:
        print(f"[FASTAPI] Error removing temp file: {e}")


def cleanup_inactive_sessions():
    """Scan and remove tracking sessions that have been idle for too long."""
    now = time.time()
    retention_cfg = cfg.get("retention", {})
    session_timeout = retention_cfg.get("session_timeout_seconds", 300)
    for sid in list(sessions.keys()):
        sess = sessions[sid]
        if now - sess["last_active"] > session_timeout:
            print(f"[FASTAPI] Cleaning up inactive session: {sid}")
            try:
                if sess["video_writer"] is not None:
                    sess["video_writer"].release()
                save_session_data(sess["tracker"], sid)
                if sess["video_path"] and os.path.exists(sess["video_path"]):
                    os.remove(sess["video_path"])
            except Exception as e:
                print(f"[FASTAPI] Error autosaving session {sid}: {e}")
            del sessions[sid]


def resolve_best_texts(detections: list, ocr_results: list[dict], tracker: PlateTracker) -> list[dict]:
    """Override current OCR texts with the best resolved text from tracker history."""
    resolved_ocr_results = []
    for det, ocr_res in zip(detections, ocr_results):
        if det.track_id is None:
            resolved_ocr_results.append(ocr_res)
            continue
            
        best_t1 = tracker.get_best_text(det.track_id, "tier1_text")
        best_t2 = tracker.get_best_text(det.track_id, "tier2_text")
        best_t3 = tracker.get_best_text(det.track_id, "tier3_text")
        
        new_ocr = ocr_res.copy()
        new_tiers = {}
        if best_t1:
            new_tiers[1] = [{"text": best_t1, "score": 1.0}]
        if best_t2:
            new_tiers[2] = [{"text": best_t2, "score": 1.0}]
        if best_t3:
            new_tiers[3] = [{"text": best_t3, "score": 1.0}]
            
        new_ocr["tiers"] = new_tiers
        new_ocr["success"] = bool(best_t1 or best_t2 or best_t3)
        resolved_ocr_results.append(new_ocr)
    return resolved_ocr_results


# ────────────────────────────────────────────────────────────────────────────
#  15-Minute Data Retention Cleanup Thread
# ────────────────────────────────────────────────────────────────────────────

def perform_retention_cleanup():
    """Scans output/ directory and purges files & JSON records older than configured age."""
    now = time.time()
    retention_cfg = cfg.get("retention", {})
    retention_period = retention_cfg.get("file_max_age_seconds", 900)
    
    output_dir = backend_root / "output"
    if not output_dir.exists():
        return
        
    print(f"[CLEANUP-DAEMON] Running data retention sweep (Max age: {retention_period}s)...")
    
    # 1. Clean output files older than retention period
    for item in output_dir.iterdir():
        if item.is_file():
            mtime = item.stat().st_mtime
            if now - mtime > retention_period:
                try:
                    item.unlink()
                    print(f"[CLEANUP-DAEMON] Deleted expired output file: {item.name}")
                except Exception as e:
                    print(f"[CLEANUP-DAEMON] Error deleting {item.name}: {e}")
                    
    # 2. Clean JSON records inside records.json older than retention period
    records_path = output_dir / "records.json"
    if records_path.exists():
        try:
            with open(records_path, "r", encoding="utf-8") as f:
                records = json.load(f)
                
            if isinstance(records, list):
                original_len = len(records)
                filtered_records = []
                for rec in records:
                    last_upd = rec.get("last_updated")
                    if last_upd is None:
                        last_upd = now
                    if now - last_upd <= retention_period:
                        filtered_records.append(rec)
                        
                if len(filtered_records) < original_len:
                    with open(records_path, "w", encoding="utf-8") as f:
                        json.dump(filtered_records, f, indent=2, ensure_ascii=False)
                    print(f"[CLEANUP-DAEMON] Pruned {original_len - len(filtered_records)} expired records from records.json")
        except Exception as e:
            print(f"[CLEANUP-DAEMON] Error pruning records.json: {e}")


def start_retention_cleanup_thread():
    """Starts the background retention thread daemon."""
    def run_cleanup():
        # Delay start to avoid overlapping with model loads
        time.sleep(10)
        while True:
            try:
                perform_retention_cleanup()
            except Exception as e:
                print(f"[CLEANUP-DAEMON] Error inside cleanup thread: {e}")
            
            # Sleep dynamically based on config setting
            retention_cfg = cfg.get("retention", {})
            interval = retention_cfg.get("cleanup_interval_seconds", 300)
            time.sleep(interval)

    t = threading.Thread(target=run_cleanup, daemon=True)
    t.start()


@app.on_event("startup")
def on_startup():
    """FastAPI startup lifecycle hook."""
    start_retention_cleanup_thread()


# ────────────────────────────────────────────────────────────────────────────
#  Endpoints
# ────────────────────────────────────────────────────────────────────────────

@app.get("/health")
@app.get("/")
def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": time.time(),
        "loaded_weights": weights_abs
    }


@app.post("/process-frame")
def process_single_frame(request: SingleFrameRequest):
    """Receive a base64 image, run pipeline, and return the processed JPEG image directly."""
    frame = decode_base64_image(request.image_base64)
    
    # Process detection
    detections = detector.detect(frame, use_tracker=False)
    
    ocr_results = []
    for det in detections:
        ocr_res = ocr.read_plate(det.crop_bgr)
        ocr_results.append(ocr_res)

    annotated = visualizer.draw_frame(frame, detections, ocr_results)
    
    # Encode and return binary image
    _, buffer = cv2.imencode(".jpg", annotated)
    return Response(content=buffer.tobytes(), media_type="image/jpeg")


@app.post("/process-realtime-frame")
def process_realtime_frame(request: RealtimeFrameRequest, background_tasks: BackgroundTasks):
    """
    Process stream frames under session IDs.
    Returns JPEG frame during stream, or compiled AVI video file when finalized.
    """
    background_tasks.add_task(cleanup_inactive_sessions)

    sid = request.session_id
    if sid not in sessions:
        sessions[sid] = {
            "tracker": PlateTracker(max_age=100),
            "frame_idx": 0,
            "last_active": time.time(),
            "video_writer": None,
            "video_path": None,
            "last_detections": [],
            "last_ocr_results": [],
            "last_processed_idx": -1
        }

    sess = sessions[sid]
    sess["last_active"] = time.time()
    frame_idx = sess["frame_idx"]
    tracker = sess["tracker"]

    frame = decode_base64_image(request.image_base64)
    fh, fw = frame.shape[:2]

    # Initialize video writer on the first frame of this session
    if sess["video_writer"] is None:
        output_dir = backend_root / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        sess["video_path"] = str(output_dir / f"{sid}_processed.avi")
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        sess["video_writer"] = cv2.VideoWriter(sess["video_path"], fourcc, 15.0, (fw, fh))

    # Frame rate skip control for live stream (default to 15.0 FPS)
    fps_orig = 15.0
    fps_to_process = cfg.get("fps_to_process") or cfg.get("source", {}).get("fps_to_process")
    if fps_to_process is not None:
        frame_interval = max(1, int(round(fps_orig / fps_to_process)))
    else:
        frame_interval = 1

    should_process = (frame_idx % frame_interval == 0)

    # Lazy-init keys if not present
    sess.setdefault("last_detections", [])
    sess.setdefault("last_ocr_results", [])
    sess.setdefault("last_processed_idx", -1)

    if should_process:
        # Detect & track (DeepSORT)
        detections = detector.detect(frame, use_tracker=False)
        detections = tracker.update(detections, frame_idx, frame)

        ocr_results = []
        for det in detections:
            ocr_res = ocr.read_plate(det.crop_bgr)
            ocr_results.append(ocr_res)
            tracker.add_ocr_result(det.track_id, frame_idx, ocr_res)

        sess["last_detections"] = detections
        sess["last_ocr_results"] = ocr_results
        sess["last_processed_idx"] = frame_idx
    else:
        # Carry forward tracks for skipped frame to maintain session tracking continuity
        if sess["last_processed_idx"] != -1:
            tracker.duplicate_last_frame(sess["last_processed_idx"], frame_idx)

        # Carry forward previous detections & OCR outputs
        detections = sess["last_detections"]
        ocr_results = sess["last_ocr_results"]

    # Overwrite frame texts with the session's overall best text
    resolved_ocr_results = resolve_best_texts(detections, ocr_results, tracker)
    annotated = visualizer.draw_frame(frame, detections, resolved_ocr_results)

    # Write frame to session video (forces all frames to write so none are missed)
    sess["video_writer"].write(annotated)
    sess["frame_idx"] += 1

    # Check if finalization is requested in this frame request
    if request.finalize:
        if sess["video_writer"] is not None:
            sess["video_writer"].release()
        
        save_session_data(tracker, sid)
        video_path = sess["video_path"]
        
        # Delete from active sessions
        del sessions[sid]
        
        # We do NOT delete the video path here to avoid premature transmission failures.
        # It is instead handled safely by the 15-minute background retention cleanup thread.
        return FileResponse(
            path=video_path,
            media_type="video/x-msvideo",
            filename=f"{sid}_processed.avi"
        )

    # Encode and return binary image for realtime stream display
    _, buffer = cv2.imencode(".jpg", annotated)
    return Response(content=buffer.tobytes(), media_type="image/jpeg")


@app.post("/process-realtime-batch")
def process_realtime_batch(request: RealtimeBatchRequest, background_tasks: BackgroundTasks):
    """
    Process a batch of stream frames under session IDs.
    Returns the last processed JPEG frame during stream, or compiled AVI video file when finalized.
    """
    background_tasks.add_task(cleanup_inactive_sessions)

    sid = request.session_id
    if sid not in sessions:
        sessions[sid] = {
            "tracker": PlateTracker(max_age=100),
            "frame_idx": 0,
            "last_active": time.time(),
            "video_writer": None,
            "video_path": None,
            "last_detections": [],
            "last_ocr_results": [],
            "last_processed_idx": -1
        }

    sess = sessions[sid]
    sess["last_active"] = time.time()
    tracker = sess["tracker"]

    # Frame rate skip control for live stream (default to 15.0 FPS)
    fps_orig = 15.0
    fps_to_process = cfg.get("fps_to_process") or cfg.get("source", {}).get("fps_to_process")
    if fps_to_process is not None:
        frame_interval = max(1, int(round(fps_orig / fps_to_process)))
    else:
        frame_interval = 1

    last_annotated_bytes = None

    for img_b64 in request.images_base64:
        frame = decode_base64_image(img_b64)
        fh, fw = frame.shape[:2]

        # Initialize video writer on the first frame of this session
        if sess["video_writer"] is None:
            output_dir = backend_root / "output"
            output_dir.mkdir(parents=True, exist_ok=True)
            sess["video_path"] = str(output_dir / f"{sid}_processed.avi")
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            sess["video_writer"] = cv2.VideoWriter(sess["video_path"], fourcc, 15.0, (fw, fh))

        frame_idx = sess["frame_idx"]
        should_process = (frame_idx % frame_interval == 0)

        # Lazy-init keys if not present
        sess.setdefault("last_detections", [])
        sess.setdefault("last_ocr_results", [])
        sess.setdefault("last_processed_idx", -1)

        if should_process:
            # Detect & track (DeepSORT)
            detections = detector.detect(frame, use_tracker=False)
            detections = tracker.update(detections, frame_idx, frame)

            ocr_results = []
            for det in detections:
                ocr_res = ocr.read_plate(det.crop_bgr)
                ocr_results.append(ocr_res)
                tracker.add_ocr_result(det.track_id, frame_idx, ocr_res)

            sess["last_detections"] = detections
            sess["last_ocr_results"] = ocr_results
            sess["last_processed_idx"] = frame_idx
        else:
            # Carry forward tracks for skipped frame to maintain session tracking continuity
            if sess["last_processed_idx"] != -1:
                tracker.duplicate_last_frame(sess["last_processed_idx"], frame_idx)

            # Carry forward previous detections & OCR outputs
            detections = sess["last_detections"]
            ocr_results = sess["last_ocr_results"]

        # Overwrite frame texts with the session's overall best text
        resolved_ocr_results = resolve_best_texts(detections, ocr_results, tracker)
        annotated = visualizer.draw_frame(frame, detections, resolved_ocr_results)

        # Write frame to session video (forces all frames to write so none are missed)
        sess["video_writer"].write(annotated)
        sess["frame_idx"] += 1

        # Keep track of the last annotated frame bytes in the batch to return for frontend preview
        _, buffer = cv2.imencode(".jpg", annotated)
        last_annotated_bytes = buffer.tobytes()

    # Check if finalization is requested in this batch request
    if request.finalize:
        if sess["video_writer"] is not None:
            sess["video_writer"].release()
            sess["video_writer"] = None
        
        save_session_data(tracker, sid)
        video_path = sess["video_path"]
        
        # Delete from active sessions
        if sid in sessions:
            del sessions[sid]
        
        # We do NOT delete the video path here to avoid premature transmission failures.
        # It is instead handled safely by the 15-minute background retention cleanup thread.
        return FileResponse(
            path=video_path,
            media_type="video/x-msvideo",
            filename=f"{sid}_processed.avi"
        )

    # Encode and return binary image for realtime stream display (last frame in the batch)
    if last_annotated_bytes is not None:
        return Response(content=last_annotated_bytes, media_type="image/jpeg")
    
    return Response(content=b"", media_type="image/jpeg")


@app.post("/finalize")
def finalize_session(request: FinalizeRequest, background_tasks: BackgroundTasks):
    """Explicitly finalize a session, save logs, release writers, and return the compiled AVI video file."""
    sid = request.session_id
    if sid not in sessions:
        output_dir = backend_root / "output"
        video_path = output_dir / f"{sid}_processed.avi"
        if video_path.exists():
            # We do NOT clean up here to prevent early connection drops.
            # Kept in output/ and deleted by 15-minute background retention sweeps.
            return FileResponse(
                path=str(video_path),
                media_type="video/x-msvideo",
                filename=f"{sid}_processed.avi"
            )
        raise HTTPException(status_code=404, detail=f"Active session '{sid}' not found.")

    sess = sessions[sid]
    tracker = sess["tracker"]
    
    # Release writer
    if sess["video_writer"] is not None:
        sess["video_writer"].release()

    save_session_data(tracker, sid)
    video_path = sess["video_path"]
    
    del sessions[sid]

    return FileResponse(
        path=video_path,
        media_type="video/x-msvideo",
        filename=f"{sid}_processed.avi"
    )


@app.post("/process-video")
def process_video_endpoint(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """Upload a video file, process it through the DeepSORT + OCR pipeline, and return the annotated AVI file."""
    output_dir = backend_root / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    temp_in = output_dir / f"temp_in_{int(time.time())}_{file.filename}"
    temp_out_avi = output_dir / f"temp_out_{int(time.time())}.avi"
    
    try:
        # Save uploaded file
        with open(temp_in, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Process the video
        cap = cv2.VideoCapture(str(temp_in))
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Cannot open uploaded video file.")
            
        fps_orig = cap.get(cv2.CAP_PROP_FPS) or 25.0
        fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(str(temp_out_avi), fourcc, fps_orig, (fw, fh))
        
        # Initialize tracker
        max_lost_frames = int(fps_orig * 2)
        tracker = PlateTracker(max_age=max_lost_frames)
        
        # Frame rate skip control
        fps_to_process = cfg.get("fps_to_process") or cfg.get("source", {}).get("fps_to_process")
        if fps_to_process is not None:
            frame_interval = max(1, int(round(fps_orig / fps_to_process)))
        else:
            frame_interval = 1
            
        frame_idx = 0
        last_detections = []
        last_ocr_results = []
        last_processed_idx = -1
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            should_process = (frame_idx % frame_interval == 0)
            
            if should_process:
                detections = detector.detect(frame, use_tracker=False)
                detections = tracker.update(detections, frame_idx, frame)
                
                ocr_results = []
                for det in detections:
                    ocr_res = ocr.read_plate(det.crop_bgr)
                    ocr_results.append(ocr_res)
                    tracker.add_ocr_result(det.track_id, frame_idx, ocr_res)
                    
                display_ocr_results = resolve_best_texts(detections, ocr_results, tracker)
                annotated = visualizer.draw_frame(frame, detections, display_ocr_results)
                
                last_detections = detections
                last_ocr_results = ocr_results
                last_processed_idx = frame_idx
            else:
                # Skipped frame: Carry forward tracks
                if last_processed_idx != -1:
                    tracker.duplicate_last_frame(last_processed_idx, frame_idx)
                
                detections = last_detections
                ocr_results = last_ocr_results
                display_ocr_results = resolve_best_texts(detections, ocr_results, tracker)
                annotated = visualizer.draw_frame(frame, detections, display_ocr_results)
                
            writer.write(annotated)
            frame_idx += 1
            
        cap.release()
        writer.release()
        
        # Compile and save JSON records
        video_records = []
        for track_id, track in sorted(tracker.tracks.items()):
            best_tier1 = track.get_best_text("tier1_text")
            best_tier2 = track.get_best_text("tier2_text")
            best_tier3 = track.get_best_text("tier3_text")

            video_records.append({
                "track_id": track_id,
                "best_plate_number": best_tier1,
                "best_tier1_text": best_tier1,
                "best_tier2_text": best_tier2,
                "best_tier3_text": best_tier3,
                "first_frame": track.first_frame,
                "last_frame": track.last_seen_frame,
                "total_detections": len(track.detections_history),
                "last_updated": time.time(),
                "history": track.detections_history
            })

        # Save to output/processed_{video_name}_records.json
        video_name_clean = file.filename.split('.')[0]
        json_path = output_dir / f"processed_{video_name_clean}_records.json"
        try:
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(video_records, f, indent=2, ensure_ascii=False)
            print(f"[FASTAPI] Saved video records to {json_path}")
        except Exception as e:
            print(f"[FASTAPI] Error writing video records to {json_path}: {e}")

        # Also append to global records.json
        try:
            json_file_rel = cfg.get("output", {}).get("json_file", "output/records.json")
            json_file_abs = str(backend_root / json_file_rel)
            save_json(video_records, json_file_abs)
        except Exception as e:
            print(f"[FASTAPI] Error appending video records to global records.json: {e}")

        # We do NOT run an early unlink background task here. The files are safely deleted
        # by the 15-minute background retention sweep thread.
        return FileResponse(
            path=str(temp_out_avi), 
            media_type="video/x-msvideo", 
            filename=f"processed_{file.filename.split('.')[0]}.avi"
        )
    except Exception as e:
        if temp_out_avi.exists():
            temp_out_avi.unlink()
        raise HTTPException(status_code=500, detail=f"Error processing video: {str(e)}")
    finally:
        # Clean up input temp file
        if temp_in.exists():
            temp_in.unlink()


def save_json(records: list[dict], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    existing: list[dict] = []
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except (json.JSONDecodeError, IOError):
            existing = []

    # Inject last_updated timestamp for flat records retention policy
    for rec in records:
        rec.setdefault("last_updated", time.time())

    combined = existing + records
    with open(path, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)

    print(f"[INFO] Saved {len(records)} new record(s) → {path} (total: {len(combined)})")


@app.post("/stop-server")
def stop_server():
    """Instruct the server process to terminate gracefully."""
    print("[FASTAPI] Stop server requested, shutting down...")
    import signal
    os.kill(os.getpid(), signal.SIGTERM)
    return {"message": "Server is shutting down..."}


if __name__ == "__main__":
    import uvicorn
    import os
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
