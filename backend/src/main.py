"""
main.py
-------
Entry point for the number plate recognition pipeline.
Supports target FPS skipping, tracking, session outputs, and XVID AVI video encoding.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from detector import PlateDetector
from ocr import PlateOCR
from visualizer import PlateVisualizer
from tracker import PlateTracker


# ────────────────────────────────────────────────────────────────────────────
#  helpers
# ────────────────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dirs(cfg: dict) -> None:
    out = cfg.get("output", {})
    for key in ("save_dir", "frames_dir"):
        d = out.get(key)
        if d:
            Path(d).mkdir(parents=True, exist_ok=True)


def build_detector(cfg: dict) -> PlateDetector:
    y = cfg["yolo"]
    return PlateDetector(
        model_path=y["model_path"],
        confidence=y.get("confidence", 0.45),
        iou=y.get("iou_threshold", 0.5),
        device=y.get("device", "cpu"),
        classes=y.get("classes"),
        imgsz=y.get("imgsz", 640),
    )


def build_ocr(cfg: dict) -> PlateOCR:
    o = cfg.get("ocr", {})
    return PlateOCR(
        tier1_min_pct=o.get("tier1_min_pct", 80.0),
        tier2_min_pct=o.get("tier2_min_pct", 50.0),
        resize_min_dim=o.get("resize_min_dim", 1200),
        resize_max_dim=o.get("resize_max_dim", 4000),
    )


def build_visualizer(cfg: dict) -> PlateVisualizer:
    return PlateVisualizer(cfg.get("visualization", {}))


# ────────────────────────────────────────────────────────────────────────────
#  per-frame logic
# ────────────────────────────────────────────────────────────────────────────

def process_frame(
    frame_bgr: np.ndarray,
    detector: PlateDetector,
    ocr: PlateOCR,
    visualizer: PlateVisualizer,
    use_tracker: bool = False,
) -> tuple[np.ndarray, list[dict]]:
    """
    Run full pipeline on a single frame.

    Returns
    -------
    annotated_frame : np.ndarray
    records         : list[dict]  – one record per detected plate
    """
    print("Calling Run Process")
    detections = detector.detect(frame_bgr, use_tracker=use_tracker)
    print(len(detections))

    ocr_results: list[dict] = []
    records: list[dict] = []

    for det in detections:
        print("Got Detection")
        ocr_result = ocr.read_plate(det.crop_bgr)
        ocr_results.append(ocr_result)

        records.append(
            dict(
                bbox=det.bbox_xyxy,
                confidence=det.confidence,
                track_id=det.track_id,
                raw_text=ocr_result.get("raw_text", ""),
                tier1_text=ocr_result.get("tier1_text", ""),
                tier2_text=ocr_result.get("tier2_text", ""),
                tier3_text=ocr_result.get("tier3_text", ""),
                ocr_success=ocr_result.get("success", False),
            )
        )

    annotated = visualizer.draw_frame(frame_bgr, detections, ocr_results)
    return annotated, records


def resolve_best_texts(detections: list, ocr_results: list[dict], tracker: PlateTracker) -> list[dict]:
    """
    Override the displayed OCR results for each detection to use the best representative
    text from the tracker session (largest, then most frequent).
    """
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


def save_session_json(tracker: PlateTracker, path: str) -> None:
    """Save the final JSON file grouped by tracked plate sessions separately."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    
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
            "history": track.detections_history
        })
        
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sessions_data, f, indent=2, ensure_ascii=False)
        
    print(f"[INFO] Saved {len(sessions_data)} plate sessions to {path}")


# ────────────────────────────────────────────────────────────────────────────
#  source handlers
# ────────────────────────────────────────────────────────────────────────────

def run_image(
    cfg: dict,
    detector: PlateDetector,
    ocr: PlateOCR,
    visualizer: PlateVisualizer,
    all_records: list[dict],
) -> None:
    src_path = cfg["source"]["path"]
    frame = cv2.imread(src_path)
    if frame is None:
        print(f"[ERROR] Could not read image: {src_path}")
        sys.exit(1)

    annotated, records = process_frame(frame, detector, ocr, visualizer)

    for rec in records:
        rec["source"] = src_path
        rec["frame_idx"] = 0
        all_records.append(rec)
        print(f" plate: {rec['tier1_text']!r} conf={rec['confidence']:.2f}")

    out_cfg = cfg.get("output", {})
    display_scale = out_cfg.get("display_scale", 1.0)

    # save annotated image
    save_dir = out_cfg.get("save_dir", "output")
    stem = Path(src_path).stem
    out_img_path = os.path.join(save_dir, f"{stem}_annotated.jpg")
    cv2.imwrite(out_img_path, annotated)
    print(f"[INFO] Saved annotated image → {out_img_path}")

    if out_cfg.get("display", True):
        disp = annotated
        if display_scale != 1.0:
            dh, dw = annotated.shape[:2]
            disp = cv2.resize(
                annotated,
                (int(dw * display_scale), int(dh * display_scale)),
            )
        cv2.imshow("Plate Recognition", disp)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_video_or_webcam(
    cfg: dict,
    detector: PlateDetector,
    ocr: PlateOCR,
    visualizer: PlateVisualizer,
) -> PlateTracker:
    src_cfg = cfg["source"]
    src_type = src_cfg["type"]

    if src_type == "webcam":
        cam_idx = src_cfg.get("camera_index", 0)
        cap = cv2.VideoCapture(cam_idx)
        src_label = f"webcam:{cam_idx}"
    else:  # "video"
        src_path = src_cfg["path"]
        cap = cv2.VideoCapture(src_path)
        src_label = src_path

    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {src_label}")
        sys.exit(1)

    out_cfg = cfg.get("output", {})
    display_scale = out_cfg.get("display_scale", 1.0)
    save_frames = out_cfg.get("save_annotated_frames", False)
    frames_dir = out_cfg.get("frames_dir", "output/frames")
    display = out_cfg.get("display", True)

    fps_orig = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # video writer setup - forced to XVID AVI format as requested
    writer = None
    video_out_path = out_cfg.get("annotated_video")
    if video_out_path:
        # Force .avi extension
        if not video_out_path.endswith(".avi"):
            video_out_path = str(Path(video_out_path).with_suffix(".avi"))
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(video_out_path, fourcc, fps_orig, (fw, fh))
        print(f"[INFO] Writing annotated AVI video → {video_out_path}")

    # fps processing control
    fps_to_process = cfg.get("fps_to_process") or src_cfg.get("fps_to_process")
    if fps_to_process is not None:
        frame_interval = max(1, int(round(fps_orig / fps_to_process)))
        print(f"[INFO] Original Video FPS: {fps_orig:.2f}, Target Process FPS: {fps_to_process}, Frame Interval: {frame_interval}")
    else:
        frame_interval = 1
        print(f"[INFO] Processing every frame. Original Video FPS: {fps_orig:.2f}")

    # Initialize DeepSORT wrapper tracker
    max_lost_frames = int(fps_orig * 2)
    tracker = PlateTracker(max_age=max_lost_frames)

    frame_idx = 0
    t0 = time.time()

    last_detections = []
    last_ocr_results = []
    last_processed_idx = -1

    print("[INFO] Processing… press 'q' to quit.")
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

        if writer:
            writer.write(annotated)

        if save_frames:
            fpath = os.path.join(frames_dir, f"frame_{frame_idx:06d}.jpg")
            cv2.imwrite(fpath, annotated)

        if display:
            disp = annotated
            if display_scale != 1.0:
                dh, dw = annotated.shape[:2]
                disp = cv2.resize(
                    annotated,
                    (int(dw * display_scale), int(dh * display_scale)),
                )
            cv2.imshow("Plate Recognition", disp)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[INFO] Quit requested.")
                break

        frame_idx += 1
        if frame_idx % 50 == 0:
            elapsed = time.time() - t0
            fps_actual = frame_idx / elapsed if elapsed > 0 else 0
            print(f" frame {frame_idx} | {fps_actual:.1f} fps")

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Done. Processed {frame_idx} frames.")
    return tracker


# ────────────────────────────────────────────────────────────────────────────
#  JSON save
# ────────────────────────────────────────────────────────────────────────────

def save_json(records: list[dict], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    # load existing records if file exists (append mode)
    existing: list[dict] = []
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except (json.JSONDecodeError, IOError):
            existing = []

    combined = existing + records
    with open(path, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)

    print(f"[INFO] Saved {len(records)} new record(s) → {path} "
          f"(total: {len(combined)})")


# ────────────────────────────────────────────────────────────────────────────
#  main
# ────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Number plate recognition pipeline")
    parser.add_argument(
        "--config", "-c",
        default="config.json",
        help="Path to config.json (default: config.json)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)

    print("[INFO] Loading models…")
    detector  = build_detector(cfg)
    ocr       = build_ocr(cfg)
    visualizer = build_visualizer(cfg)
    print("[INFO] Models ready.")

    all_records: list[dict] = []
    tracker = None

    src_type = cfg["source"]["type"]

    if src_type == "image":
        print("image came")
        image_dir = "Dummy data Images/Dummy data Images"

        for filename in os.listdir(image_dir):
            if filename.lower().endswith(".jpg"):
                full_path = os.path.join(image_dir, filename)

                # Update source path for current image
                cfg["source"]["path"] = full_path

                # Process image
                run_image(cfg, detector, ocr, visualizer, all_records)

    elif src_type in ("video", "webcam"):
        tracker = run_video_or_webcam(cfg, detector, ocr, visualizer)

    else:
        print(f"[ERROR] Unknown source type: {src_type!r}")
        print(" Supported: 'image', 'video', 'webcam'")
        sys.exit(1)

    # save JSON
    json_path = cfg.get("output", {}).get("json_file", "output/records.json")
    if src_type in ("video", "webcam") and tracker is not None:
        save_session_json(tracker, json_path)
    elif all_records:
        save_json(all_records, json_path)
    else:
        print("[WARN] No plates detected — JSON not written.")


if __name__ == "__main__":
    main()
