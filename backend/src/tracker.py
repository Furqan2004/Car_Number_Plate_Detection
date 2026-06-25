"""
tracker.py
----------
License plate tracking system using the deep-sort-realtime library.
Passes YOLO detections and raw frames to DeepSORT.
Manages track histories and resolves the best text per plate session.
Implements Levenshtein-based OCR similarity checks to merge fragmented tracks.
"""

from __future__ import annotations
from collections import Counter
import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort


def levenshtein_distance(s1: str, s2: str) -> int:
    """Compute the Levenshtein distance between two strings."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)

    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


def clean_plate_text(text: str) -> str:
    """Keep only alphanumeric uppercase characters for clean comparisons."""
    return "".join(c for c in text if c.isalnum()).upper()


def is_similar_plate(p1: str, p2: str) -> bool:
    """Compare similarity of two plate numbers to check if they are the same vehicle."""
    c1 = clean_plate_text(p1)
    c2 = clean_plate_text(p2)
    if not c1 or not c2:
        return False
    if c1 == c2:
        return True

    l1, l2 = len(c1), len(c2)
    # Require exact match for short plate readings
    if min(l1, l2) < 4:
        return c1 == c2

    dist = levenshtein_distance(c1, c2)
    # If plate numbers are long enough, allow minor differences (OCR errors)
    if min(l1, l2) >= 6:
        return dist <= 2
    return dist <= 1


def compute_iou(boxA: list[float], boxB: list[float]) -> float:
    """Compute Intersection-over-Union (IoU) between two bounding boxes."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0.0, xB - xA) * max(0.0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    unionArea = boxAArea + boxBArea - interArea
    if unionArea <= 0.0:
        return 0.0
    return interArea / float(unionArea)


class TrackedPlate:
    """Represents a single license plate session track."""

    def __init__(self, track_id: int, bbox: list[float], confidence: float, frame_idx: int):
        self.track_id = track_id
        self.bbox = bbox
        self.confidence = confidence  # Last seen detection confidence
        self.last_seen_frame = frame_idx
        self.first_frame = frame_idx
        self.detections_history: list[dict] = []
        self.ocr_history: list[dict] = []

        # Log initial detection
        self.add_detection(frame_idx, bbox, confidence)

    def add_detection(self, frame_idx: int, bbox: list[float], confidence: float):
        self.bbox = bbox
        self.confidence = confidence
        self.last_seen_frame = frame_idx
        
        # Avoid duplicate frame entries if called multiple times in same frame
        for entry in self.detections_history:
            if entry["frame_idx"] == frame_idx:
                entry["bbox"] = bbox
                entry["confidence"] = confidence
                return

        self.detections_history.append({
            "frame_idx": frame_idx,
            "bbox": bbox,
            "confidence": confidence,
            "raw_text": "",
            "tier1_text": "",
            "tier2_text": "",
            "tier3_text": "",
            "ocr_success": False
        })

    def add_ocr_result(self, frame_idx: int, ocr_result: dict):
        """Associate OCR result with the frame detection and store in history."""
        for det in self.detections_history:
            if det["frame_idx"] == frame_idx:
                det["raw_text"] = ocr_result.get("raw_text", "")
                det["tier1_text"] = ocr_result.get("tier1_text", "")
                det["tier2_text"] = ocr_result.get("tier2_text", "")
                det["tier3_text"] = ocr_result.get("tier3_text", "")
                det["ocr_success"] = ocr_result.get("success", False)
                break
        
        self.ocr_history.append(ocr_result)

    def get_best_text(self, tier_key: str) -> str:
        """
        Selects the best text for the given tier based on:
        1. Largest text length (number of characters)
        2. Most frequent occurrence (accuracy check)
        3. Tie-breaker: Highest average OCR confidence
        """
        values = []
        for ocr in self.ocr_history:
            val = ocr.get(tier_key, "")
            if val and isinstance(val, str):
                val_clean = val.strip()
                if val_clean:
                    values.append(val_clean)

        if not values:
            return ""

        # 1. Pick the largest length
        max_len = max(len(v) for v in values)
        max_len_values = [v for v in values if len(v) == max_len]

        # 2. Find most frequent string of this max length
        counts = Counter(max_len_values)
        max_count = counts.most_common(1)[0][1]
        candidates = [val for val, count in counts.most_common() if count == max_count]

        if len(candidates) == 1:
            return candidates[0]

        # 3. Tie-breaker: Choose the one with the highest average confidence score in OCR
        tier_num = 1
        if "tier2" in tier_key:
            tier_num = 2
        elif "tier3" in tier_key:
            tier_num = 3

        best_candidate = candidates[0]
        best_avg_score = -1.0

        for cand in candidates:
            scores = []
            for ocr in self.ocr_history:
                if ocr.get(tier_key, "").strip() == cand:
                    tier_items = ocr.get("tiers", {}).get(tier_num, [])
                    if tier_items:
                        avg_item_score = sum(item.get("score", 0.0) for item in tier_items) / len(tier_items)
                        scores.append(avg_item_score)
            
            avg_score = sum(scores) / len(scores) if scores else 0.0
            if avg_score > best_avg_score:
                best_avg_score = avg_score
                best_candidate = cand

        return best_candidate


class PlateTracker:
    """Manages active plate tracks, wrapping the DeepSORT library tracker with text merge fallbacks."""

    def __init__(self, max_age: int = 30):
        self.deepsort = DeepSort(
            max_age=max_age,
            n_init=1,
            embedder="mobilenet",
            embedder_gpu=False,
            bgr=True
        )
        self.tracks: dict[int, TrackedPlate] = {}
        self.canonical_ids: dict[int, int] = {}  # Resolves DeepSORT track IDs to canonical session IDs

    def get_canonical_id(self, track_id: int) -> int:
        """Trace the canonical session ID mapping (handling transitive merges)."""
        curr = track_id
        while curr in self.canonical_ids:
            curr = self.canonical_ids[curr]
        return curr

    def update(self, detections: list, frame_idx: int, frame: np.ndarray) -> list:
        """
        Update DeepSORT tracker with new detections. Assigns track_id to detections.
        """
        # Convert to deepsort format: ([x1, y1, w, h], confidence, class_id)
        raw_dets = []
        for det in detections:
            x1, y1, x2, y2 = det.bbox_xyxy
            w = x2 - x1
            h = y2 - y1
            raw_dets.append(([x1, y1, w, h], det.confidence, det.class_id))

        # Update deepsort tracking
        tracks = self.deepsort.update_tracks(raw_dets, frame=frame)

        # Match tracks back to detections using IoU
        for track in tracks:
            if not track.is_confirmed():
                continue
            tx1, ty1, tx2, ty2 = track.to_ltrb()
            track_box = [tx1, ty1, tx2, ty2]

            best_iou = 0.0
            best_det = None
            for det in detections:
                val = compute_iou(det.bbox_xyxy, track_box)
                if val > best_iou:
                    best_iou = val
                    best_det = det

            if best_iou >= 0.15 and best_det is not None:
                # Assign track ID
                try:
                    ds_id = int(track.track_id)
                except ValueError:
                    ds_id = track.track_id
                
                # Resolve canonical ID
                session_id = self.get_canonical_id(ds_id)
                best_det.track_id = session_id

                # Update or create TrackedPlate history session
                if session_id not in self.tracks:
                    self.tracks[session_id] = TrackedPlate(session_id, best_det.bbox_xyxy, best_det.confidence, frame_idx)
                else:
                    self.tracks[session_id].add_detection(frame_idx, best_det.bbox_xyxy, best_det.confidence)

        return detections

    def duplicate_last_frame(self, last_frame_idx: int, current_frame_idx: int):
        """For skipped frames, carry forward active track boxes to the current frame index."""
        for track in self.tracks.values():
            if track.last_seen_frame == last_frame_idx:
                # Find the entry at last_frame_idx
                last_entry = None
                for entry in reversed(track.detections_history):
                    if entry["frame_idx"] == last_frame_idx:
                        last_entry = entry
                        break
                if last_entry:
                    new_entry = last_entry.copy()
                    new_entry["frame_idx"] = current_frame_idx
                    track.detections_history.append(new_entry)
                    track.last_seen_frame = current_frame_idx

    def add_ocr_result(self, track_id: int, frame_idx: int, ocr_result: dict):
        """Associate OCR results and check if sessions can be merged based on text similarity."""
        session_id = self.get_canonical_id(track_id)
        if session_id in self.tracks:
            self.tracks[session_id].add_ocr_result(frame_idx, ocr_result)

            # Recalculate best text
            best_text = self.tracks[session_id].get_best_text("tier1_text")

            # Attempt to merge with other active sessions if plate text is sufficiently long
            if best_text and len(clean_plate_text(best_text)) >= 4:
                for other_id in list(self.tracks.keys()):
                    other_session_id = self.get_canonical_id(other_id)
                    if other_session_id == session_id:
                        continue

                    other_best_text = self.tracks[other_session_id].get_best_text("tier1_text")
                    if other_best_text and len(clean_plate_text(other_best_text)) >= 4:
                        if is_similar_plate(best_text, other_best_text):
                            # Merge newer/less-mature track into the older one to preserve timeline
                            dest_id = other_session_id
                            src_id = session_id
                            if self.tracks[session_id].first_frame < self.tracks[other_session_id].first_frame:
                                dest_id = session_id
                                src_id = other_session_id

                            # Copy histories
                            self.tracks[dest_id].detections_history.extend(self.tracks[src_id].detections_history)
                            self.tracks[dest_id].ocr_history.extend(self.tracks[src_id].ocr_history)
                            
                            # Sort by frame index
                            self.tracks[dest_id].detections_history.sort(key=lambda x: x["frame_idx"])

                            # Update canonical routing table
                            self.canonical_ids[src_id] = dest_id

                            # Clean up
                            if src_id in self.tracks:
                                del self.tracks[src_id]

                            print(f"[TRACKER] Merged plate track #{src_id} into #{dest_id} based on text similarity: '{best_text}' vs '{other_best_text}'")
                            break

    def get_best_text(self, track_id: int, tier_key: str) -> str:
        session_id = self.get_canonical_id(track_id)
        if session_id not in self.tracks:
            return ""
        return self.tracks[session_id].get_best_text(tier_key)
