"""
detector.py
-----------
YOLO-based number plate detector using Ultralytics.
Returns bounding boxes + crops for each detected plate.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import cv2
from ultralytics import YOLO


@dataclass
class PlateDetection:
    """Single plate detection result."""
    bbox_xyxy: list[float]          # [x1, y1, x2, y2] in pixel coords
    confidence: float
    class_id: int
    crop_bgr: np.ndarray = field(repr=False)   # cropped plate image (BGR)
    track_id: int | None = None


class PlateDetector:
    """
    Wraps Ultralytics YOLO for number plate detection.

    Parameters
    ----------
    model_path  : path to .pt weights file
    confidence  : detection confidence threshold (0–1)
    iou         : NMS IoU threshold
    device      : 'cpu', 'cuda', 'mps', '0', etc.
    classes     : list of class ids to keep (None = all)
    imgsz       : inference image size
    """

    def __init__(
        self,
        model_path: str,
        confidence: float = 0.45,
        iou: float = 0.5,
        device: str = "cpu",
        classes: list[int] | None = None,
        imgsz: int = 640,
    ):
        self.confidence = confidence
        self.iou = iou
        self.device = device
        self.classes = classes
        self.imgsz = imgsz
        self.model = YOLO(model_path)
        self.model.to(device)

    # ------------------------------------------------------------------ #
    #  public API                                                          #
    # ------------------------------------------------------------------ #

    def detect(self, frame_bgr: np.ndarray, use_tracker: bool = False) -> list[PlateDetection]:
        """
        Run detection on a single BGR frame.

        Parameters
        ----------
        frame_bgr   : np.ndarray  – full frame
        use_tracker : bool        – if True uses YOLO track (unused, we use DeepSORT)

        Returns
        -------
        list[PlateDetection]
        """
        results = self.model(
            frame_bgr,
            conf=self.confidence,
            iou=self.iou,
            device=self.device,
            classes=self.classes,
            imgsz=self.imgsz,
            verbose=False,
        )

        detections: list[PlateDetection] = []
        h, w = frame_bgr.shape[:2]

        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                # clamp to frame
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                if x2 <= x1 or y2 <= y1:
                    continue

                crop = frame_bgr[y1:y2, x1:x2]
                track_id = int(box.id[0]) if (use_tracker and box.id is not None) else None

                detections.append(
                    PlateDetection(
                        bbox_xyxy=[x1, y1, x2, y2],
                        confidence=float(box.conf[0]),
                        class_id=int(box.cls[0]),
                        crop_bgr=crop,
                        track_id=track_id,
                    )
                )

        return detections
