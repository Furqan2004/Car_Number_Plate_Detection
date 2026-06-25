"""
visualizer.py
-------------
Draws plate bounding boxes + OCR text overlays on frames.
All colours/sizes come from the config dict so nothing is hardcoded.
"""

from __future__ import annotations
import numpy as np
import cv2


class PlateVisualizer:
    """
    Annotates a BGR frame with plate detections and OCR results.

    Parameters
    ----------
    cfg : dict – the 'visualization' block from config.json
    """

    def __init__(self, cfg: dict):
        self.bbox_color  = tuple(cfg.get("bbox_color_plate", [0, 255, 0]))
        self.bbox_thick  = cfg.get("bbox_thickness", 2)
        self.font_scale  = cfg.get("font_scale", 0.6)
        self.font_thick  = cfg.get("font_thickness", 2)
        self.label_alpha = cfg.get("label_bg_alpha", 0.55)

        raw_tier = cfg.get("tier_colors", {})
        self.tier_colors: dict[int, tuple] = {
            int(k): tuple(v) for k, v in raw_tier.items()
        }

        self.font = cv2.FONT_HERSHEY_DUPLEX

    # ------------------------------------------------------------------ #
    #  public API                                                          #
    # ------------------------------------------------------------------ #

    def draw_frame(
        self,
        frame_bgr: np.ndarray,
        detections: list,
        ocr_results: list[dict],          # parallel list to detections
    ) -> np.ndarray:
        """
        Return a new annotated copy of frame_bgr.

        Parameters
        ----------
        frame_bgr   : original BGR frame
        detections  : list of PlateDetection
        ocr_results : list of dicts (output of PlateOCR.read_plate),
                      same order as detections
        """
        out = frame_bgr.copy()

        for det, ocr in zip(detections, ocr_results):
            x1, y1, x2, y2 = [int(v) for v in det.bbox_xyxy]

            # ── plate bounding box ──────────────────────────────────────
            cv2.rectangle(out, (x1, y1), (x2, y2),
                          self.bbox_color, self.bbox_thick)

            # ── confidence + track id label ─────────────────────────────
            conf_str = f"plate {det.confidence:.2f}"
            if det.track_id is not None:
                conf_str = f"#{det.track_id}  {conf_str}"
            self._put_label(out, conf_str, (x1, y1 - 6),
                            color=self.bbox_color)

            if not ocr.get("success"):
                continue

            # ── OCR text block below bbox ───────────────────────────────
            tiers = ocr.get("tiers", {})
            y_cursor = y2 + 18

            for tier_id in sorted(tiers.keys()):
                items   = tiers[tier_id]
                color   = self.tier_colors.get(tier_id, (255, 255, 255))
                combined = " ".join(i["text"] for i in items)
                self._put_label(out, f"T{tier_id}: {combined}",
                                (x1, y_cursor), color=color)
                y_cursor += 22

        return out

    def draw_crop_debug(
        self,
        crop_bgr: np.ndarray,
        ocr: dict,
    ) -> np.ndarray:
        """
        Draw tier-coloured bounding polygons directly on the plate crop
        (useful for debugging OCR accuracy).
        """
        out = crop_bgr.copy()
        if not ocr.get("success"):
            return out

        for tier_id, items in ocr.get("tiers", {}).items():
            color = self.tier_colors.get(int(tier_id), (255, 255, 255))
            for item in items:
                pts = np.array(item["bbox"], dtype=np.int32)
                cv2.polylines(out, [pts], isClosed=True,
                              color=color, thickness=2)
                cx = int(pts[:, 0].min())
                cy = int(pts[:, 1].min()) - 4
                self._put_label(out, item["text"], (cx, cy), color=color,
                                scale=0.5)

        return out

    # ------------------------------------------------------------------ #
    #  internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _put_label(
        self,
        img: np.ndarray,
        text: str,
        origin: tuple[int, int],
        color: tuple = (0, 255, 0),
        scale: float | None = None,
    ) -> None:
        """Draw text with a semi-transparent dark background."""
        scale  = scale or self.font_scale
        thick  = self.font_thick
        (tw, th), bl = cv2.getTextSize(text, self.font, scale, thick)

        x, y = origin
        # keep label inside frame
        y = max(y, th + 4)

        # background rectangle
        overlay = img.copy()
        cv2.rectangle(overlay,
                      (x - 2, y - th - bl - 2),
                      (x + tw + 2, y + bl),
                      (0, 0, 0), cv2.FILLED)
        cv2.addWeighted(overlay, self.label_alpha,
                        img, 1 - self.label_alpha, 0, img)

        cv2.putText(img, text, (x, y - bl),
                    self.font, scale, color, thick, cv2.LINE_AA)
network_mode = False
