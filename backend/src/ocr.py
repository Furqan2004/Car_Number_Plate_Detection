"""
ocr.py
------
RapidOCR wrapper. Feed it a cropped plate image (numpy BGR) and get back
a structured dict with tier-grouped text.
"""

from __future__ import annotations
import numpy as np
import cv2
from collections import defaultdict
from rapidocr_onnxruntime import RapidOCR


class PlateOCR:
    """
    Height-based tier grouping of OCR results.

    Tiers
    -----
    1 → main plate number   (bbox height >= tier1_min_pct % of tallest bbox)
    2 → mfg year / city     (>= tier2_min_pct %)
    3 → fine print / area   (below tier2_min_pct %)
    """

    def __init__(
        self,
        tier1_min_pct: float = 80.0,
        tier2_min_pct: float = 50.0,
        resize_min_dim: int = 1200,
        resize_max_dim: int = 4000,
        use_cuda: bool = False,
    ):
        self.tier1_min_pct = tier1_min_pct
        self.tier2_min_pct = tier2_min_pct
        self.resize_min_dim = resize_min_dim
        self.resize_max_dim = resize_max_dim
        if use_cuda:
            self._engine = RapidOCR(
                det_use_cuda=True,
                rec_use_cuda=True,
                cls_use_cuda=True
            )
        else:
            self._engine = RapidOCR()
        print(f"OCR Engine Created (CUDA={use_cuda})")

    # ------------------------------------------------------------------ #
    #  public API                                                          #
    # ------------------------------------------------------------------ #

    def read_plate(self, crop_bgr: np.ndarray) -> dict:
        """
        Main entry point.

        Parameters
        ----------
        crop_bgr : np.ndarray
            BGR image of the detected number plate (any size).

        Returns
        -------
        dict with keys:
            raw_text  : str   – all detected text joined with spaces
            tiers     : dict  – {1: [...], 2: [...], 3: [...]}
                each item has: text, score, bbox, height_px, height_pct
            tier1_text: str   – only tier-1 text (main plate number)
            tier2_text: str   – tier-2 text
            tier3_text: str   – tier-3 text
            success   : bool
        """
        empty = dict(raw_text="", tiers={}, tier1_text="",
                     tier2_text="", tier3_text="", success=False)

        if crop_bgr is None or crop_bgr.size == 0:
            return empty

        img = self._preprocess(crop_bgr)
        result, _ = self._engine(img)

        if not result:
            return empty

        tiers = self._group_by_tier(result)

        def join(tier_id):
            items = tiers.get(tier_id, [])
            return " ".join(i["text"] for i in items)

        all_text = " ".join(
            i["text"]
            for tier in sorted(tiers.keys())
            for i in tiers[tier]
        )

        print(f"OCR Results {all_text}")

        return dict(
            raw_text=all_text,
            tiers=tiers,
            tier1_text=join(1),
            tier2_text=join(2),
            tier3_text=join(3),
            success=True,
        )

    # ------------------------------------------------------------------ #
    #  internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        """Upscale small plates; keep huge ones in bounds."""
        h, w = img.shape[:2]
        min_dim = min(h, w)
        max_dim = max(h, w)

        if min_dim < self.resize_min_dim:
            scale = self.resize_min_dim / min_dim
            new_w = int(w * scale)
            new_h = int(h * scale)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        elif max_dim > self.resize_max_dim:
            scale = self.resize_max_dim / max_dim
            new_w = int(w * scale)
            new_h = int(h * scale)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

        return img

    @staticmethod
    def _bbox_height(bbox) -> float:
        pts = np.array(bbox)
        return float(np.linalg.norm(pts[0] - pts[3]))

    @staticmethod
    def _bbox_x_center(bbox) -> float:
        pts = np.array(bbox)
        return float(pts[:, 0].mean())

    def _assign_tier(self, ratio: float) -> int:
        if ratio >= self.tier1_min_pct:
            return 1
        if ratio >= self.tier2_min_pct:
            return 2
        return 3

    def _group_by_tier(self, result) -> dict:
        heights = [self._bbox_height(line[0]) for line in result]
        max_h = max(heights)

        tiers: dict[int, list] = defaultdict(list)
        for line, h in zip(result, heights):
            bbox, text, score = line
            ratio = (h / max_h) * 100
            tier = self._assign_tier(ratio)
            tiers[tier].append(
                dict(
                    text=text,
                    score=float(score),
                    bbox=[[float(p[0]), float(p[1])] for p in bbox],
                    height_px=h,
                    height_pct=ratio,
                )
            )

        # left → right within each tier
        for t in tiers:
            tiers[t].sort(key=lambda x: self._bbox_x_center(x["bbox"]))

        return dict(tiers)
