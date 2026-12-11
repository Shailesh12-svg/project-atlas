import math
import time
from dataclasses import dataclass, asdict
from typing import Dict, Optional, Tuple
import cv2
import numpy as np
from grounder import GroundingResult, VisionGrounder


@dataclass
class FrameResult:
    frame_idx: int
    timestamp_ms: float
    status: str  # TRACKING | REACQUIRING | LOST
    centroid_px: Optional[Tuple[float, float]]
    centroid_norm: Optional[Tuple[float, float]]
    bbox: Optional[Tuple[int, int, int, int]]  # [x, y, w, h]
    orientation_deg: Optional[float]
    area_px: int
    area_pct: float
    velocity_px_per_s: Tuple[float, float]
    fps_instant: float
    vlm_sync_age_ms: Optional[float]
    mask: Optional[np.ndarray] = None  # HxW uint8 binary mask (0 or 255)

    def to_json_dict(self) -> Dict:
        d = asdict(self)
        d.pop("mask", None)
        return d


def clean_binary_mask(
    raw_mask: np.ndarray,
    expected_center: Optional[Tuple[float, float]] = None,
    min_area_px: int = 120,
) -> np.ndarray:
    """Morphological open/close + connected-component filtering (no bbox shortcuts)."""
    arr = np.atleast_2d(np.asarray(raw_mask))
    binary = (arr > 0).astype(np.uint8) * 255

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_close)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(binary)

    best_label = -1
    best_score = -1e18
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue
        cx, cy = centroids[lbl]
        dist_penalty = 0.0
        if expected_center is not None:
            dist = math.hypot(cx - expected_center[0], cy - expected_center[1])
            dist_penalty = 2.5 * dist
        score = area - dist_penalty
        if score > best_score:
            best_score = score
            best_label = lbl

    if best_label < 0:
        return np.zeros_like(binary)

    out = np.zeros_like(binary)
    out[labels == best_label] = 255
    return out


def compute_mask_geometry(mask: np.ndarray) -> Optional[Dict]:
    """Compute centroid, tight AABB, area, and principal-axis angle directly from binary mask moments."""
    m = cv2.moments(mask, binaryImage=True)
    area_px = int(round(m["m00"]))
    if area_px <= 0:
        return None

    cx = m["m10"] / m["m00"]
    cy = m["m01"] / m["m00"]

    # Second-order central moments -> principal axis orientation in [-90, 90] deg
    mu20 = m["mu20"] / m["m00"]
    mu02 = m["mu02"] / m["m00"]
    mu11 = m["mu11"] / m["m00"]
    angle_rad = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
    orientation_deg = math.degrees(angle_rad)

    ys, xs = np.where(mask > 0)
    x1, y1 = int(xs.min()), int(ys.min())
    x2, y2 = int(xs.max()), int(ys.max())
    bbox = (x1, y1, x2 - x1 + 1, y2 - y1 + 1)

    h, w = mask.shape[:2]
    return {
        "centroid_px": (round(cx, 2), round(cy, 2)),
        "centroid_norm": (round(cx / w, 4), round(cy / h, 4)),
        "bbox": bbox,
        "orientation_deg": round(orientation_deg, 2),
        "area_px": area_px,
        "area_pct": round((area_px / (w * h)) * 100.0, 3),
    }


class PromptSegmenterTracker:
    """High-FPS local mask tracker decoupled from asynchronous VLM grounding."""

    def __init__(self, grounder: VisionGrounder, reground_interval: int = 45):
        self.grounder = grounder
        self.reground_interval = reground_interval

        self.frame_idx = 0
        self.status = "REACQUIRING"
        self.roi_hist: Optional[np.ndarray] = None
        self.last_bbox: Optional[Tuple[int, int, int, int]] = None
        self.last_centroid: Optional[Tuple[float, float]] = None
        self.last_area: int = 0
        self.last_timestamp_ms: Optional[float] = None
        self.last_vlm_sync_ms: Optional[float] = None
        self.missed_frames = 0
        self.ema_centroid: Optional[Tuple[float, float]] = None

    def _init_appearance_from_bbox(self, frame: np.ndarray, bbox_norm: Tuple[float, float, float, float]) -> np.ndarray:
        h, w = frame.shape[:2]
        nx, ny, nw, nh = bbox_norm
        x = max(0, min(w - 2, int(nx * w)))
        y = max(0, min(h - 2, int(ny * h)))
        bw = max(4, min(w - x, int(nw * w)))
        bh = max(4, min(h - y, int(nh * h)))

        # Fast local foreground extraction inside VLM bbox via GrabCut (2 iterations)
        gc_mask = np.zeros((h, w), np.uint8)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        rect = (x, y, max(2, bw - 1), max(2, bh - 1))
        try:
            cv2.grabCut(frame, gc_mask, rect, bgd_model, fgd_model, 2, cv2.GC_INIT_WITH_RECT)
            fg_mask = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        except cv2.error:
            fg_mask = np.zeros((h, w), np.uint8)
            fg_mask[y : y + bh, x : x + bw] = 255

        fg_mask = clean_binary_mask(fg_mask, expected_center=(x + bw / 2.0, y + bh / 2.0), min_area_px=60)
        if np.count_nonzero(fg_mask) < 60:
            fg_mask[y : y + bh, x : x + bw] = 255

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # Exclude low-saturation/dark pixels when building color model
        sat_mask = cv2.inRange(hsv, (0, 35, 35), (180, 255, 255))
        hist_mask = cv2.bitwise_and(fg_mask, sat_mask)
        if np.count_nonzero(hist_mask) < 30:
            hist_mask = fg_mask

        hist = cv2.calcHist([hsv], [0, 1], hist_mask, [30, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
        self.roi_hist = hist
        self.last_bbox = (x, y, bw, bh)
        return fg_mask

    def _segment_fast_frame(self, frame: np.ndarray) -> np.ndarray:
        """Fast per-frame histogram backprojection + local ROI refinement (~4-10ms on CPU)."""
        if self.roi_hist is None or self.last_bbox is None:
            return np.zeros(frame.shape[:2], dtype=np.uint8)

        h, w = frame.shape[:2]
        lx, ly, lw, lh = self.last_bbox
        cx, cy = lx + lw * 0.5, ly + lh * 0.5

        # Search window = 2.2x last bounding box
        pad_w = max(40, int(lw * 1.1))
        pad_h = max(40, int(lh * 1.1))
        rx1 = max(0, int(cx - pad_w))
        ry1 = max(0, int(cy - pad_h))
        rx2 = min(w, int(cx + pad_w))
        ry2 = min(h, int(cy + pad_h))

        crop = frame[ry1:ry2, rx1:rx2]
        if crop.size == 0:
            return np.zeros((h, w), dtype=np.uint8)

        hsv_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        backproj = cv2.calcBackProject([hsv_crop], [0, 1], self.roi_hist, [0, 180, 0, 256], 1)
        backproj = cv2.GaussianBlur(backproj, (5, 5), 0)
        _, crop_mask = cv2.threshold(backproj, 45, 255, cv2.THRESH_BINARY)

        full_raw = np.zeros((h, w), dtype=np.uint8)
        full_raw[ry1:ry2, rx1:rx2] = crop_mask
        return clean_binary_mask(full_raw, expected_center=(cx, cy), min_area_px=max(80, int(0.15 * self.last_area)))

    def process_frame(self, frame: np.ndarray, timestamp_ms: float, description: str) -> FrameResult:
        t0 = time.perf_counter()
        self.frame_idx += 1
        h, w = frame.shape[:2]

        # 1. Check for completed async VLM grounding result
        vlm_update: Optional[GroundingResult] = self.grounder.pop_latest()
        mask = np.zeros((h, w), dtype=np.uint8)

        if vlm_update is not None:
            self.last_vlm_sync_ms = timestamp_ms
            if vlm_update.present and vlm_update.bbox_norm is not None:
                mask = self._init_appearance_from_bbox(frame, vlm_update.bbox_norm)
                self.missed_frames = 0
                self.status = "TRACKING"
            else:
                # VLM confirmed object is absent -> prevent hallucination
                self.roi_hist = None
                self.last_bbox = None
                self.last_centroid = None
                self.ema_centroid = None
                self.status = "LOST"

        # 2. Schedule non-blocking VLM call when needed
        need_grounding = (
            self.roi_hist is None
            or self.status in ("LOST", "REACQUIRING")
            or (self.frame_idx % self.reground_interval == 0)
        )
        if need_grounding:
            cooldown = 250.0 if self.status in ("LOST", "REACQUIRING") else 800.0
            self.grounder.trigger_async(frame, timestamp_ms, description, min_cooldown_ms=cooldown)

        # 3. Fast local propagation if we didn't just re-seed on this exact frame
        if vlm_update is None and self.roi_hist is not None:
            mask = self._segment_fast_frame(frame)

        # 4. Extract geometry & validate temporal plausibility (reject teleports/noise)
        geom = compute_mask_geometry(mask)
        max_jump_px = 0.28 * math.hypot(w, h)
        valid_detection = False

        if geom is not None:
            cx, cy = geom["centroid_px"]
            area = geom["area_px"]
            area_ratio = (area / self.last_area) if self.last_area > 0 else 1.0
            jump_ok = True
            if self.last_centroid is not None and vlm_update is None:
                jump = math.hypot(cx - self.last_centroid[0], cy - self.last_centroid[1])
                jump_ok = jump <= max_jump_px and (0.20 <= area_ratio <= 4.5)

            if jump_ok:
                valid_detection = True
                self.missed_frames = 0
                self.status = "TRACKING"
                # Exponential moving average jitter filter on centroid (alpha=0.65)
                if self.ema_centroid is None:
                    self.ema_centroid = (cx, cy)
                else:
                    alpha = 0.65
                    self.ema_centroid = (
                        round(alpha * cx + (1 - alpha) * self.ema_centroid[0], 2),
                        round(alpha * cy + (1 - alpha) * self.ema_centroid[1], 2),
                    )
                geom["centroid_px"] = self.ema_centroid
                geom["centroid_norm"] = (round(self.ema_centroid[0] / w, 4), round(self.ema_centroid[1] / h, 4))

        if not valid_detection:
            mask = np.zeros((h, w), dtype=np.uint8)
            self.missed_frames += 1
            if self.missed_frames <= 5 and self.roi_hist is not None:
                self.status = "REACQUIRING"
            else:
                self.status = "LOST"
                self.last_centroid = None
                self.ema_centroid = None
                self.last_area = 0

        # 5. Velocity & FPS metrics
        vel = (0.0, 0.0)
        if valid_detection and self.last_centroid is not None and self.last_timestamp_ms is not None:
            dt_s = max(1e-4, (timestamp_ms - self.last_timestamp_ms) / 1000.0)
            vel = (
                round((geom["centroid_px"][0] - self.last_centroid[0]) / dt_s, 1),
                round((geom["centroid_px"][1] - self.last_centroid[1]) / dt_s, 1),
            )

        if valid_detection:
            self.last_centroid = geom["centroid_px"]
            self.last_bbox = geom["bbox"]
            self.last_area = geom["area_px"]

        self.last_timestamp_ms = timestamp_ms
        elapsed_s = max(1e-6, time.perf_counter() - t0)
        fps_instant = round(1.0 / elapsed_s, 1)
        sync_age = round(timestamp_ms - self.last_vlm_sync_ms, 1) if self.last_vlm_sync_ms is not None else None

        return FrameResult(
            frame_idx=self.frame_idx,
            timestamp_ms=round(timestamp_ms, 2),
            status=self.status,
            centroid_px=geom["centroid_px"] if valid_detection else None,
            centroid_norm=geom["centroid_norm"] if valid_detection else None,
            bbox=geom["bbox"] if valid_detection else None,
            orientation_deg=geom["orientation_deg"] if valid_detection else None,
            area_px=geom["area_px"] if valid_detection else 0,
            area_pct=geom["area_pct"] if valid_detection else 0.0,
            velocity_px_per_s=vel,
            fps_instant=fps_instant,
            vlm_sync_age_ms=sync_age,
            mask=mask,
        )