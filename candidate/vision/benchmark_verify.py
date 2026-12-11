import math
import time
import cv2
import numpy as np

from grounder import VisionGrounder
from segmenter_tracker import PromptSegmenterTracker, clean_binary_mask, compute_mask_geometry


def test_synthetic_geometry():
    h, w = 480, 640
    mask = np.zeros((h, w), dtype=np.uint8)
    true_center = (310, 220)
    true_angle = 32.0
    cv2.ellipse(mask, true_center, (80, 28), true_angle, 0, 360, 255, -1)
    # Add salt noise outside the ellipse to verify morphological cleaning removes it
    mask = 255

    cleaned = clean_binary_mask(mask, expected_center=true_center)
    geom = compute_mask_geometry(cleaned)
    assert geom is not None, "Geometry failed on synthetic ellipse"

    cx, cy = geom["centroid_px"]
    err_c = math.hypot(cx - true_center[0], cy - true_center[1])
    err_ang = abs(geom["orientation_deg"] - true_angle)
    expected_area = math.pi * 80 * 28
    area_rel_err = abs(geom["area_px"] - expected_area) / expected_area

    assert err_c < 1.5, f"Centroid error too high: {err_c}"
    assert err_ang < 1.5, f"Angle error too high: {err_ang}"
    assert area_rel_err < 0.03, f"Area error too high: {area_rel_err}"
    print(f"[PASS] Geometry test: centroid_err={err_c:.2f}px, angle_err={err_ang:.2f}deg, area_err={area_rel_err*100:.2f}%")


def test_tracking_occlusion_and_fps():
    grounder = VisionGrounder(mode="mock")
    tracker = PromptSegmenterTracker(grounder=grounder, reground_interval=30)

    h, w = 480, 640
    latencies_ms = []
    statuses = []

    for i in range(120):
        frame = np.full((h, w, 3), 210, dtype=np.uint8)
        # Frames 0..49: red object moving right
        # Frames 50..79: object completely absent (tests LOST without hallucination)
        # Frames 80..119: object re-enters on left (tests REACQUIRING -> TRACKING)
        if i < 50:
            cx = 120 + i * 6
            cy = 240 + int(20 * math.sin(i * 0.15))
            cv2.ellipse(frame, (cx, cy), (45, 25), 25.0, 0, 360, (25, 25, 225), -1)
        elif i >= 80:
            cx = 150 + (i - 80) * 5
            cy = 200
            cv2.ellipse(frame, (cx, cy), (45, 25), -15.0, 0, 360, (25, 25, 225), -1)

        if i == 0:
            # Prime initial sync synchronously on frame 0 for deterministic unit test
            res_g = grounder._query_mock(frame, 0.0, "the red mug")
            grounder._latest_result = res_g

        t0 = time.perf_counter()
        res = tracker.process_frame(frame, i * 33.33, "the red mug")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        statuses.append(res.status)

        if 60 <= i <= 78:
            assert res.status == "LOST" and res.area_px == 0, f"Hallucinated mask at frame {i}: {res}"

    assert "TRACKING" in statuses[:50], "Failed initial tracking"
    assert "LOST" in statuses, "Failed LOST detection during absence"
    assert "TRACKING" in statuses[95:], "Failed re-acquisition after re-entry"

    avg_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    avg_fps = 1000.0 / avg_ms
    assert avg_fps >= 15.0, f"FPS below 15: {avg_fps:.1f}"
    print(f"[PASS] Lifecycle & FPS benchmark: avg={avg_ms:.2f}ms ({avg_fps:.1f} FPS), p95={p95_ms:.2f}ms")


if __name__ == "__main__":
    test_synthetic_geometry()
    test_tracking_occlusion_and_fps()