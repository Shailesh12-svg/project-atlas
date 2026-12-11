import argparse
import glob
import json
import math
import os
import time
from pathlib import Path
from typing import Iterator, Tuple
import cv2
import numpy as np
from dotenv import load_dotenv

from grounder import VisionGrounder
from segmenter_tracker import FrameResult, PromptSegmenterTracker

load_dotenv()


def draw_overlay(frame: np.ndarray, res: FrameResult, prompt: str) -> np.ndarray:
    vis = frame.copy()
    status_colors = {
        "TRACKING": (40, 210, 60),
        "REACQUIRING": (0, 185, 255),
        "LOST": (40, 40, 235),
    }
    color = status_colors.get(res.status, (200, 200, 200))

    if res.mask is not None and res.area_px > 0:
        overlay = vis.copy()
        overlay[res.mask > 0] = color
        vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
        contours, _ = cv2.findContours(res.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, color, 2)

    if res.bbox is not None:
        x, y, w, h = res.bbox
        cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 220, 40), 1)

    if res.centroid_px is not None and res.orientation_deg is not None:
        cx, cy = int(round(res.centroid_px[0])), int(round(res.centroid_px[1]))
        cv2.drawMarker(vis, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 16, 2)
        rad = math.radians(res.orientation_deg)
        ex = int(round(cx + 45 * math.cos(rad)))
        ey = int(round(cy + 45 * math.sin(rad)))
        cv2.arrowedLine(vis, (cx, cy), (ex, ey), (0, 255, 255), 2, tipLength=0.25)

    hud = f"[{res.status}] FPS:{res.fps_instant:.1f} | Area:{res.area_px}px | Prompt: {prompt[:36]}"
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 32), (20, 20, 20), -1)
    cv2.putText(vis, hud, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return vis


def frame_generator(video_path: str = None, live_source: str = None) -> Iterator[Tuple[np.ndarray, float]]:
    if video_path:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame, (idx * 1000.0 / fps)
            idx += 1
        cap.release()
    elif live_source is not None:
        if os.path.isdir(live_source):
            files = sorted(glob.glob(os.path.join(live_source, "*.*")))
            t0 = time.perf_counter()
            for f in files:
                img = cv2.imread(f)
                if img is not None:
                    yield img, (time.perf_counter() - t0) * 1000.0
        else:
            cam_idx = int(live_source) if live_source.isdigit() else live_source
            cap = cv2.VideoCapture(cam_idx)
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open live source: {live_source}")
            t0 = time.perf_counter()
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame, (time.perf_counter() - t0) * 1000.0
            cap.release()


def run_pipeline(prompt: str, video: str = None, live: str = None, out_dir: str = "candidate/vision/out", show: bool = False):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    jsonl_file = out_path / "tracks.jsonl"
    mp4_file = out_path / "annotated.mp4"

    grounder = VisionGrounder()
    tracker = PromptSegmenterTracker(
        grounder=grounder,
        reground_interval=int(os.getenv("GROUNDING_INTERVAL_FRAMES", "45")),
    )

    writer = None
    with open(jsonl_file, "w", encoding="utf-8") as jf:
        for frame, ts_ms in frame_generator(video_path=video, live_source=live):
            res = tracker.process_frame(frame, ts_ms, prompt)
            jf.write(json.dumps(res.to_json_dict()) + "\n")

            vis = draw_overlay(frame, res, prompt)
            if writer is None:
                h, w = vis.shape[:2]
                writer = cv2.VideoWriter(str(mp4_file), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
            writer.write(vis)

            if show:
                cv2.imshow("Level 3 Tracker", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()
    print(f"Saved tracks -> {jsonl_file} and video -> {mp4_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Level 3 Prompt-Driven Object Segmentation & Localization")
    parser.add_argument("--prompt", required=True, help="Plain-English target object description")
    parser.add_argument("--video", default=None, help="Path to input video file")
    parser.add_argument("--live", default=None, help="Webcam index (e.g. 0), stream URL, or frame directory")
    parser.add_argument("--out", default="candidate/vision/out", help="Output directory")
    parser.add_argument("--show", action="store_true", help="Display live preview window")
    args = parser.parse_args()

    if not args.video and args.live is None:
        parser.error("Specify either --video <path> or --live <source>")
    run_pipeline(prompt=args.prompt, video=args.video, live=args.live, out_dir=args.out, show=args.show)