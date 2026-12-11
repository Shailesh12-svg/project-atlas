import base64
import json
import os
import threading
import time
from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np
import requests


@dataclass
class GroundingResult:
    bbox_norm: Optional[Tuple[float, float, float, float]]  # (x, y, w, h) in [0, 1]
    present: bool
    confidence: float
    timestamp_ms: float
    hsv_lower: Optional[Tuple[int, int, int]] = None
    hsv_upper: Optional[Tuple[int, int, int]] = None


class VisionGrounder:
    """Non-blocking background VLM/LLM grounder with live API and offline mock modes."""

    def __init__(self, mode: Optional[str] = None):
        self.mode = (mode or os.getenv("VISION_MODE", "mock")).lower()
        self.api_url = os.getenv("VISION_API_URL", "https://api.openai.com/v1/chat/completions")
        self.api_key = os.getenv("VISION_API_KEY", "")
        self.model = os.getenv("VISION_MODEL", "gpt-4o-mini")

        self._lock = threading.Lock()
        self._latest_result: Optional[GroundingResult] = None
        self._in_flight = False
        self._last_request_ms = 0.0
        self._mock_script = None  # Optional callable(frame, timestamp_ms, prompt) -> GroundingResult

    def set_mock_provider(self, fn):
        self._mock_script = fn

    def trigger_async(self, frame: np.ndarray, timestamp_ms: float, prompt: str, min_cooldown_ms: float = 400.0):
        """Dispatch grounding in a daemon thread if not already running."""
        with self._lock:
            if self._in_flight or (timestamp_ms - self._last_request_ms) < min_cooldown_ms:
                return
            self._in_flight = True
            self._last_request_ms = timestamp_ms

        frame_copy = frame.copy()
        t = threading.Thread(
            target=self._worker,
            args=(frame_copy, timestamp_ms, prompt),
            daemon=True,
        )
        t.start()

    def pop_latest(self) -> Optional[GroundingResult]:
        with self._lock:
            res = self._latest_result
            self._latest_result = None
            return res

    def _worker(self, frame: np.ndarray, timestamp_ms: float, prompt: str):
        try:
            if self.mode == "api" and self.api_key:
                result = self._query_vlm_api(frame, timestamp_ms, prompt)
            else:
                result = self._query_mock(frame, timestamp_ms, prompt)
            with self._lock:
                self._latest_result = result
        except Exception as exc:
            print(f"[VisionGrounder] Async grounding warning: {exc}")
        finally:
            with self._lock:
                self._in_flight = False

    def _query_vlm_api(self, frame: np.ndarray, timestamp_ms: float, prompt: str) -> GroundingResult:
        # Downscale for fast upload
        h, w = frame.shape[:2]
        scale = min(1.0, 512.0 / max(h, w))
        small = cv2.resize(frame, (int(w * scale), int(h * scale)))
        _, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        b64 = base64.b64encode(buf.tobytes()).decode("utf-8")

        sys_prompt = (
            "Locate the target object in the image. Respond ONLY with valid JSON: "
            '{"present": true/false, "bbox_norm": [x, y, w, h], "confidence": 0.0-1.0} '
            "where x,y is top-left and w,h are width/height normalized to [0,1]. "
            "If absent, set present=false and bbox_norm=null."
        )
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"Target description: {prompt}"},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                },
            ],
        }
        resp = requests.post(self.api_url, headers=headers, json=payload, timeout=12.0)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"].strip()
        # Strip markdown fences if present
        if content.startswith("```"):
            content = content.strip("`").replace("json", "", 1).strip()
        data = json.loads(content)
        bbox = tuple(map(float, data["bbox_norm"])) if data.get("present") and data.get("bbox_norm") else None
        return GroundingResult(
            bbox_norm=bbox,
            present=bool(data.get("present", False) and bbox is not None),
            confidence=float(data.get("confidence", 0.0)),
            timestamp_ms=timestamp_ms,
        )

    def _query_mock(self, frame: np.ndarray, timestamp_ms: float, prompt: str) -> GroundingResult:
        if self._mock_script is not None:
            return self._mock_script(frame, timestamp_ms, prompt)

        # Default heuristic offline fallback: color keyword + largest contour
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        p = prompt.lower()
        if "red" in p:
            m1 = cv2.inRange(hsv, (0, 90, 70), (10, 255, 255))
            m2 = cv2.inRange(hsv, (170, 90, 70), (180, 255, 255))
            mask = cv2.bitwise_or(m1, m2)
        elif "blue" in p:
            mask = cv2.inRange(hsv, (95, 90, 70), (135, 255, 255))
        elif "green" in p:
            mask = cv2.inRange(hsv, (35, 70, 60), (85, 255, 255))
        elif "yellow" in p or "orange" in p:
            mask = cv2.inRange(hsv, (12, 90, 80), (35, 255, 255))
        else:
            # High-saturation / non-background fallback
            mask = cv2.inRange(hsv, (0, 60, 50), (180, 255, 255))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = frame.shape[:2]
        valid = [c for c in contours if cv2.contourArea(c) > 0.003 * h * w]
        if not valid:
            return GroundingResult(bbox_norm=None, present=False, confidence=0.0, timestamp_ms=timestamp_ms)

        best = max(valid, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(best)
        return GroundingResult(
            bbox_norm=(x / w, y / h, bw / w, bh / h),
            present=True,
            confidence=0.90,
            timestamp_ms=timestamp_ms,
        )