"""
Queue Monitoring System — v6
Changes from v5:
  - MLPredictor class: loads best_regressor.pkl, best_classifier.pkl, scaler.pkl
  - Graceful fallback: if model files are missing, ML overlay is silently skipped
  - Live feature extraction from YOLO tracks (flow rate, displacement, idle time, etc.)
  - ML predictions overlaid top-right of video: wait time, stagnation, anomaly score
  - ML runs in the YOLO thread (no extra thread needed) every ML_INFER_EVERY frames
  - --models-dir CLI arg to point at your pkl folder (default: ./models)
"""

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from collections import deque
import time
from pathlib import Path
import logging
import argparse

# ── Colab detection ───────────────────────────────────────────────────────────
try:
    from google.colab.patches import cv2_imshow as _colab_imshow
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

def show_frame(title, frame):
    if IN_COLAB:
        _colab_imshow(frame)
    else:
        cv2.imshow(title, frame)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ── Display constants ─────────────────────────────────────────────────────────
DISPLAY_W = 720
DISPLAY_H = 900

# ── Scale helpers ─────────────────────────────────────────────────────────────

def fit_scale(orig_w, orig_h, max_w=DISPLAY_W, max_h=DISPLAY_H):
    return min(max_w / orig_w, max_h / orig_h, 1.0)

def scale_frame(frame, scale):
    if scale >= 1.0:
        return frame
    h, w = frame.shape[:2]
    return cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


# ══════════════════════════════════════════════════════════════════════════════
# ML Predictor
# ══════════════════════════════════════════════════════════════════════════════

class MLPredictor:
    """
    Wraps the trained RandomForest regressor + classifier from the Colab notebook.
    Loads from <models_dir>/best_regressor.pkl, best_classifier.pkl, scaler.pkl.

    If any file is missing, self.ready = False and predict() returns None safely.

    Input features (must match training):
        queue_length, avg_displacement, flow_rate, idle_time,
        head_of_line_movement, queue_density, time_of_day,
        moving_avg_flow_rate, queue_growth_trend, previous_wait_time,
        rolling_congestion
    """

    FEATURE_NAMES = [
        'queue_length', 'avg_displacement', 'flow_rate', 'idle_time',
        'head_of_line_movement', 'queue_density', 'time_of_day',
        'moving_avg_flow_rate', 'queue_growth_trend', 'previous_wait_time',
        'rolling_congestion',
    ]

    def __init__(self, models_dir: str = 'models'):
        self.ready = False
        self.regressor  = None
        self.classifier = None
        self.scaler     = None

        try:
            import joblib
        except ImportError:
            logger.warning("joblib not installed — ML predictions disabled. Run: pip install joblib")
            return

        d = Path(models_dir)
        reg_path = d / 'best_regressor.pkl'
        clf_path = d / 'best_classifier.pkl'
        scl_path = d / 'scaler.pkl'

        missing = [p for p in (reg_path, clf_path, scl_path) if not p.exists()]
        if missing:
            logger.warning(
                f"ML models not found in '{models_dir}/': "
                + ', '.join(p.name for p in missing)
                + "\n  → Download from Google Drive and place in the models/ folder."
                + "\n  → ML overlay will be hidden until files are present."
            )
            return

        try:
            self.regressor  = joblib.load(reg_path)
            self.classifier = joblib.load(clf_path)
            self.scaler     = joblib.load(scl_path)
            self.ready = True
            logger.info(f"ML models loaded from '{models_dir}/'")
        except Exception as e:
            logger.warning(f"Failed to load ML models: {e}")

    def predict(self, features: dict):
        """
        features: dict with keys matching FEATURE_NAMES
        Returns dict with wait_time (s), anomaly_score (0-1), stagnation (0/1),
                stagnation_label ('Moving'/'Stagnant')
        or None if not ready.
        """
        if not self.ready:
            return None
        try:
            X = np.array([[features[n] for n in self.FEATURE_NAMES]])
            X_scaled = self.scaler.transform(X)
            reg_pred = self.regressor.predict(X_scaled)[0]
            clf_pred = int(self.classifier.predict(X_scaled)[0])
            return {
                'wait_time':        max(0.0, float(reg_pred[0])),
                'anomaly_score':    float(np.clip(reg_pred[1], 0, 1)),
                'stagnation':       clf_pred,
                'stagnation_label': 'Stagnant' if clf_pred == 1 else 'Moving',
            }
        except Exception as e:
            logger.warning(f"ML predict error: {e}")
            return None


# ══════════════════════════════════════════════════════════════════════════════
# Live feature extractor
# ══════════════════════════════════════════════════════════════════════════════

class FeatureExtractor:
    """
    Maintains rolling state from YOLO confirmed tracks to compute the 11 features
    the ML model expects, derived purely from what the tracker already gives us.
    """

    def __init__(self, max_history: int = 30):
        # Per-track position history: tid → deque of (cx, cy, timestamp)
        self._pos_history:   dict = {}
        # Rolling queue length history
        self._queue_history: deque = deque(maxlen=max_history)
        # Rolling flow rate (confirmed IDs leaving the region per second)
        self._flow_history:  deque = deque(maxlen=max_history)
        # Per-track idle timer: tid → seconds since last significant movement
        self._idle_time:     dict = {}
        # Previous wait time (last ML prediction)
        self._prev_wait:     float = 0.0
        self._last_ids:      set   = set()
        self._last_ts:       float = time.time()

    def update(self, confirmed_boxes: list, timestamp: float = None) -> dict:
        """
        confirmed_boxes: list of dicts from process_frame (x1,y1,x2,y2,cx,cy,track_id,conf)
        Returns the feature dict ready for MLPredictor.predict().
        """
        ts = timestamp or time.time()
        dt = max(ts - self._last_ts, 1e-3)
        current_ids = {b['track_id'] for b in confirmed_boxes}

        # ── Flow rate: IDs that were present last frame but gone now ─────────
        departed = self._last_ids - current_ids
        # people/second, smoothed over history
        instant_flow = len(departed) / dt * 60   # convert to people/min
        self._flow_history.append(instant_flow)
        flow_rate = float(np.mean(self._flow_history)) if self._flow_history else 1.0
        flow_rate = max(0.1, flow_rate)

        # ── Queue length ──────────────────────────────────────────────────────
        queue_length = len(confirmed_boxes)
        self._queue_history.append(queue_length)

        # ── Per-track displacement & idle time ────────────────────────────────
        displacements = []
        for b in confirmed_boxes:
            tid = b['track_id']
            cx, cy = b['cx'], b['cy']

            if tid not in self._pos_history:
                self._pos_history[tid] = deque(maxlen=10)
                self._idle_time[tid]   = 0.0

            history = self._pos_history[tid]
            if history:
                prev_cx, prev_cy, prev_ts = history[-1]
                disp = np.sqrt((cx - prev_cx)**2 + (cy - prev_cy)**2)
                displacements.append(disp)
                # Idle: no significant movement (< 3px) → accumulate time
                if disp < 3.0:
                    self._idle_time[tid] += dt
                else:
                    self._idle_time[tid] = max(0.0, self._idle_time[tid] - dt * 0.5)

            history.append((cx, cy, ts))

        # Clean up tracks that have left
        for tid in list(self._pos_history):
            if tid not in current_ids:
                del self._pos_history[tid]
                del self._idle_time[tid]

        avg_displacement = float(np.mean(displacements)) if displacements else 0.0
        avg_idle_time    = float(np.mean(list(self._idle_time.values()))) if self._idle_time else 0.0

        # ── Head-of-line movement ─────────────────────────────────────────────
        # Proxy: is avg displacement > threshold AND flow rate decent?
        head_of_line_movement = int(avg_displacement > 5.0 and flow_rate > 1.5)

        # ── Queue density (normalised, cap at 30 people = full) ───────────────
        queue_density = float(np.clip(queue_length / 30.0, 0.05, 1.0))

        # ── Time of day ───────────────────────────────────────────────────────
        from datetime import datetime
        time_of_day = datetime.now().hour

        # ── Temporal rolling features ─────────────────────────────────────────
        moving_avg_flow_rate = float(np.mean(list(self._flow_history)[-5:])) if self._flow_history else flow_rate

        if len(self._queue_history) >= 2:
            queue_growth_trend = float(self._queue_history[-1] - self._queue_history[-2])
        else:
            queue_growth_trend = 0.0

        rolling_q = float(np.mean(self._queue_history)) if self._queue_history else queue_length
        rolling_congestion = float(np.clip((rolling_q / 35.0) + (avg_idle_time / 700.0), 0, 1))

        self._last_ids = current_ids
        self._last_ts  = ts

        return {
            'queue_length':         queue_length,
            'avg_displacement':     avg_displacement,
            'flow_rate':            flow_rate,
            'idle_time':            avg_idle_time,
            'head_of_line_movement':head_of_line_movement,
            'queue_density':        queue_density,
            'time_of_day':          time_of_day,
            'moving_avg_flow_rate': moving_avg_flow_rate,
            'queue_growth_trend':   queue_growth_trend,
            'previous_wait_time':   self._prev_wait,
            'rolling_congestion':   rolling_congestion,
        }

    def set_prev_wait(self, wait_time: float):
        self._prev_wait = wait_time


# ══════════════════════════════════════════════════════════════════════════════
# Polygon drawing UI
# ══════════════════════════════════════════════════════════════════════════════

def draw_polygon_on_frame(frame):
    if IN_COLAB:
        logger.warning("Colab: no interactive window. Using full-frame polygon.")
        h, w = frame.shape[:2]
        mx, my = int(w * 0.15), int(h * 0.15)
        return np.array([[mx, my], [w-mx, my], [w-mx, h-my], [mx, h-my]], dtype=np.int32)

    orig_h, orig_w = frame.shape[:2]
    scale   = fit_scale(orig_w, orig_h)
    preview = scale_frame(frame, scale)

    points_display = []

    def mouse_cb(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points_display.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and points_display:
            points_display.pop()

    win = "Draw Region"
    cv2.destroyAllWindows();  cv2.waitKey(1)
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.imshow(win, preview);  cv2.waitKey(1)
    cv2.setMouseCallback(win, mouse_cb)

    logger.info("=== DRAW YOUR REGION ===")
    logger.info("  Left-click = add point | Right-click = undo | Enter = confirm | ESC = skip")

    while True:
        disp = preview.copy()
        for i in range(1, len(points_display)):
            cv2.line(disp, points_display[i-1], points_display[i], (0, 255, 255), 2)
        if len(points_display) >= 3:
            cv2.line(disp, points_display[-1], points_display[0], (0, 255, 255), 1)
            ov = disp.copy()
            cv2.fillPoly(ov, [np.array(points_display, dtype=np.int32)], (0, 255, 255))
            disp = cv2.addWeighted(ov, 0.2, disp, 0.8, 0)
        for pt in points_display:
            cv2.circle(disp, pt, 6, (0, 0, 255), -1)
        cv2.putText(disp, f"Points: {len(points_display)} (need >=3)",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)
        cv2.putText(disp, "Enter=confirm  ESC=skip  RClick=undo",
                    (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1)
        cv2.imshow(win, disp)
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 32) and len(points_display) >= 3:
            break
        elif key == 27:
            points_display.clear()
            break

    cv2.destroyAllWindows();  cv2.waitKey(1)

    if len(points_display) >= 3:
        logger.info(f"Polygon confirmed: {len(points_display)} points (scale={scale:.3f})")
        pts_orig = [(int(x / scale), int(y / scale)) for x, y in points_display]
        return np.array(pts_orig, dtype=np.int32)
    else:
        logger.info("No polygon drawn — monitoring full frame.")
        return np.array([[0,0],[orig_w,0],[orig_w,orig_h],[0,orig_h]], dtype=np.int32)


# ══════════════════════════════════════════════════════════════════════════════
# Main monitor
# ══════════════════════════════════════════════════════════════════════════════

class QueueMonitor:

    INFER_W = 640
    MIN_CONFIRM_FRAMES = 3
    # Run ML prediction every N YOLO inference frames (not every display frame)
    ML_INFER_EVERY = 5

    def __init__(self, model_path, conf_threshold=0.15, iou_threshold=0.45,
                 queue_threshold=5, models_dir='models'):
        self.conf_threshold  = conf_threshold
        self.iou_threshold   = iou_threshold
        self.queue_threshold = queue_threshold
        self.polygon         = None

        self.device = 0 if torch.cuda.is_available() else "cpu"
        logger.info(f"Device: {'GPU — ' + torch.cuda.get_device_name(0) if self.device == 0 else 'CPU'}")

        logger.info(f"Loading YOLO model: {model_path}")
        self.model = YOLO(model_path)
        logger.info("YOLO model loaded.")

        # ML components
        self.ml      = MLPredictor(models_dir)
        self.feat_ex = FeatureExtractor()
        self._ml_frame_counter = 0
        self._last_ml_result   = None   # cached prediction dict or None

        self.fps_queue      = deque(maxlen=30)
        self.last_time      = time.time()
        self.region_history = deque(maxlen=10)
        self.max_queue_seen = 0

        self._track_consecutive: dict = {}
        self._track_confirmed:   dict = {}
        # Cumulative statistics
        self.total_unique_people = set()
        self.total_served = 0
        self.previous_confirmed_ids = set()

    def set_polygon_from_frame(self, frame):
        self.polygon = draw_polygon_on_frame(frame)

    def _get_crop_roi(self, orig_w, orig_h):
        if self.polygon is None or len(self.polygon) < 3:
            return 0, 0, orig_w, orig_h
        rx1 = int(np.clip(self.polygon[:,0].min(), 0, orig_w))
        ry1 = int(np.clip(self.polygon[:,1].min(), 0, orig_h))
        rx2 = int(np.clip(self.polygon[:,0].max(), 0, orig_w))
        ry2 = int(np.clip(self.polygon[:,1].max(), 0, orig_h))
        return rx1, ry1, rx2, ry2

    def process_frame(self, frame):
        """
        Returns: (display_frame, total_count, region_count, box_list, ml_result)
        ml_result is None if ML models not loaded yet.
        """
        orig_h, orig_w = frame.shape[:2]

        # ── Crop + mask ───────────────────────────────────────────────────────
        rx1, ry1, rx2, ry2 = self._get_crop_roi(orig_w, orig_h)
        crop = frame[ry1:ry2, rx1:rx2].copy()
        crop_h, crop_w = crop.shape[:2]

        if self.polygon is not None and len(self.polygon) >= 3:
            poly_crop = self.polygon - np.array([rx1, ry1], dtype=np.int32)
            mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
            cv2.fillPoly(mask, [poly_crop], 255)
            crop = cv2.bitwise_and(crop, crop, mask=mask)

        # ── Downscale for inference ───────────────────────────────────────────
        infer_scale = min(self.INFER_W / crop_w, 1.0)
        infer_frame = cv2.resize(crop,
                                 (int(crop_w * infer_scale), int(crop_h * infer_scale)),
                                 interpolation=cv2.INTER_AREA)

        results = self.model.track(
            infer_frame,
            persist=True,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            tracker="bytetrack.yaml",
            classes=[0],
            verbose=False,
            device=self.device,
        )

        # ── Build display frame ───────────────────────────────────────────────
        disp_scale = fit_scale(orig_w, orig_h)
        display    = scale_frame(frame, disp_scale)

        if self.polygon is not None and len(self.polygon) >= 3:
            poly_disp = (self.polygon * disp_scale).astype(np.int32)
            ov = display.copy()
            cv2.fillPoly(ov, [poly_disp], (0, 255, 255))
            display = cv2.addWeighted(ov, 0.18, display, 0.82, 0)
            cv2.polylines(display, [poly_disp], isClosed=True, color=(0, 255, 255), thickness=2)
            cv2.putText(display, "Region",
                        (poly_disp[:,0].min()+4, poly_disp[:,1].min()-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # ── Parse detections + confirmation ───────────────────────────────────
        count    = 0
        box_list = []
        seen_ids = set()
        raw_boxes = []

        boxes = results[0].boxes
        if boxes is not None and boxes.id is not None:
            for box in boxes:
                ix1, iy1, ix2, iy2 = map(int, box.xyxy[0])
                x1 = int(ix1 / infer_scale) + rx1
                y1 = int(iy1 / infer_scale) + ry1
                x2 = int(ix2 / infer_scale) + rx1
                y2 = int(iy2 / infer_scale) + ry1
                track_id = int(box.id[0])
                conf     = float(box.conf[0])
                cx, cy   = (x1+x2)//2, (y1+y2)//2
                seen_ids.add(track_id)
                raw_boxes.append(dict(x1=x1, y1=y1, x2=x2, y2=y2,
                                      cx=cx, cy=cy, track_id=track_id, conf=conf))

        for tid in list(self._track_consecutive):
            if tid not in seen_ids:
                self._track_consecutive[tid] = 0
                self._track_confirmed[tid]   = False
        for tid in seen_ids:
            self._track_consecutive[tid] = self._track_consecutive.get(tid, 0) + 1
            if self._track_consecutive[tid] >= self.MIN_CONFIRM_FRAMES:
                self._track_confirmed[tid] = True

        for b in raw_boxes:
            tid       = b['track_id']
            confirmed = self._track_confirmed.get(tid, False)
            x1, y1, x2, y2 = b['x1'], b['y1'], b['x2'], b['y2']
            cx, cy    = b['cx'], b['cy']
            conf      = b['conf']

            if confirmed:
                count += 1
                box_list.append(b)

            dx1, dy1 = int(x1*disp_scale), int(y1*disp_scale)
            dx2, dy2 = int(x2*disp_scale), int(y2*disp_scale)
            dcx, dcy = int(cx*disp_scale), int(cy*disp_scale)

            if confirmed:
                color = (0, 255, 0)
                cv2.rectangle(display, (dx1, dy1), (dx2, dy2), color, 2)
                label = f"ID{tid}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                cv2.rectangle(display, (dx1, dy1-th-8), (dx1+tw+4, dy1), color, -1)
                cv2.putText(display, label, (dx1+2, dy1-4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
                cv2.putText(display, f"{conf:.2f}", (dx1, dy2+16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
                cv2.circle(display, (dcx, dcy), 4, color, -1)
            else:
                streak = self._track_consecutive.get(tid, 0)
                cv2.rectangle(display, (dx1, dy1), (dx2, dy2), (0, 200, 255), 1)
                cv2.putText(display, f"?{streak}/{self.MIN_CONFIRM_FRAMES}",
                            (dx1+2, dy1-4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 200, 255), 1)

        self.region_history.append(count)
        if count > self.max_queue_seen:
            self.max_queue_seen = count
        # Cumulative statistics
        current_confirmed_ids = {b['track_id'] for b in box_list}

        new_ids = current_confirmed_ids - self.previous_confirmed_ids
        self.total_unique_people.update(new_ids)

        departed = self.previous_confirmed_ids - current_confirmed_ids
        self.total_served += len(departed)

        self.previous_confirmed_ids = current_confirmed_ids

        # ── ML inference (every ML_INFER_EVERY frames) ────────────────────────
        self._ml_frame_counter += 1
        if self._ml_frame_counter % self.ML_INFER_EVERY == 0:
            features = self.feat_ex.update(box_list)
            ml_result = self.ml.predict(features)
            if ml_result:
                self.feat_ex.set_prev_wait(ml_result['wait_time'])
                self._last_ml_result = ml_result

        return display, count, count, box_list, self._last_ml_result

    def _draw_boxes_on_display(self, disp, box_list, disp_scale):
        color = (0, 255, 0)
        for b in box_list:
            dx1 = int(b['x1'] * disp_scale)
            dy1 = int(b['y1'] * disp_scale)
            dx2 = int(b['x2'] * disp_scale)
            dy2 = int(b['y2'] * disp_scale)
            dcx = int(b['cx'] * disp_scale)
            dcy = int(b['cy'] * disp_scale)
            tid = b['track_id']
            cf  = b['conf']
            cv2.rectangle(disp, (dx1, dy1), (dx2, dy2), color, 2)
            label = f"ID{tid}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(disp, (dx1, dy1-th-8), (dx1+tw+4, dy1), color, -1)
            cv2.putText(disp, label, (dx1+2, dy1-4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
            cv2.putText(disp, f"{cf:.2f}", (dx1, dy2+16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            cv2.circle(disp, (dcx, dcy), 4, color, -1)

    def _update_fps(self):
        now = time.time()
        dt  = now - self.last_time
        self.last_time = now
        if dt > 0:
            self.fps_queue.append(1.0 / dt)
        return float(np.mean(self.fps_queue)) if self.fps_queue else 0.0

    def _draw_hud(self, frame, fps, total, region):
        """Left HUD — YOLO stats."""
        over  = region > self.queue_threshold
        sc    = (0, 0, 255) if over else (0, 255, 0)
        avg   = float(np.mean(self.region_history)) if self.region_history else 0.0
        raw   = len(self._track_consecutive)
        lines = [

            (f"FPS:       {fps:.1f}",                        (0,255,0)),
            (f"Current:   {region} {'[QUEUE!]' if over else '[OK]'}", sc),
            (f"Total In:  {len(self.total_unique_people)}", (255,180,0)),
            (f"Served:    {self.total_served}",             (255,180,0)),
            (f"Raw YOLO:  {raw}",                           (150,150,150)),
            (f"Avg:       {avg:.1f}",                       (255,180,0)),
            (f"Peak:      {self.max_queue_seen}",           (255,180,0)),
                ]
        panel_h = len(lines) * 30 + 14
        ov = frame.copy()
        
        cv2.rectangle(ov, (0, 0), (230, panel_h), (0, 0, 0), -1)
        frame = cv2.addWeighted(ov, 0.5, frame, 0.5, 0)
        for i, (txt, col) in enumerate(lines):
            cv2.putText(frame, txt, (8, 26 + i*30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, col, 2)
    
        return frame

    def _draw_ml_overlay(self, frame, ml_result):
        """
        Top-right overlay showing ML predictions.
        Drawn only when ml_result is not None.
        """
        if ml_result is None:
            if not self.ml.ready:
                # Small hint that ML is inactive
                h, w = frame.shape[:2]
                hint = "ML: no models"
                (tw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
                cv2.putText(frame, hint, (w - tw - 10, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 80, 80), 1)
            return frame

        wait_s    = ml_result['wait_time']
        anomaly   = ml_result['anomaly_score']
        stag_lbl  = ml_result['stagnation_label']
        stagnant  = ml_result['stagnation'] == 1

        # Colour coding
        wait_col   = (0, 255, 0) if wait_s < 60 else ((0, 165, 255) if wait_s < 120 else (0, 0, 255))
        stag_col   = (0, 0, 255) if stagnant else (0, 255, 0)
        anom_col   = (0, 255, 0) if anomaly < 0.4 else ((0, 165, 255) if anomaly < 0.7 else (0, 0, 255))

        wait_m  = int(wait_s // 60)
        wait_ss = int(wait_s % 60)
        wait_str = f"{wait_m}m {wait_ss:02d}s" if wait_m > 0 else f"{int(wait_s)}s"

        lines = [
            ("-- ML Predictions --",  (180, 180, 180)),
            (f"Wait:   ~{wait_str}",  wait_col),
            (f"Status: {stag_lbl}",   stag_col),
            (f"Anomaly: {anomaly:.2f}", anom_col),
        ]

        panel_w = 210
        panel_h = len(lines) * 28 + 14
        h, w = frame.shape[:2]
        x0 = w - panel_w - 4

        ov = frame.copy()
        cv2.rectangle(ov, (x0, 0), (w, panel_h), (0, 0, 0), -1)
        frame = cv2.addWeighted(ov, 0.5, frame, 0.5, 0)

        for i, (txt, col) in enumerate(lines):
            cv2.putText(frame, txt, (x0 + 6, 22 + i*28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.56, col, 1)

        # Anomaly bar (below the text panel)
        bar_y  = panel_h + 4
        bar_x0 = x0
        bar_x1 = w - 4
        bar_w  = bar_x1 - bar_x0
        fill_w = int(bar_w * anomaly)
        bar_col = (0, 255, 0) if anomaly < 0.4 else ((0, 165, 255) if anomaly < 0.7 else (0, 0, 255))
        cv2.rectangle(frame, (bar_x0, bar_y), (bar_x1, bar_y + 6), (40, 40, 40), -1)
        if fill_w > 0:
            cv2.rectangle(frame, (bar_x0, bar_y), (bar_x0 + fill_w, bar_y + 6), bar_col, -1)

        return frame

    def run_video(self, video_path, save_output=False, display=True, frame_skip=2):
        import threading, queue as _queue

        path = Path(video_path)
        if not path.exists():
            logger.error(f"Video not found: {video_path}"); return

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            logger.error(f"Cannot open: {video_path}"); return

        src_fps    = cap.get(cv2.CAP_PROP_FPS) or 25
        orig_w     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frms = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        logger.info(f"Video: {orig_w}x{orig_h} @ {src_fps:.1f} FPS ({total_frms} frames)")

        ret, first = cap.read()
        if not ret:
            logger.error("Cannot read first frame."); cap.release(); return
        self.set_polygon_from_frame(first)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        disp_scale = fit_scale(orig_w, orig_h)
        out_w = int(orig_w * disp_scale)
        out_h = int(orig_h * disp_scale)

        writer = None
        if save_output:
            out_path = f"queue_output_{path.stem}.mp4"
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                     src_fps, (out_w, out_h))
            logger.info(f"Saving to: {out_path}")

        infer_q  = _queue.Queue(maxsize=1)
        result_q = _queue.Queue(maxsize=1)
        stop_evt = threading.Event()

        def yolo_worker():
            while not stop_evt.is_set():
                try:
                    frame = infer_q.get(timeout=0.1)
                except _queue.Empty:
                    continue
                _, count, _, box_list, ml_result = self.process_frame(frame)
                payload = (count, box_list, ml_result)
                try:
                    result_q.put_nowait(payload)
                except _queue.Full:
                    try: result_q.get_nowait()
                    except _queue.Empty: pass
                    result_q.put_nowait(payload)

        yolo_thread = threading.Thread(target=yolo_worker, daemon=True)
        yolo_thread.start()

        frame_count = 0
        last_count  = 0
        last_region = 0
        last_boxes  = []
        last_ml     = None
        _skip       = max(1, frame_skip)

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    logger.info("Video ended."); break

                frame_count += 1

                # Feed every Nth frame to YOLO
                if frame_count % _skip == 0:
                    try:
                        infer_q.put_nowait(frame)
                    except _queue.Full:
                        pass

                # Pull latest result without blocking
                try:
                    last_count, last_boxes, last_ml = result_q.get_nowait()
                    last_region = last_count
                except _queue.Empty:
                    pass

                # Build display frame
                disp = scale_frame(frame, disp_scale)

                # Polygon overlay
                if self.polygon is not None and len(self.polygon) >= 3:
                    poly_disp = (self.polygon * disp_scale).astype(np.int32)
                    ov = disp.copy()
                    cv2.fillPoly(ov, [poly_disp], (0, 255, 255))
                    disp = cv2.addWeighted(ov, 0.18, disp, 0.82, 0)
                    cv2.polylines(disp, [poly_disp], isClosed=True,
                                  color=(0, 255, 255), thickness=2)
                    cv2.putText(disp, "Region",
                                (poly_disp[:,0].min()+4, poly_disp[:,1].min()-8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                # Bounding boxes + HUD + ML overlay
                self._draw_boxes_on_display(disp, last_boxes, disp_scale)
                fps_val = self._update_fps()
                disp    = self._draw_hud(disp, fps_val, last_count, last_region)
                disp    = self._draw_ml_overlay(disp, last_ml)

                if display:
                    show_frame("Queue Monitor", disp)
                if writer:
                    writer.write(disp)

                if frame_count % 30 == 0:
                    pct = frame_count / total_frms * 100 if total_frms else 0
                    ml_str = f"wait={last_ml['wait_time']:.0f}s stag={last_ml['stagnation_label']}" if last_ml else "ML=pending"
                    logger.info(f"  {pct:.1f}%  fps={fps_val:.1f}  region={last_region}  {ml_str}")

                if not IN_COLAB and cv2.waitKey(1) & 0xFF == ord("q"):
                    logger.info("User quit."); break

        finally:
            stop_evt.set()
            yolo_thread.join(timeout=3)
            cap.release()
            if writer: writer.release()
            if display and not IN_COLAB: cv2.destroyAllWindows()
            logger.info("="*60)
            logger.info("DONE")
            logger.info(f"  Frames:      {frame_count}")
            logger.info(f"  Peak region: {self.max_queue_seen}")
            avg = float(np.mean(self.region_history)) if self.region_history else 0
            logger.info(f"  Avg region:  {avg:.1f}")
            logger.info("="*60)

    def run_webcam(self, camera_id=0, display=True, frame_skip=2):
        """
        Threaded webcam loop — YOLO runs in a background thread so the main
        thread never blocks on inference.  Display always shows the latest
        camera frame (no stutter / flicker) while the overlay is updated
        whenever a new inference result arrives.

        frame_skip: how many camera frames to send to YOLO per display frame.
                    Higher = faster display, lower inference rate.
                    0 or 1 = send every frame to YOLO (slowest display).
        """
        import threading, queue as _queue

        cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 60)
        if not cap.isOpened():
            logger.error(f"Cannot open camera {camera_id}"); return

        ret, first = cap.read()
        if not ret:
            logger.error("Cannot read first frame from webcam."); cap.release(); return
        self.set_polygon_from_frame(first)

        orig_h, orig_w = first.shape[:2]
        disp_scale = fit_scale(orig_w, orig_h)
        logger.info(f"Webcam: {orig_w}x{orig_h}  display_scale={disp_scale:.3f}  frame_skip={frame_skip}")

        # ── Background YOLO thread ────────────────────────────────────────────
        infer_q  = _queue.Queue(maxsize=1)   # latest frame to process
        result_q = _queue.Queue(maxsize=1)   # (count, box_list, ml_result)
        stop_evt = threading.Event()

        def yolo_worker():
            while not stop_evt.is_set():
                try:
                    frame = infer_q.get(timeout=0.1)
                except _queue.Empty:
                    continue
                _, count, _, box_list, ml_result = self.process_frame(frame)
                payload = (count, box_list, ml_result)
                try:
                    result_q.put_nowait(payload)
                except _queue.Full:
                    try: result_q.get_nowait()
                    except _queue.Empty: pass
                    result_q.put_nowait(payload)

        yolo_thread = threading.Thread(target=yolo_worker, daemon=True)
        yolo_thread.start()

        frame_count  = 0
        last_count   = 0
        last_region  = 0
        last_boxes   = []
        last_ml      = None
        _skip        = max(1, frame_skip)   # always at least 1

        try:
            while True:
                ret, frame = cap.read()
                if not ret: break

                frame_count += 1

                # Feed every Nth frame to YOLO (frame skipping for performance)
                if frame_count % _skip == 0:
                    try:
                        infer_q.put_nowait(frame)
                    except _queue.Full:
                        pass

                # Pull latest result without blocking
                try:
                    last_count, last_boxes, last_ml = result_q.get_nowait()
                    last_region = last_count
                except _queue.Empty:
                    pass

                # ── Build display (no re-draw flicker) ───────────────────────
                disp = scale_frame(frame, disp_scale)

                # Polygon overlay
                if self.polygon is not None and len(self.polygon) >= 3:
                    poly_disp = (self.polygon * disp_scale).astype(np.int32)
                    ov = disp.copy()
                    cv2.fillPoly(ov, [poly_disp], (0, 255, 255))
                    disp = cv2.addWeighted(ov, 0.18, disp, 0.82, 0)
                    cv2.polylines(disp, [poly_disp], isClosed=True,
                                  color=(0, 255, 255), thickness=2)
                    cv2.putText(disp, "Region",
                                (poly_disp[:,0].min()+4, poly_disp[:,1].min()-8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                # Bounding boxes (from last inference result, scaled to display)
                self._draw_boxes_on_display(disp, last_boxes, disp_scale)

                # HUD + ML overlay
                fps_val = self._update_fps()
                disp    = self._draw_hud(disp, fps_val, last_count, last_region)
                disp    = self._draw_ml_overlay(disp, last_ml)

                if display:
                    show_frame("Queue Monitor", disp)
                    if not IN_COLAB and cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                frame_count_log = frame_count
                if frame_count_log % 60 == 0:
                    logger.info(f"Frames: {frame_count_log}  fps={fps_val:.1f}  region={last_region}")

        finally:
            stop_evt.set()
            yolo_thread.join(timeout=3)
            cap.release()
            if display and not IN_COLAB: cv2.destroyAllWindows()


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Queue Monitor v6 — with ML predictions")
    p.add_argument("--model",           default="yolo11s.pt")
    p.add_argument("--video",           default=None)
    p.add_argument("--conf",            type=float, default=0.15)
    p.add_argument("--iou",             type=float, default=0.45)
    p.add_argument("--queue-threshold", type=int,   default=5)
    p.add_argument("--infer-width",     type=int,   default=640)
    p.add_argument("--confirm-frames",  type=int,   default=3)
    p.add_argument("--models-dir",      default="models",
                   help="Folder containing best_regressor.pkl, best_classifier.pkl, scaler.pkl")
    p.add_argument("--frame-skip",       type=int,   default=2,
                   help="Send every Nth webcam frame to YOLO (default 2). Higher = faster display.")
    p.add_argument("--save",            action="store_true")
    p.add_argument("--no-display",      action="store_true")
    args = p.parse_args()

    monitor = QueueMonitor(
        model_path      = args.model,
        conf_threshold  = args.conf,
        iou_threshold   = args.iou,
        queue_threshold = args.queue_threshold,
        models_dir      = args.models_dir,
    )
    monitor.INFER_W            = args.infer_width
    monitor.MIN_CONFIRM_FRAMES = args.confirm_frames

    display = not args.no_display
    if args.video:
        monitor.run_video(args.video, save_output=args.save, display=display, frame_skip=args.frame_skip)
    else:
        monitor.run_webcam(display=display, frame_skip=args.frame_skip)

if __name__ == "__main__":
    main()