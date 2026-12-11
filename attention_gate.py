from pathlib import Path
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

NOSE_TIP = 1
LEFT_EYE_OUTER = 33
LEFT_EYE_INNER = 133
RIGHT_EYE_INNER = 362
RIGHT_EYE_OUTER = 263
LEFT_IRIS = 468
RIGHT_IRIS = 473


def _pt2d(landmark, w: int, h: int) -> np.ndarray:
    return np.array([landmark.x * w, landmark.y * h], dtype=np.float64)


def _iris_ratio(lms, outer_idx: int, inner_idx: int, iris_idx: int, w: int, h: int) -> float:
    p_outer = _pt2d(lms[outer_idx], w, h)
    p_inner = _pt2d(lms[inner_idx], w, h)
    p_iris = _pt2d(lms[iris_idx], w, h)

    span = float(np.linalg.norm(p_inner - p_outer))
    if span < 1e-6:
        return 0.5
    axis = (p_inner - p_outer) / span
    ratio = float(np.dot(p_iris - p_outer, axis)) / span
    return float(np.clip(ratio, 0.0, 1.0))


def compute_attention_metrics(lms, w: int, h: int) -> dict[str, float]:
    nose = _pt2d(lms[NOSE_TIP], w, h)
    l_outer = _pt2d(lms[LEFT_EYE_OUTER], w, h)
    r_outer = _pt2d(lms[RIGHT_EYE_OUTER], w, h)
    l_inner = _pt2d(lms[LEFT_EYE_INNER], w, h)
    r_inner = _pt2d(lms[RIGHT_EYE_INNER], w, h)

    # ~1.0 when facing straight ahead; shifts noticeably when turning head left/right
    dist_left = max(float(np.linalg.norm(nose - l_outer)), 1e-6)
    dist_right = max(float(np.linalg.norm(nose - r_outer)), 1e-6)
    yaw_balance = dist_left / dist_right

    # Vertical position of nose relative to eye-corner midpoint, scaled by inter-ocular width
    eye_mid = 0.5 * (l_inner + r_inner)
    eye_width = max(float(np.linalg.norm(r_outer - l_outer)), 1e-6)
    pitch_ratio = float(nose[1] - eye_mid[1]) / eye_width

    gaze_l = _iris_ratio(lms, LEFT_EYE_OUTER, LEFT_EYE_INNER, LEFT_IRIS, w, h)
    gaze_r = _iris_ratio(lms, RIGHT_EYE_OUTER, RIGHT_EYE_INNER, RIGHT_IRIS, w, h)
    gaze_avg = 0.5 * (gaze_l + gaze_r)

    return {
        "yaw_balance": yaw_balance,
        "pitch_ratio": pitch_ratio,
        "gaze": gaze_avg,
    }


def _open_camera(source: int | str) -> cv2.VideoCapture:
    if isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video source: {source}")
    return cap


def run_attention_gate(
    model_path: str | None = None,
    source: int | str = 0,
    away_grace_sec: float = 0.25,
) -> None:
    resolved_model = (
        Path(model_path) if model_path else (Path(__file__).resolve().parent / "face_landmarker.task")
    )
    if not resolved_model.exists():
        raise FileNotFoundError(f"Model file not found at: {resolved_model}")

    # Calibratable straight-ahead reference values
    ref_yaw = 1.0
    ref_pitch = 0.34
    ref_gaze = 0.50

    max_yaw_dev = 0.32      # Allowed deviation around ref_yaw (~1.0)
    max_pitch_dev = 0.14    # Allowed vertical ratio deviation around ref_pitch
    max_gaze_dev = 0.26     # Allowed horizontal iris deviation around ref_gaze (~0.50)

    base_options = python.BaseOptions(model_asset_path=str(resolved_model))
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.4,
        min_face_presence_confidence=0.4,
        min_tracking_confidence=0.4,
    )

    cap = _open_camera(source)
    away_since: float | None = None
    start_time = time.perf_counter()
    last_ts_ms = -1
    empty_reads = 0
    latest_metrics: dict[str, float] | None = None
    window_name = "Attention-Gated Face Detector"

    try:
        with vision.FaceLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    empty_reads += 1
                    if empty_reads > 30:
                        raise RuntimeError("Failed to read frames from camera. Try source=1 if needed.")
                    continue
                empty_reads = 0

                frame = cv2.flip(frame, 1)
                h, w, _ = frame.shape
                now = time.perf_counter()
                timestamp_ms = int((now - start_time) * 1000)
                if timestamp_ms <= last_ts_ms:
                    timestamp_ms = last_ts_ms + 1
                last_ts_ms = timestamp_ms

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                raw_looking = False
                reason = "NO FACE DETECTED"
                bbox = None
                latest_metrics = None

                if result.face_landmarks:
                    lms = result.face_landmarks[0]
                    xs = [lm.x * w for lm in lms]
                    ys = [lm.y * h for lm in lms]
                    bbox = (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))

                    metrics = compute_attention_metrics(lms, w, h)
                    latest_metrics = metrics

                    yaw_ok = abs(metrics["yaw_balance"] - ref_yaw) <= max_yaw_dev
                    pitch_ok = abs(metrics["pitch_ratio"] - ref_pitch) <= max_pitch_dev
                    gaze_ok = abs(metrics["gaze"] - ref_gaze) <= max_gaze_dev

                    if yaw_ok and pitch_ok and gaze_ok:
                        raw_looking = True
                        reason = "ATTENTIVE"
                    elif not yaw_ok:
                        reason = f"REJECTED: HEAD TURNED SIDEWAYS (bal={metrics['yaw_balance']:.2f})"
                    elif not pitch_ok:
                        reason = f"REJECTED: HEAD TILTED UP/DOWN (pit={metrics['pitch_ratio']:.2f})"
                    else:
                        reason = f"REJECTED: EYES LOOKING AWAY (gaze={metrics['gaze']:.2f})"

                if raw_looking:
                    away_since = None
                    accepted = True
                else:
                    if away_since is None:
                        away_since = now
                    accepted = (now - away_since) < away_grace_sec

                status_text = "ACCEPTED" if accepted else "REJECTED (LOOKING AWAY)"
                color = (0, 200, 0) if accepted else (0, 0, 220)

                if bbox is not None:
                    x1, y1, x2, y2 = bbox
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                cv2.putText(frame, f"STATUS: {status_text}", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
                cv2.putText(frame, reason, (14, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2)

                if latest_metrics is not None:
                    hud = (
                        f"Bal: {latest_metrics['yaw_balance']:.2f} | "
                        f"Pit: {latest_metrics['pitch_ratio']:.2f} | "
                        f"Gaze: {latest_metrics['gaze']:.2f} | [c] Calibrate [q] Quit"
                    )
                else:
                    hud = "No face in frame | [c] Calibrate [q] Quit"

                cv2.putText(frame, hud, (14, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)

                cv2.imshow(window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("c") and latest_metrics is not None:
                    ref_yaw = latest_metrics["yaw_balance"]
                    ref_pitch = latest_metrics["pitch_ratio"]
                    ref_gaze = latest_metrics["gaze"]
                    print(f"Calibrated baseline -> bal={ref_yaw:.2f}, pit={ref_pitch:.2f}, gaze={ref_gaze:.2f}")
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_attention_gate(model_path=None, source=0)