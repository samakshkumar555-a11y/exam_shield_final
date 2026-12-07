import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

try:
    import mediapipe as mp
    mp_face_mesh = mp.solutions.face_mesh
except AttributeError:
    from mediapipe.python.solutions import face_mesh as mp_face_mesh

try:
    from database import log_incident
except ImportError:
    def log_incident(**kwargs):
        print(f"[DB-STUB] incident: {kwargs}")


def normalize_angle(a: float) -> float:
    """Fold an Euler angle into [-90, 90] (fixes the ±180 flip from solvePnP)."""
    if a > 90:
        return 180.0 - a
    if a < -90:
        return -180.0 - a
    return a


class VisionEngine:
    # ---- Tunable thresholds -------------------------------------------------
    WINDOW_SEC = 1.5              # sliding window length (time based)
    RED_FRACTION = 24 / 45        # deviated fraction of window -> RED
    AMBER_FRACTION = 8 / 45       # deviated fraction of window -> AMBER
    MIN_WINDOW_COVERAGE = 1.0     # seconds of data needed before RED can fire

    YAW_LIMIT = 22.0              # head-turn limit (deg)
    WRITING_PITCH = -8.0          # pitch below this = head down / writing

    FACE_LOSS_DEBOUNCE = 0.35     # detector flicker debounce (s)
    FACE_ABSENT_TIMEOUT = 4.0     # maximum grace period if motionless (s)
    LOG_COOLDOWN = 4.0            # min seconds between two logged incidents

    # Motion & Presence Thresholds
    MOTION_EXIT_THRESHOLD = 8.0   # Fast movement (standing up / leaving desk)
    PRESENCE_EDGE_MIN = 0.015     # Minimum contours required for student sitting
    PRESENCE_MOTION_MIN = 0.4     # Subtle biological/writing motion

    def __init__(self, desk_id="DESK-04", student_id="STU-042"):
        self.desk_id = desk_id
        self.student_id = student_id

        self.face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.35,
            min_tracking_confidence=0.35,
        )

        self.model_points = np.array([
            (0.0, 0.0, 0.0),             # Nose tip
            (0.0, -63.6, -12.5),         # Chin
            (-43.3, 32.7, -26.0),        # Left eye
            (43.3, 32.7, -26.0),         # Right eye
            (-28.9, -28.9, -24.1),       # Left mouth
            (28.9, -28.9, -24.1),        # Right mouth
        ], dtype=np.float64)
        self.landmark_ids = (1, 152, 33, 263, 61, 291)

        self.window = deque()            # (timestamp, is_deviated)

        # Full-frame Motion Engine
        self.prev_full_gray = None
        self.recent_motion_score = 0.0
        self.exit_motion_detected = False
        self.exit_motion_time = 0.0

        # Desk Presence Features
        self.edge_density = 0.0
        self.desk_motion = 0.0
        self.prev_desk_gray = None

        # State Tracking
        self.writing_mode_active = False
        self.face_missing_since = None

        # Smoothed head pose
        self.yaw_s = 0.0
        self.pitch_s = 0.0
        self.pose_alpha = 0.45

        # Last known states
        self.last_status = "FOCUSED"
        self.last_deviated = False
        self.last_violation_type = "NONE"

        # Incident state
        self.integrity_score = 100
        self.in_violation_state = False
        self.last_log_time = 0.0
        self.latest_telemetry = {}

        # FPS calculation
        self._last_frame_time = None
        self._fps_ema = 0.0

        self._executor = ThreadPoolExecutor(max_workers=1)
        os.makedirs("evidence", exist_ok=True)

    # ------------------------------------------------------------------
    # Motion & Presence Engine
    # ------------------------------------------------------------------
    def _update_motion_and_presence(self, frame):
        h, w = frame.shape[:2]
        small_full = cv2.resize(frame, (320, 240), interpolation=cv2.INTER_AREA)
        gray_full = cv2.GaussianBlur(cv2.cvtColor(small_full, cv2.COLOR_BGR2GRAY), (7, 7), 0)

        # 1. Global Frame Motion Analysis
        if self.prev_full_gray is not None:
            diff = cv2.absdiff(self.prev_full_gray, gray_full)
            motion_val = float(np.mean(diff))
            self.recent_motion_score = 0.6 * self.recent_motion_score + 0.4 * motion_val

            # Sudden high motion indicates standing up or walking away
            if motion_val > self.MOTION_EXIT_THRESHOLD:
                self.exit_motion_detected = True
                self.exit_motion_time = time.time()
        self.prev_full_gray = gray_full

        # Clear exit flag after 3 seconds
        if self.exit_motion_detected and (time.time() - self.exit_motion_time > 3.0):
            self.exit_motion_detected = False

        # 2. Desk Lower-ROI Structural Analysis (Writing / Torso presence)
        roi = frame[int(h * 0.45):h, int(w * 0.20):int(w * 0.80)]
        if roi.size == 0:
            return

        scale = 160.0 / roi.shape[1]
        small_roi = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        gray_roi = cv2.GaussianBlur(cv2.cvtColor(small_roi, cv2.COLOR_BGR2GRAY), (5, 5), 0)

        edges = cv2.Canny(gray_roi, 30, 90)
        self.edge_density = np.count_nonzero(edges) / edges.size

        if self.prev_desk_gray is not None and self.prev_desk_gray.shape == gray_roi.shape:
            self.desk_motion = float(np.mean(cv2.absdiff(self.prev_desk_gray, gray_roi)))
        self.prev_desk_gray = gray_roi

    def is_student_physically_at_desk(self):
        """Verifies if student is physically in chair (edges or subtle breathing/pen motion)."""
        has_structure = self.edge_density > self.PRESENCE_EDGE_MIN
        has_subtle_motion = self.desk_motion > self.PRESENCE_MOTION_MIN or self.recent_motion_score > 0.5
        return has_structure and has_subtle_motion

    # ------------------------------------------------------------------
    # Head Pose Estimation
    # ------------------------------------------------------------------
    def _estimate_pose(self, lm, w, h):
        image_points = np.array(
            [(lm[i].x * w, lm[i].y * h) for i in self.landmark_ids], dtype=np.float64
        )
        camera_matrix = np.array(
            [[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64
        )
        ok, rot_vec, trans_vec = cv2.solvePnP(
            self.model_points, image_points, camera_matrix,
            np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return None

        rot_mat, _ = cv2.Rodrigues(rot_vec)
        proj = np.hstack((rot_mat, trans_vec))
        euler = cv2.decomposeProjectionMatrix(proj)[6]
        pitch = normalize_angle(float(euler[0][0]))
        yaw = normalize_angle(float(euler[1][0]))

        a = self.pose_alpha
        self.pitch_s = a * pitch + (1 - a) * self.pitch_s
        self.yaw_s = a * yaw + (1 - a) * self.yaw_s
        return self.yaw_s, self.pitch_s

    @staticmethod
    def _body_anomaly(lm):
        left = abs(lm[1].x - lm[234].x)
        right = abs(lm[454].x - lm[1].x)
        total = left + right
        if total <= 0.05:
            return False
        ratio = left / total
        return ratio < 0.28 or ratio > 0.72

    # ------------------------------------------------------------------
    # Main Per-Frame Pipeline
    # ------------------------------------------------------------------
    def process_frame(self, frame):
        now = time.time()
        h, w = frame.shape[:2]

        # FPS Tracking
        if self._last_frame_time is not None:
            dt = now - self._last_frame_time
            if dt > 0:
                inst = 1.0 / dt
                self._fps_ema = inst if self._fps_ema == 0 else 0.9 * self._fps_ema + 0.1 * inst
        self._last_frame_time = now

        # Motion & presence update
        self._update_motion_and_presence(frame)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.face_mesh.process(rgb)

        status = "FOCUSED"
        is_deviated = False
        violation_type = "NONE"
        yaw, pitch = self.yaw_s, self.pitch_s

        if results.multi_face_landmarks:
            # ---------------- Case 1: Face Detected ----------------
            self.face_missing_since = None
            self.exit_motion_detected = False

            lm = results.multi_face_landmarks[0].landmark
            pose = self._estimate_pose(lm, w, h)

            if pose is not None:
                yaw, pitch = pose

                if pitch < self.WRITING_PITCH:
                    status = "WRITING"
                    self.writing_mode_active = True
                    is_deviated = False
                else:
                    self.writing_mode_active = False
                    body_turn = self._body_anomaly(lm)
                    if abs(yaw) > self.YAW_LIMIT or body_turn:
                        is_deviated = True
                        violation_type = "BODY_TURN" if body_turn else ("HEAD_LEFT" if yaw < 0 else "HEAD_RIGHT")
            else:
                status, is_deviated, violation_type = (
                    self.last_status, self.last_deviated, self.last_violation_type
                )
        else:
            # ---------------- Case 2: Face Not Visible ----------------
            if self.face_missing_since is None:
                self.face_missing_since = now
            missing_for = now - self.face_missing_since

            # Debounce brief camera flicker
            if missing_for < self.FACE_LOSS_DEBOUNCE:
                status, is_deviated, violation_type = (
                    self.last_status, self.last_deviated, self.last_violation_type
                )
            else:
                student_present = self.is_student_physically_at_desk()

                # A. Student likhte waqt sir neeche kiye hue hai (hair/head texture present)
                if self.writing_mode_active and student_present and not self.exit_motion_detected:
                    status = "WRITING (HEAD_DOWN)"
                    is_deviated = False

                # B. Student uth kar chala gaya (Exit motion hua tha ya desk physically empty hai)
                elif self.exit_motion_detected or not student_present or missing_for > self.FACE_ABSENT_TIMEOUT:
                    status = f"STUDENT_ABSENT ({int(missing_for)}s)"
                    is_deviated = True
                    violation_type = "STUDENT_ABSENT"
                    self.writing_mode_active = False

                # C. Brief disappearance (Pen retrieval / posture adjust)
                else:
                    status = f"SEARCHING/ADJUSTING ({int(missing_for)}s)"
                    is_deviated = False

        # ---------------- Temporal FIFO Window ----------------
        self.window.append((now, is_deviated))
        while self.window and now - self.window[0][0] > self.WINDOW_SEC:
            self.window.popleft()

        n = len(self.window)
        dev_count = sum(1 for _, d in self.window if d)
        fraction = dev_count / n if n else 0.0
        coverage = now - self.window[0][0] if n else 0.0

        traffic_light = {"green": True, "amber": False, "red": False}
        audio_trigger = False

        # Alert Escalation
        if coverage >= self.MIN_WINDOW_COVERAGE and fraction >= self.RED_FRACTION:
            traffic_light = {"green": False, "amber": False, "red": True}
            audio_trigger = True

            if not status.startswith("STUDENT_ABSENT"):
                status = "ALERT"

            if violation_type == "NONE":
                violation_type = self.last_violation_type

            # Log incident with cooldown
            if not self.in_violation_state and (now - self.last_log_time >= self.LOG_COOLDOWN):
                self.in_violation_state = True
                self.last_log_time = now
                self.integrity_score = max(0, self.integrity_score - 10)
                self._record_incident(frame, violation_type, yaw, pitch)

        elif fraction >= self.AMBER_FRACTION and n > 0:
            traffic_light = {"green": False, "amber": True, "red": False}
            if not status.startswith(("STUDENT_ABSENT", "WRITING", "SEARCHING")):
                status = "WARNING"
            self.in_violation_state = False
        else:
            self.in_violation_state = False
            if status.startswith("SEARCHING"):
                traffic_light = {"green": False, "amber": True, "red": False}
            elif not status.startswith("WRITING") and not status.startswith("STUDENT_ABSENT"):
                status = "FOCUSED"
                traffic_light = {"green": True, "amber": False, "red": False}

        # Cache state
        if is_deviated and violation_type != "NONE":
            self.last_violation_type = violation_type
        elif not is_deviated and not status.startswith(("ALERT", "WARNING", "STUDENT_ABSENT")):
            self.last_violation_type = "NONE"

        self.last_status = status
        self.last_deviated = is_deviated

        self.latest_telemetry = {
            "desk_id": self.desk_id,
            "student_id": self.student_id,
            "status": status,
            "violation_type": violation_type,
            "traffic_light": traffic_light,
            "metrics": {
                "yaw": round(yaw, 1),
                "pitch": round(pitch, 1),
                "motion": round(self.recent_motion_score, 1),
                "fps": round(self._fps_ema, 1),
                "anomaly_ratio": round(fraction, 2),
            },
            "integrity_score": self.integrity_score,
            "audio_alert_trigger": audio_trigger,
        }
        return frame

    # ------------------------------------------------------------------
    # Async Evidence Recorder
    # ------------------------------------------------------------------
    def _record_incident(self, frame, violation_type, yaw, pitch):
        snapshot = frame.copy()
        desk_id, student_id = self.desk_id, self.student_id
        duration = self.WINDOW_SEC
        yaw_r, pitch_r = round(yaw, 1), round(pitch, 1)

        def job():
            try:
                ts = time.strftime("%Y%m%d_%H%M%S")
                path = os.path.join("evidence", f"{desk_id}_{ts}.jpg")
                cv2.imwrite(path, snapshot)
                log_incident(
                    desk_id=desk_id,
                    student_id=student_id,
                    violation_type=violation_type,
                    yaw=yaw_r,
                    pitch=pitch_r,
                    duration=duration,
                    snapshot_path=path,
                )
            except Exception as e:
                print(f"[!] Failed to record incident: {e}")

        self._executor.submit(job)

    def close(self):
        self._executor.shutdown(wait=True)
        self.face_mesh.close()


# ---------------------------------------------------------------------------
# Standalone Test Runner
# ---------------------------------------------------------------------------
def pick_color(traffic, status):
    if traffic.get("red") or "ALERT" in status or "STUDENT_ABSENT" in status:
        return (0, 0, 255)
    if traffic.get("amber") or "SEARCHING" in status or "WARNING" in status:
        return (0, 215, 255)
    if "WRITING" in status:
        return (255, 200, 0)
    return (0, 255, 0)


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[!] Could not open camera.")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    engine = VisionEngine()
    print("[*] Vision Engine running. Press 'q' on video window to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = engine.process_frame(frame)
            t = engine.latest_telemetry
            m = t.get("metrics", {})
            status = t.get("status", "FOCUSED")
            color = pick_color(t.get("traffic_light", {}), status)

            # Draw HUD
            cv2.rectangle(frame, (15, 15), (550, 130), (20, 20, 20), -1)
            cv2.rectangle(frame, (15, 15), (550, 130), color, 2)
            cv2.putText(frame, f"STATUS: {status}", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)
            cv2.putText(frame,
                        f"Yaw: {m.get('yaw', 0):.1f} | Pitch: {m.get('pitch', 0):.1f} "
                        f"| Score: {t.get('integrity_score', 100)}%",
                        (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.putText(frame,
                        f"Motion: {m.get('motion', 0):.1f} | Type: {t.get('violation_type', 'NONE')} "
                        f"| FPS: {m.get('fps', 0)}",
                        (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

            cv2.imshow("Vision-Guard Engine", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        engine.close()


if __name__ == "__main__":
    main()