import cv2
import mediapipe as mp
import numpy as np
import time

try:
    mp_face_mesh = mp.solutions.face_mesh
except AttributeError:
    from mediapipe.python.solutions import face_mesh as mp_face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=False,
    min_detection_confidence=0.2,
    min_tracking_confidence=0.2
)

model_points = np.array([
    (0.0, 0.0, 0.0),             # Nose tip
    (0.0, -63.6, -12.5),         # Chin
    (-43.3, 32.7, -26.0),        # Left eye corner
    (43.3, 32.7, -26.0),         # Right eye corner
    (-28.9, -28.9, -24.1),       # Left mouth corner
    (28.9, -28.9, -24.1)         # Right mouth corner
], dtype=np.float64)

cap = cv2.VideoCapture(0)

last_valid_pitch = 0.0
last_seen_time = time.time()
writing_mode_active = False

print("[*] Calibrated Engine v4. Press 'q' to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    status = "FOCUSED"
    color = (0, 255, 0)
    yaw = 0.0
    pitch = 0.0
    body_anomaly = False

    if results.multi_face_landmarks:
        last_seen_time = time.time()
        lm = results.multi_face_landmarks[0].landmark
        
        image_points = np.array([
            (lm[1].x * w, lm[1].y * h),
            (lm[152].x * w, lm[152].y * h),
            (lm[33].x * w, lm[33].y * h),
            (lm[263].x * w, lm[263].y * h),
            (lm[61].x * w, lm[61].y * h),
            (lm[291].x * w, lm[291].y * h)
        ], dtype=np.float64)

        focal_length = w
        center = (w / 2, h / 2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1))

        success, rot_vec, trans_vec = cv2.solvePnP(
            model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
        )

        if success:
            rot_mat, _ = cv2.Rodrigues(rot_vec)
            proj_matrix = np.hstack((rot_mat, trans_vec))
            _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)

            raw_pitch = float(euler_angles[0][0])
            raw_yaw = float(euler_angles[1][0])

            # Pitch wrap fix
            if raw_pitch < -90:
                pitch = -(180.0 + raw_pitch)
            elif raw_pitch > 90:
                pitch = 180.0 - raw_pitch
            else:
                pitch = raw_pitch

            yaw = raw_yaw
            last_valid_pitch = pitch

            # Body / Torso Shift Detection:
            # 1. Nose position relative to frame center (x-axis drift)
            nose_norm_x = lm[1].x
            # 2. Jawline width compression (tragus points 234 and 454)
            jaw_width = abs(lm[454].x - lm[234].x)
            face_height = abs(lm[152].y - lm[10].y)
            aspect_ratio = jaw_width / face_height if face_height > 0 else 1.0

            # Jab body side hoti hai, chehra edge par chala jata hai aur aspect ratio squeeze ho jata hai
            if (nose_norm_x < 0.25 or nose_norm_x > 0.75) or (aspect_ratio < 0.65 and abs(yaw) < 15.0):
                body_anomaly = True

            # Classification
            if pitch < -8.0:
                status = "WRITING (HEAD_DOWN)"
                color = (255, 200, 0)
                writing_mode_active = True
            elif abs(yaw) > 24.0 or body_anomaly:
                status = "BODY/HEAD_TURNED_SIDE"
                color = (0, 0, 255)
                writing_mode_active = False
            else:
                status = "FOCUSED"
                color = (0, 255, 0)
                writing_mode_active = False

    else:
        # Extreme Head Down Fallback (Sirf baal dikhna / hair visible)
        time_since_seen = time.time() - last_seen_time
        if writing_mode_active and time_since_seen < 12.0:
            status = "WRITING (DEEP_HEAD_DOWN)"
            color = (255, 200, 0)
        else:
            writing_mode_active = False
            status = "NO_FACE_DETECTED"
            color = (0, 0, 255)

    cv2.putText(frame, f"STATUS: {status}", (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)
    cv2.putText(frame, f"YAW: {yaw:.1f} | PITCH: {pitch:.1f}", (30, 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    cv2.imshow("Exam Calibration v4", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

