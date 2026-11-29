import cv2
import time
import numpy as np
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# =========================================================
# 설정값
# =========================================================

MODEL_PATH = "face_landmarker.task"

# EAR이 이 값보다 작으면 눈을 감은 것으로 판단
EAR_THRESHOLD = 0.21

# 눈을 감은 상태가 이 시간 이상 지속되면 졸음 경고
DROWSY_TIME = 1.5

# 경고음이 너무 자주 발생하지 않도록 하는 시간
WARNING_INTERVAL = 2.0


# =========================================================
# 눈 landmark index
# =========================================================

# MediaPipe Face Mesh 기준
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]


# =========================================================
# EAR 계산
# =========================================================

def calculate_ear(landmarks, eye_indices):

    p1 = np.array([
        landmarks[eye_indices[0]].x,
        landmarks[eye_indices[0]].y
    ])

    p2 = np.array([
        landmarks[eye_indices[1]].x,
        landmarks[eye_indices[1]].y
    ])

    p3 = np.array([
        landmarks[eye_indices[2]].x,
        landmarks[eye_indices[2]].y
    ])

    p4 = np.array([
        landmarks[eye_indices[3]].x,
        landmarks[eye_indices[3]].y
    ])

    p5 = np.array([
        landmarks[eye_indices[4]].x,
        landmarks[eye_indices[4]].y
    ])

    p6 = np.array([
        landmarks[eye_indices[5]].x,
        landmarks[eye_indices[5]].y
    ])

    # 눈의 세로 길이
    vertical_1 = np.linalg.norm(p2 - p6)
    vertical_2 = np.linalg.norm(p3 - p5)

    # 눈의 가로 길이
    horizontal = np.linalg.norm(p1 - p4)

    # EAR
    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)

    return ear


# =========================================================
# MediaPipe Face Landmarker
# =========================================================

base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False,
    num_faces=1
)

detector = vision.FaceLandmarker.create_from_options(options)


# =========================================================
# 웹캠
# =========================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("웹캠을 열 수 없습니다.")
    exit()


# =========================================================
# 상태 변수
# =========================================================

eyes_closed = False

# 눈을 감기 시작한 시간
eyes_closed_start = None

# 마지막 경고 시간
last_warning_time = 0


# =========================================================
# 메인 루프
# =========================================================

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    # 좌우 반전
    frame = cv2.flip(frame, 1)

    # BGR → RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # MediaPipe Image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # 얼굴 landmark 검출
    result = detector.detect(mp_image)

    # 현재 시간
    current_time = time.time()

    status = "NO FACE"
    warning = False

    # =====================================================
    # 얼굴이 검출된 경우
    # =====================================================

    if result.face_landmarks:

        landmarks = result.face_landmarks[0]

        # EAR 계산
        right_ear = calculate_ear(
            landmarks,
            RIGHT_EYE
        )

        left_ear = calculate_ear(
            landmarks,
            LEFT_EYE
        )

        # 양쪽 눈 EAR 평균
        ear = (right_ear + left_ear) / 2.0


        # =================================================
        # 눈 상태 판단
        # =================================================

        if ear < EAR_THRESHOLD:

            status = "EYES CLOSED"

            # 처음 눈을 감았다면 시간 기록
            if not eyes_closed:

                eyes_closed = True
                eyes_closed_start = current_time

            # 눈을 감은 시간
            closed_duration = (
                current_time - eyes_closed_start
            )

            # =================================================
            # 일정 시간 이상 눈을 감고 있다면 졸음
            # =================================================

            if closed_duration >= DROWSY_TIME:

                status = "DROWSY!"

                # 일정 시간마다 경고
                if (
                    current_time - last_warning_time
                    >= WARNING_INTERVAL
                ):

                    warning = True

                    last_warning_time = current_time

        else:

            status = "EYES OPEN"

            # 눈을 다시 떴으면 초기화
            eyes_closed = False
            eyes_closed_start = None


        # =================================================
        # 화면 표시
        # =================================================

        cv2.putText(
            frame,
            f"EAR: {ear:.3f}",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            status,
            (30, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255) if "DROWSY" in status
            else (0, 255, 0),
            2
        )


        # =================================================
        # 눈 감은 시간 표시
        # =================================================

        if eyes_closed and eyes_closed_start:

            closed_duration = (
                current_time - eyes_closed_start
            )

            cv2.putText(
                frame,
                f"Closed: {closed_duration:.1f}s",
                (30, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )


        # =================================================
        # 졸음 경고
        # =================================================

        if warning:

            cv2.putText(
                frame,
                "!!! WAKE UP !!!",
                (30, 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 0, 255),
                3
            )

            print("WARNING: DRIVER DROWSINESS DETECTED!")


    # =====================================================
    # 얼굴이 검출되지 않은 경우
    # =====================================================

    else:

        eyes_closed = False
        eyes_closed_start = None

        cv2.putText(
            frame,
            "FACE NOT DETECTED",
            (30, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )


    # =====================================================
    # 화면 출력
    # =====================================================

    cv2.imshow(
        "Drowsiness Detection",
        frame
    )


    # ESC → 종료
    if cv2.waitKey(1) & 0xFF == 27:
        break


# =========================================================
# 종료
# =========================================================

cap.release()
cv2.destroyAllWindows()
detector.close()