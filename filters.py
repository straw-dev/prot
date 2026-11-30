"""
태권도 옆차기 평가용 MediaPipe 관절 좌표 보정 필터 모음
  - raw    : 필터 없음 (비교 기준)
  - ma     : 이동평균 필터
  - iqr    : IQR 이상치 제거 필터
  - kalman : 칼만 필터 (등속도 모델)

사용 예)
  python taekwondo_filters.py --video kick.mp4 --out result.csv --show
필요 패키지: pip install mediapipe opencv-python numpy
"""
import argparse
import csv
from collections import deque
import numpy as np

# ---------------------------------------------------------------------------
# 1. 추출할 관절 (MediaPipe Pose 인덱스)
#    ※ MediaPipe에는 '발등' 랜드마크가 없어서 발목(ankle)과 발끝(foot_index)의
#      중점을 '발등(INSTEP)'으로 사용합니다. (필터링 후 계산)
# ---------------------------------------------------------------------------
LANDMARKS = {
    "L_HIP": 23, "R_HIP": 24,
    "L_KNEE": 25, "R_KNEE": 26,
    "L_ANKLE": 27, "R_ANKLE": 28,
    "L_HEEL": 29, "R_HEEL": 30,
    "L_FOOT_INDEX": 31, "R_FOOT_INDEX": 32,   # 발끝
}
MODES = ["raw", "ma", "iqr", "kalman"]


# ---------------------------------------------------------------------------
# 2. 필터 구현 (모두 프레임 단위 update(p, vis) 인터페이스)
#    p: np.array([x, y, z]), vis: MediaPipe visibility (0~1)
#    p가 None(검출 실패)이면 마지막 값을 유지(칼만은 예측값 사용)
# ---------------------------------------------------------------------------
class PassThrough:
    """필터 없음"""
    def __init__(self):
        self.last = None

    def update(self, p, vis=1.0):
        if p is not None:
            self.last = np.asarray(p, dtype=float)
        return self.last


class MovingAverageFilter:
    """이동평균 필터: 최근 window개 프레임 평균"""
    def __init__(self, window=5):
        self.buf = deque(maxlen=window)
        self.last = None

    def update(self, p, vis=1.0):
        if p is None:
            return self.last
        self.buf.append(np.asarray(p, dtype=float))
        self.last = np.mean(self.buf, axis=0)
        return self.last


class IQRFilter:
    """
    IQR 이상치 필터 (슬라이딩 윈도우, 축별 처리)
    - 최근 window개 값의 Q1, Q3로 [Q1 - k*IQR, Q3 + k*IQR] 범위 계산
    - 새 값이 범위를 벗어난 축은 윈도우의 중앙값으로 대체
    - min_iqr: 정지 구간에서 IQR이 0에 가까워져 정상 움직임까지 제거되는 것을 방지
    - 버퍼에는 원본 값을 넣음 (사분위수는 이상치에 강건하고, 빠른 실제 동작이
      계속 이상치로 판정되어 필터가 멈추는 현상을 방지)
    """
    def __init__(self, window=15, k=1.5, min_samples=5, min_iqr=0.01):
        self.buf = deque(maxlen=window)
        self.k = k
        self.min_samples = min_samples
        self.min_iqr = min_iqr
        self.last = None

    def update(self, p, vis=1.0):
        if p is None:
            return self.last
        p = np.asarray(p, dtype=float)
        out = p.copy()
        if len(self.buf) >= self.min_samples:
            arr = np.array(self.buf)
            q1, q3 = np.percentile(arr, [25, 75], axis=0)
            iqr = np.maximum(q3 - q1, self.min_iqr)
            lo, hi = q1 - self.k * iqr, q3 + self.k * iqr
            outlier = (p < lo) | (p > hi)
            out = np.where(outlier, np.median(arr, axis=0), p)
        self.buf.append(p)
        self.last = out
        return out


class KalmanFilter3D:
    """
    칼만 필터 (등속도 모델)
      상태  x = [px, py, pz, vx, vy, vz]
      관측  z = [px, py, pz]
    - accel_std : 가속도 표준편차 → 클수록 빠른 움직임에 잘 따라가고(노이즈 많음),
                  작을수록 부드럽지만 지연됨. 발차기처럼 빠른 동작은 크게 설정.
    - meas_std  : 관측 노이즈 표준편차 → 클수록 MediaPipe 값을 덜 신뢰(더 부드러움)
    - visibility가 낮은 관절은 관측 노이즈를 키워 자동으로 덜 신뢰
    """
    def __init__(self, dt=1 / 30, accel_std=5.0, meas_std=0.01):
        self.dt = dt
        self.meas_var = meas_std ** 2
        q = accel_std ** 2
        I = np.eye(3)
        self.F = np.block([[I, dt * I], [np.zeros((3, 3)), I]])
        self.H = np.hstack([I, np.zeros((3, 3))])
        self.Q = q * np.block([[dt ** 4 / 4 * I, dt ** 3 / 2 * I],
                               [dt ** 3 / 2 * I, dt ** 2 * I]])
        self.x = None
        self.P = None

    def update(self, p, vis=1.0):
        if self.x is None:
            if p is None:
                return None
            self.x = np.hstack([np.asarray(p, float), np.zeros(3)])
            self.P = np.eye(6) * 1.0
            return self.x[:3].copy()

        # 예측 단계
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

        # 보정 단계 (검출 실패 시 예측값만 사용)
        if p is not None:
            R = np.eye(3) * self.meas_var / max(float(vis), 0.05)
            z = np.asarray(p, float)
            S = self.H @ self.P @ self.H.T + R
            K = self.P @ self.H.T @ np.linalg.inv(S)
            self.x = self.x + K @ (z - self.H @ self.x)
            self.P = (np.eye(6) - K @ self.H) @ self.P
        return self.x[:3].copy()


def make_filter(mode, fps):
    if mode == "raw":
        return PassThrough()
    if mode == "ma":
        return MovingAverageFilter(window=5)
    if mode == "iqr":
        return IQRFilter(window=15, k=1.5)
    if mode == "kalman":
        return KalmanFilter3D(dt=1.0 / fps, accel_std=5.0, meas_std=0.01)
    raise ValueError(mode)


# ---------------------------------------------------------------------------
# 3. 관절 전체에 필터를 적용하는 묶음
# ---------------------------------------------------------------------------
class FilterBank:
    def __init__(self, mode, fps):
        self.filters = {name: make_filter(mode, fps) for name in LANDMARKS}

    def update(self, raw):
        """raw: {name: (np.array([x,y,z]), visibility)} 또는 None(검출 실패)"""
        out = {}
        for name, f in self.filters.items():
            item = raw.get(name) if raw else None
            val = f.update(*item) if item is not None else f.update(None)
            if val is not None:
                out[name] = val
        # 발등 = 발목과 발끝의 중점 (필터링된 값으로 계산)
        for s in ("L", "R"):
            if f"{s}_ANKLE" in out and f"{s}_FOOT_INDEX" in out:
                out[f"{s}_INSTEP"] = (out[f"{s}_ANKLE"] + out[f"{s}_FOOT_INDEX"]) / 2
        return out


# ---------------------------------------------------------------------------
# 4. MediaPipe 영상 처리
#    smooth_landmarks=False : MediaPipe 내장 스무딩을 꺼서 필터 효과를 공정하게 비교
# ---------------------------------------------------------------------------
def run_video(video_path, out_csv, modes=MODES, show=False, show_mode="kalman"):
    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    banks = {m: FilterBank(m, fps) for m in modes}

    pose = mp.solutions.pose.Pose(
        static_image_mode=False, model_complexity=1, smooth_landmarks=False,
        min_detection_confidence=0.5, min_tracking_confidence=0.5)

    rows, frame_idx = [], 0
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        raw = None
        if res.pose_landmarks:
            lms = res.pose_landmarks.landmark
            raw = {n: (np.array([lms[i].x, lms[i].y, lms[i].z]), lms[i].visibility)
                   for n, i in LANDMARKS.items()}

        results = {m: banks[m].update(raw) for m in modes}
        t = frame_idx / fps
        for m, pts in results.items():
            for name, p in pts.items():
                rows.append([frame_idx, round(t, 4), m, name,
                             float(p[0]), float(p[1]), float(p[2])])

        if show and show_mode in results:
            h, w = frame.shape[:2]
            for p in results.get("raw", {}).values():          # 빨강: 원본
                cv2.circle(frame, (int(p[0] * w), int(p[1] * h)), 4, (0, 0, 255), -1)
            for p in results[show_mode].values():              # 초록: 보정
                cv2.circle(frame, (int(p[0] * w), int(p[1] * h)), 4, (0, 255, 0), -1)
            cv2.imshow("taekwondo (red=raw, green=filtered)", frame)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC
                break
        frame_idx += 1

    cap.release()
    pose.close()
    if show:
        cv2.destroyAllWindows()

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_s", "mode", "landmark", "x", "y", "z"])
        w.writerows(rows)
    print(f"{frame_idx}프레임 처리 완료 → {out_csv}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="filtered_landmarks.csv")
    ap.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--show_mode", default="kalman", choices=MODES)
    a = ap.parse_args()
    run_video(a.video, a.out, a.modes, a.show, a.show_mode)