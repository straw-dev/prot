"""
[칼만 필터] 태권도 옆차기 분석
  1) 영상 선택  2) MediaPipe 좌표 추출  3) 칼만 필터 적용
  4) 발차기 최고점 5개 탐지  5) 최고점 프레임의 좌표 표 저장  6) 필터 전/후 그래프

실행: python kalman_filter.py          (영상 선택 창이 열림)
      python kalman_filter.py --video kick.mp4 --foot right --no_show
필요 패키지: pip install mediapipe opencv-python numpy pandas scipy matplotlib openpyxl
"""
import numpy as np

FILTER_NAME = "칼만"
FILTER_COLOR = "tab:purple"


class KalmanFilter3D:
    """
    칼만 필터 (등속도 모델)
      상태 x = [px, py, pz, vx, vy, vz],  관측 z = [px, py, pz]
    - accel_std : 가속도 표준편차. 클수록 빠른 움직임을 잘 따라가고(덜 부드러움),
                  작을수록 부드럽지만 지연됨. 발차기는 빠르므로 크게 설정.
    - meas_std  : 관측 노이즈 표준편차. 클수록 MediaPipe 값을 덜 신뢰(더 부드러움).
    - visibility가 낮은 관절은 관측 노이즈를 키워 자동으로 덜 신뢰.
    - 검출 실패 프레임은 예측값 사용, max_miss 프레임 넘게 연속 실패하면 초기화.
    """
    def __init__(self, dt=1 / 30, accel_std=20.0, meas_std=0.01, max_miss=15):
        self.meas_var = meas_std ** 2
        self.max_miss = max_miss
        q = accel_std ** 2
        I = np.eye(3)
        self.F = np.block([[I, dt * I], [np.zeros((3, 3)), I]])
        self.H = np.hstack([I, np.zeros((3, 3))])
        self.Q = q * np.block([[dt ** 4 / 4 * I, dt ** 3 / 2 * I],
                               [dt ** 3 / 2 * I, dt ** 2 * I]])
        self.x, self.P, self.miss = None, None, 0

    def update(self, p, vis=1.0):
        if self.x is None:
            if p is None:
                return None
            self.x = np.hstack([np.asarray(p, float), np.zeros(3)])
            self.P = np.eye(6)
            return self.x[:3].copy()

        # 예측
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

        if p is None:
            self.miss += 1
            if self.miss > self.max_miss:
                self.x = None
                return None
            return self.x[:3].copy()

        # 보정
        self.miss = 0
        R = np.eye(3) * self.meas_var / max(float(vis), 0.05)
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(p, float) - self.H @ self.x)
        self.P = (np.eye(6) - K @ self.H) @ self.P
        return self.x[:3].copy()


def build_filter(fps):
    return KalmanFilter3D(dt=1.0 / fps, accel_std=20.0, meas_std=0.01)


# =============================================================================
#  여기부터는 3개 필터 파일이 동일한 공통 코드입니다.
#  (영상 선택 → MediaPipe 추출 → 필터 적용 → 최고점 탐지 → 표/그래프 저장)
# =============================================================================
import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy.signal import find_peaks

N_KICKS = 5          # 영상 속 발차기 횟수
FRAME_OFFSET = 0     # 프레임 번호 시작값: OpenCV 기준 0부터. 1부터 세고 싶으면 1로 변경

# 추출할 관절 (MediaPipe Pose 인덱스) - 표에 나오는 순서
ORDER = ["LEFT_ANKLE", "RIGHT_ANKLE", "LEFT_FOOT_INDEX", "RIGHT_FOOT_INDEX",
         "LEFT_KNEE", "RIGHT_KNEE"]
LANDMARK_IDX = {"LEFT_KNEE": 25, "RIGHT_KNEE": 26, "LEFT_ANKLE": 27, "RIGHT_ANKLE": 28,
                "LEFT_FOOT_INDEX": 31, "RIGHT_FOOT_INDEX": 32}
KOR = {"LEFT_ANKLE": "왼쪽발목", "RIGHT_ANKLE": "오른쪽발목",
       "LEFT_FOOT_INDEX": "왼쪽발가락", "RIGHT_FOOT_INDEX": "오른쪽발가락",
       "LEFT_KNEE": "왼쪽무릎", "RIGHT_KNEE": "오른쪽무릎"}
IDX = {n: i for i, n in enumerate(ORDER)}


def setup_korean_font():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for c in ["Malgun Gothic", "AppleGothic", "NanumGothic", "NanumBarunGothic",
              "Noto Sans CJK KR", "Noto Sans KR"]:
        if c in installed:
            plt.rcParams["font.family"] = c
            break
    plt.rcParams["axes.unicode_minus"] = False


# ----------------------------------------------------------------------------
# 1. 영상 불러오기 (파일 선택 창)
# ----------------------------------------------------------------------------
def select_video():
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askopenfilename(
            title="발차기 영상을 선택하세요",
            filetypes=[("영상 파일", "*.mp4 *.avi *.mov *.mkv *.wmv"), ("모든 파일", "*.*")])
        root.destroy()
    except Exception:
        path = input("영상 파일 경로를 입력하세요: ").strip().strip('"')
    if not path:
        sys.exit("영상이 선택되지 않았습니다.")
    return path


# ----------------------------------------------------------------------------
# 2. MediaPipe Pose로 영상 전체의 좌표 추출 (필터 적용 전 원본)
#    smooth_landmarks=False : MediaPipe 내장 스무딩을 꺼서 필터 효과만 확인
# ----------------------------------------------------------------------------
def extract_landmarks(video_path):
    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"영상을 열 수 없습니다: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = [LANDMARK_IDX[n] for n in ORDER]
    raw_list, vis_list = [], []

    with mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1,
                                smooth_landmarks=False,
                                min_detection_confidence=0.5,
                                min_tracking_confidence=0.5) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_landmarks:
                lm = res.pose_landmarks.landmark
                raw_list.append([[lm[i].x, lm[i].y, lm[i].z] for i in idxs])
                vis_list.append([lm[i].visibility for i in idxs])
            else:  # 사람 검출 실패 프레임
                raw_list.append(np.full((len(idxs), 3), np.nan))
                vis_list.append(np.zeros(len(idxs)))
            if len(raw_list) % 100 == 0:
                print(f"  좌표 추출 중... {len(raw_list)}/{total} 프레임")
    cap.release()
    print(f"좌표 추출 완료: {len(raw_list)}프레임, {fps:.2f}fps")
    return np.array(raw_list, float), np.array(vis_list, float), fps


# ----------------------------------------------------------------------------
# 3. 영상 전체에 필터 적용
# ----------------------------------------------------------------------------
def apply_filter(raw, vis, fps):
    T, K, _ = raw.shape
    out = np.full_like(raw, np.nan)
    for k in range(K):
        f = build_filter(fps)          # 관절마다 독립된 필터 사용
        for t in range(T):
            p = None if np.isnan(raw[t, k, 0]) else raw[t, k].copy()
            val = f.update(p, vis[t, k])
            if val is not None:
                out[t, k] = val
    return out


# ----------------------------------------------------------------------------
# 4. 발차기 최고점 탐지
#    발 높이 h = 1 - y  (MediaPipe y는 아래로 갈수록 커지므로 뒤집음)
# ----------------------------------------------------------------------------
def interp_nan(a):
    a = np.asarray(a, float).copy()
    ok = ~np.isnan(a)
    if ok.sum() == 0:
        sys.exit("사람이 검출된 프레임이 없습니다.")
    idx = np.arange(len(a))
    a[~ok] = np.interp(idx[~ok], idx[ok], a[ok])
    return a


def choose_foot(filt, point, foot_arg):
    """차는 발 결정: 움직임(높이 변화폭)이 더 큰 쪽"""
    if foot_arg in ("left", "right"):
        return foot_arg
    spans = {}
    for side in ("LEFT", "RIGHT"):
        y = interp_nan(filt[:, IDX[f"{side}_{point}"], 1])
        spans[side] = np.percentile(y, 95) - np.percentile(y, 5)
    return "left" if spans["LEFT"] >= spans["RIGHT"] else "right"


def detect_peaks(h, fps, n_kicks):
    """prominence 기준을 점점 낮추며 n_kicks개 이상 찾고, 두드러진 순으로 n_kicks개 선택"""
    span = h.max() - h.min()
    dist = max(1, int(fps * 0.5))
    peaks, props = np.array([], int), {}
    for frac in (0.30, 0.20, 0.12, 0.08, 0.05, 0.03):
        peaks, props = find_peaks(h, prominence=span * frac, distance=dist)
        if len(peaks) >= n_kicks:
            break
    if len(peaks) > n_kicks:
        top = np.argsort(props["prominences"])[::-1][:n_kicks]
        peaks = np.sort(peaks[top])
    if len(peaks) < n_kicks:
        print(f"[경고] 발차기 최고점이 {len(peaks)}개만 검출되었습니다 (목표 {n_kicks}개).")
    return peaks


# ----------------------------------------------------------------------------
# 5. 표 만들기
# ----------------------------------------------------------------------------
def build_table(data, peaks, fps, prefix, raw_peaks=None):
    rows = []
    for i, p in enumerate(peaks, 1):
        fr = int(p + FRAME_OFFSET)
        row = {"이름": f"{prefix}_최고점{i}({fr})", "프레임": fr,
               "시간(초)": round(p / fps, 3)}
        if raw_peaks is not None:
            row["원본 최고점 프레임"] = int(raw_peaks[i - 1] + FRAME_OFFSET)
            row["프레임 차이(필터-원본)"] = int(p - raw_peaks[i - 1])
        for name in ORDER:
            for ax, c in enumerate("xyz"):
                row[f"{KOR[name]}_{c}"] = round(float(data[p, IDX[name], ax]), 5)
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 6. 그래프 (필터 적용 전 vs 후, 발 최고점 기준)
# ----------------------------------------------------------------------------
def plot_overall(h_raw, h_f, peaks, raw_peaks, title, ylabel, path):
    x = np.arange(len(h_raw)) + FRAME_OFFSET
    fig, ax = plt.subplots(figsize=(15, 5.5))
    ax.plot(x, h_raw, color="gray", alpha=0.65, lw=1, label="필터 적용 전 (원본)")
    ax.plot(x, h_f, color=FILTER_COLOR, lw=2, label=f"{FILTER_NAME} 필터 적용 후")
    ax.scatter(raw_peaks + FRAME_OFFSET, h_raw[raw_peaks], marker="x", color="black",
               s=70, zorder=5, label="원본 최고점")
    ax.scatter(peaks + FRAME_OFFSET, h_f[peaks], marker="*", color="red", s=170,
               zorder=6, label="필터 최고점")
    for i, p in enumerate(peaks, 1):
        ax.annotate(f"{i}\n({p + FRAME_OFFSET})", (p + FRAME_OFFSET, h_f[p]),
                    textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9)
    ax.set_xlabel("프레임")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.margins(y=0.15)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def plot_each(h_raw, h_f, peaks, raw_peaks, fps, title, ylabel, path):
    k = len(peaks)
    ncols = min(k, 3)
    nrows = int(np.ceil(k / ncols))
    half = max(10, int(round(fps * 0.5)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4 * nrows), squeeze=False)
    for i, (p, rp) in enumerate(zip(peaks, raw_peaks)):
        ax = axes[i // ncols][i % ncols]
        lo, hi = max(0, p - half), min(len(h_raw), p + half + 1)
        x = np.arange(lo, hi) + FRAME_OFFSET
        ax.plot(x, h_raw[lo:hi], color="gray", alpha=0.7, lw=1.2, label="원본")
        ax.plot(x, h_f[lo:hi], color=FILTER_COLOR, lw=2, label=f"{FILTER_NAME} 적용 후")
        ax.scatter([rp + FRAME_OFFSET], [h_raw[rp]], marker="x", color="black", s=70, zorder=5)
        ax.scatter([p + FRAME_OFFSET], [h_f[p]], marker="*", color="red", s=170, zorder=6)
        ax.set_title(f"최고점{i + 1}: 원본 {rp + FRAME_OFFSET} → 필터 {p + FRAME_OFFSET}"
                     f" ({p - rp:+d}프레임)", fontsize=10)
        ax.set_xlabel("프레임")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        if i == 0:
            ax.legend(loc="lower right", fontsize=8)
    for j in range(k, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig

def save_peak_frames(video_path, peaks, out_dir, prefix):
    import cv2
    import mediapipe as mp

    mp_pose = mp.solutions.pose
    mp_draw = mp.solutions.drawing_utils
    mp_style = mp.solutions.drawing_styles

    targets = {int(p): i for i, p in enumerate(peaks, 1)}   # {프레임: 발차기 번호}
    last = max(targets)
    os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    with mp_pose.Pose(static_image_mode=False, model_complexity=1,
                      smooth_landmarks=False,
                      min_detection_confidence=0.5,
                      min_tracking_confidence=0.5) as pose:
        idx = 0
        while idx <= last:
            ok, frame = cap.read()
            if not ok:
                break
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if idx in targets:
                n = targets[idx]
                img = frame.copy()
                if res.pose_landmarks:
                    mp_draw.draw_landmarks(
                        img, res.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=mp_style.get_default_pose_landmarks_style())
                # cv2.putText는 한글이 깨지므로 영문으로 표기
                cv2.putText(img, f"Peak {n} / Frame {idx + FRAME_OFFSET}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
                name = f"{prefix}_최고점{n}({idx + FRAME_OFFSET}).png"
                # 한글 경로에서도 저장되도록 imwrite 대신 imencode 사용
                _, buf = cv2.imencode(".png", img)
                buf.tofile(os.path.join(out_dir, name))
            idx += 1
    cap.release()
    print(f"최고점 프레임 이미지 저장 완료 → {out_dir}")

# ----------------------------------------------------------------------------
# 왼쪽 발목 그래프 (오른쪽 발목과 비교해서 좌우 뒤바뀜 여부 확인용)
#  1) 전체 구간: 왼쪽 발목 원본 vs 필터 적용 후 / 왼쪽 vs 오른쪽 발목(원본)
#  2) 발차기별 확대: 최고점 주변에서 왼쪽·오른쪽 발목 비교
# ----------------------------------------------------------------------------
def plot_left_ankle(raw, filt, peaks, fps, base):
    L, R = IDX["LEFT_ANKLE"], IDX["RIGHT_ANKLE"]
    hL_raw = 1.0 - interp_nan(raw[:, L, 1])
    hL_f = 1.0 - interp_nan(filt[:, L, 1])
    hR_raw = 1.0 - interp_nan(raw[:, R, 1])
    n = len(hL_raw)
    x = np.arange(n) + FRAME_OFFSET
    ylabel = "발목 높이 (1 - y)"

    # ---- 1) 전체 구간 ----
    fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 9), sharex=True)
    ax1.plot(x, hL_raw, color="gray", alpha=0.7, lw=1, label="왼쪽 발목 - 원본")
    ax1.plot(x, hL_f, color=FILTER_COLOR, lw=2, label=f"왼쪽 발목 - {FILTER_NAME} 적용 후")
    ax1.set_title(f"[{FILTER_NAME}] 왼쪽 발목 높이: 필터 적용 전/후")
    ax2.plot(x, hL_raw, color="tab:orange", lw=1.3, label="왼쪽 발목 (원본)")
    ax2.plot(x, hR_raw, color="dimgray", lw=1.3, label="오른쪽 발목 (원본)")
    ax2.set_title("왼쪽 vs 오른쪽 발목 (원본) - 좌우 뒤바뀜 확인용")
    for ax in (ax1, ax2):
        for p in peaks:                       # 최고점 프레임 표시
            ax.axvline(p + FRAME_OFFSET, color="red", ls=":", alpha=0.5)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right")
    ax2.set_xlabel("프레임")
    fig1.tight_layout()
    fig1.savefig(base + "_그래프_왼발목.png", dpi=150)

    # ---- 2) 발차기별 확대 ----
    k = len(peaks)
    ncols = min(k, 3)
    nrows = int(np.ceil(k / ncols))
    half = max(10, int(round(fps * 0.5)))
    fig2, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4 * nrows), squeeze=False)
    for i, p in enumerate(peaks):
        ax = axes[i // ncols][i % ncols]
        lo, hi = max(0, p - half), min(n, p + half + 1)
        xs = np.arange(lo, hi) + FRAME_OFFSET
        ax.plot(xs, hL_raw[lo:hi], color="tab:orange", lw=1.5, label="왼쪽 발목 (원본)")
        ax.plot(xs, hR_raw[lo:hi], color="dimgray", lw=1.5, label="오른쪽 발목 (원본)")
        ax.plot(xs, hL_f[lo:hi], color=FILTER_COLOR, lw=2, ls="--",
                label=f"왼쪽 발목 ({FILTER_NAME})")
        ax.axvline(p + FRAME_OFFSET, color="red", ls=":", alpha=0.6)
        ax.set_title(f"최고점{i + 1} (프레임 {p + FRAME_OFFSET}) 주변", fontsize=10)
        ax.set_xlabel("프레임")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        if i == 0:
            ax.legend(loc="lower right", fontsize=8)
    for j in range(k, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    fig2.suptitle(f"[{FILTER_NAME}] 발차기별 왼쪽/오른쪽 발목 비교", fontsize=13)
    fig2.tight_layout()
    fig2.savefig(base + "_그래프_왼발목_최고점별.png", dpi=150)
    return fig1, fig2


# ----------------------------------------------------------------------------
# 전체 분석 흐름
# ----------------------------------------------------------------------------
def run_analysis(raw, vis, fps, out_dir, stem, foot_arg="auto", point="ANKLE",
                 n_kicks=N_KICKS, show=True, video_path=None):
    setup_korean_font()
    os.makedirs(out_dir, exist_ok=True)

    print(f"[{FILTER_NAME}] 필터 적용 중...")
    filt = apply_filter(raw, vis, fps)

    foot = choose_foot(filt, point, foot_arg)
    foot_label = "왼발" if foot == "left" else "오른발"
    key = IDX[f"{foot.upper()}_{point}"]
    point_label = "발목" if point == "ANKLE" else "발가락"
    print(f"차는 발: {foot_label}, 기준 관절: {point_label}")

    h_raw = 1.0 - interp_nan(raw[:, key, 1])
    h_f = 1.0 - interp_nan(filt[:, key, 1])

    peaks = detect_peaks(h_f, fps, n_kicks)
    if len(peaks) == 0:
        sys.exit("발차기 최고점을 찾지 못했습니다.")
    win = max(5, int(round(fps * 0.3)))
    raw_peaks = np.array([max(0, p - win) + int(np.argmax(h_raw[max(0, p - win):p + win + 1]))
                          for p in peaks])
    if video_path:
            save_peak_frames(video_path, peaks, os.path.join(out_dir, "최고점_프레임"), FILTER_NAME)
    

    # 표 (필터 적용 후 좌표 + 비교용 원본 좌표)
    table_f = build_table(filt, peaks, fps, FILTER_NAME, raw_peaks)
    table_r = build_table(raw, peaks, fps, "원본")
    base = os.path.join(out_dir, f"{stem}_{FILTER_NAME}")
    table_f.to_csv(base + "_표.csv", index=False, encoding="utf-8-sig")
    table_r.to_csv(base + "_원본좌표.csv", index=False, encoding="utf-8-sig")
    try:
        with pd.ExcelWriter(base + "_표.xlsx") as w:
            table_f.to_excel(w, sheet_name=f"{FILTER_NAME}_필터적용후", index=False)
            table_r.to_excel(w, sheet_name="원본(같은프레임)", index=False)
    except Exception as e:
        print(f"(엑셀 저장 생략: {e} / CSV는 저장되었습니다)")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    print("\n===== 최고점 프레임의 좌표 (필터 적용 후) =====")
    print(table_f.to_string(index=False))

    # 그래프
    ylabel = f"{point_label} 높이 (1 − y)"
    t1 = f"[{FILTER_NAME}] 필터 적용 전/후 {foot_label} {point_label} 높이 (발차기 {len(peaks)}회)"
    t2 = f"[{FILTER_NAME}] 발차기별 최고점 비교 ({foot_label} {point_label})"
    fig1 = plot_overall(h_raw, h_f, peaks, raw_peaks, t1, ylabel, base + "_그래프_전체.png")
    fig2 = plot_each(h_raw, h_f, peaks, raw_peaks, fps, t2, ylabel, base + "_그래프_최고점별.png")
    fig4 ,fig5 = plot_left_ankle(raw, filt, peaks, fps, base)
    print(f"\n저장 완료 → {out_dir}")
    if show:
        plt.show()
    else:
        plt.close(fig1)
        plt.close(fig2)
        plt.close(fig4)
        plt.close(fig5)
    return table_f


def main():
    ap = argparse.ArgumentParser(description=f"{FILTER_NAME} 필터 기반 태권도 옆차기 분석")
    ap.add_argument("--video", help="영상 경로 (생략하면 파일 선택 창이 열립니다)")
    ap.add_argument("--foot", default="auto", choices=["auto", "left", "right"],
                    help="차는 발 (기본: 자동 판단)")
    ap.add_argument("--point", default="ankle", choices=["ankle", "toe"],
                    help="최고점 판단 기준 관절: 발목 또는 발가락(foot_index)")
    ap.add_argument("--kicks", type=int, default=N_KICKS, help="발차기 횟수")
    ap.add_argument("--no_show", action="store_true", help="그래프 창을 띄우지 않고 저장만")
    a = ap.parse_args()

    video = a.video or select_video()
    stem = os.path.splitext(os.path.basename(video))[0]
    out_dir = os.path.join(os.path.dirname(os.path.abspath(video)), f"{stem}_{FILTER_NAME}_결과")

    raw, vis, fps = extract_landmarks(video)
    run_analysis(raw, vis, fps, out_dir, stem, a.foot,
                 "ANKLE" if a.point == "ankle" else "FOOT_INDEX", a.kicks, not a.no_show, video_path=video)


if __name__ == "__main__":
    main()
