
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# 1. 설정 및 CSV 읽기
# ==========================================

input_file = "coordinate_errors.csv"

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

df = pd.read_csv(input_file, encoding="utf-8-sig")

# ==========================================
# 2. 관절별 Original 평균 오차
# ==========================================

landmark_errors = (
    df.groupby("landmark_key")["original_error"]
    .mean()
    .reset_index()
)

landmark_errors = landmark_errors.rename(
    columns={"original_error": "error"}
)

landmark_errors["error"] = landmark_errors["error"].round(3)

# CSV 저장
landmark_errors.to_csv(
    "original_landmark_errors.csv",
    index=False,
    encoding="utf-8-sig"
)

# 그래프 표시
plt.figure(figsize=(10, 6))

plt.bar(
    landmark_errors["landmark_key"],
    landmark_errors["error"]
)

plt.xlabel("Landmark")
plt.ylabel("Mean Error (px)")
plt.title("Original Mean Error by Landmark")

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.show()


# ==========================================
# 3. 좌우별 필터링 방식 평균 오차
# ==========================================

error_columns = [
    "original_error",
    "average_error",
    "iqr_error",
    "kalman_error"
]

# 좌우 구분
df["side"] = df["landmark_key"].apply(
    lambda x: "Left" if x.startswith("left_") else "Right"
)

# 좌우별 평균 오차 계산
side_errors = (
    df.groupby("side")[error_columns]
    .mean()
    .reset_index()
)

side_errors[error_columns] = (
    side_errors[error_columns].round(3)
)

# CSV 저장
side_errors.to_csv(
    "side_method_errors.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 4. 좌우별 필터링 방식 비교 그래프
# ==========================================

plot_df = side_errors.set_index("side")

plot_df.columns = [
    "Original",
    "Average",
    "IQR",
    "Kalman"
]

ax = plot_df.T.plot(
    kind="bar",
    figsize=(10, 6),
    width=0.75
)

plt.xlabel("Filtering Method")
plt.ylabel("Mean Error (px)")
plt.title("Mean Error by Filtering Method and Side")

plt.xticks(rotation=0)
plt.legend(title="Side")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.show()


# ==========================================
# 5. 결과 확인
# ==========================================

print("\n========== 분석 완료 ==========")

print("\n[관절별 Original 평균 오차]")
print(landmark_errors.to_string(index=False))

print("\n[좌우별 필터링 방식 평균 오차]")
print(side_errors.to_string(index=False))

print("\n생성된 CSV 파일:")
print("1. original_landmark_errors.csv")
print("2. side_method_errors.csv")
