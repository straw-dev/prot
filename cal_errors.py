
import pandas as pd
import numpy as np
import os

# ==========================================
# 1. 파일 경로 설정
# ==========================================

input_folder = "integrates"
output_file = "coordinate_errors.csv"

# 파일명에 따른 데이터 종류 자동 인식
file_types = {
    "standard": None,
    "average": None,
    "iqr": None,
    "kalman": None,
    "original": None
}

# 폴더 내 CSV 파일 검색
for filename in os.listdir(input_folder):

    if not filename.lower().endswith(".csv"):
        continue

    lower_name = filename.lower()

    for data_type in file_types:

        if lower_name.startswith(data_type + "_"):
            file_types[data_type] = os.path.join(
                input_folder, filename
            )

# 파일 존재 여부 확인
for data_type, path in file_types.items():

    if path is None:
        raise FileNotFoundError(
            f"{data_type} CSV 파일을 찾을 수 없습니다."
        )

# ==========================================
# 2. CSV 읽기 및 발차기 번호 부여
# ==========================================

def load_coordinates(file_path):

    df = pd.read_csv(file_path, encoding="utf-8-sig")

    required_columns = [
        "video_file",
        "frame_index_0_based",
        "landmark_key",
        "x_mean_px",
        "y_mean_px"
    ]

    # 필요한 열 확인
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(
                f"{file_path}에 '{col}' 열이 없습니다."
            )

    # 필요한 열만 추출
    df = df[required_columns].copy()

    # 프레임 번호를 기준으로 발차기 순서 부여
    df["kick_number"] = (
        df.groupby("video_file")["frame_index_0_based"]
        .rank(method="dense")
        .astype(int)
    )

    return df


# 5개 CSV 불러오기
data = {}

for data_type, path in file_types.items():

    data[data_type] = load_coordinates(path)

    print(
        f"{data_type}: {len(data[data_type])}개 좌표 불러오기 완료"
    )

# ==========================================
# 3. standard를 기준으로 오차 계산
# ==========================================

standard = data["standard"].copy()

# 기준 좌표의 이름 변경
standard = standard.rename(columns={
    "x_mean_px": "standard_x",
    "y_mean_px": "standard_y"
})

# 최종 결과의 기본 데이터
result = standard[
    ["video_file", "kick_number", "landmark_key",
     "standard_x", "standard_y"]
].copy()

# 비교할 데이터 종류
compare_types = [
    "original",
    "average",
    "iqr",
    "kalman"
]

# 각 방식의 좌표를 standard와 대응
for data_type in compare_types:

    df = data[data_type].copy()

    # 좌표 열 이름 변경
    df = df.rename(columns={
        "x_mean_px": f"{data_type}_x",
        "y_mean_px": f"{data_type}_y"
    })

    # 동일한 영상, 발차기 번호, 관절끼리 대응
    result = result.merge(
        df[
            ["video_file", "kick_number", "landmark_key",
             f"{data_type}_x", f"{data_type}_y"]
        ],
        on=["video_file", "kick_number", "landmark_key"],
        how="left",
        validate="one_to_one"
    )

# ==========================================
# 4. 유클리드 거리 계산
# ==========================================

for data_type in compare_types:

    dx = result[f"{data_type}_x"] - result["standard_x"]
    dy = result[f"{data_type}_y"] - result["standard_y"]

    result[f"{data_type}_error"] = np.sqrt(
        dx**2 + dy**2
    )

# ==========================================
# 5. 최종 CSV 구성
# ==========================================

final_df = result[
    [
        "video_file",
        "kick_number",
        "landmark_key",
        "original_error",
        "average_error",
        "iqr_error",
        "kalman_error"
    ]
].copy()

# 결과 저장
final_df.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig",
    float_format="%.3f"
)

# ==========================================
# 6. 결과 확인
# ==========================================

print("\n========== 작업 완료 ==========")

print(f"총 데이터 개수: {len(final_df)}")

print(f"영상 개수: {final_df['video_file'].nunique()}")

print(
    f"발차기 개수: {final_df[['video_file', 'kick_number']].drop_duplicates().shape[0]}"
)

# 누락된 오차 확인
print("\n========== 누락 데이터 확인 ==========")

for col in [
    "original_error",
    "average_error",
    "iqr_error",
    "kalman_error"
]:

    missing = final_df[col].isna().sum()

    print(f"{col}: {missing}개 누락")

print(f"\n저장 파일: {output_file}")
