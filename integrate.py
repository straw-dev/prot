
import pandas as pd
import os
import glob

# CSV 파일들이 들어 있는 폴더
input_folder = "coordinates"

# 결과 파일
output_file = "standard_coordinates.csv"

# 추출할 열
columns = [
    "video_file",
    "frame_index_0_based",
    "landmark_key",
    "x_mean_px",
    "y_mean_px"
]

# 폴더 내 모든 CSV 파일 검색
csv_files = glob.glob(os.path.join(input_folder, "*.csv"))

# 결과 데이터 저장
all_data = []

for file in csv_files:

    # CSV 파일 읽기
    df = pd.read_csv(file, encoding="utf-8-sig")

    # 필요한 열만 추출
    selected_df = df[columns].copy()

    all_data.append(selected_df)

# 모든 파일의 데이터 통합
combined_df = pd.concat(all_data, ignore_index=True)

# 기존 파일이 있고, 파일 크기가 0보다 크면 데이터 읽기
if os.path.exists(output_file) and os.path.getsize(output_file) > 0:

    existing_df = pd.read_csv(output_file, encoding="utf-8-sig")

    combined_df = pd.concat(
        [existing_df, combined_df],
        ignore_index=True
    )

# CSV 파일 저장
combined_df.to_csv(output_file, index=False, encoding="utf-8-sig")

print(f"완료! 총 {len(csv_files)}개의 파일에서 데이터를 추출했습니다.")
print(f"최종 데이터 개수: {len(combined_df)}")
print(f"저장 위치: {output_file}")