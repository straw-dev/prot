
import pandas as pd
import os

# 영상 해상도
FRAME_WIDTH = 1080
FRAME_HEIGHT = 1920

# 결과 파일
output_file = "original_coordinates.csv"

# 영상 이름 자동 지정
video_names = [
    "a0.mp4",
    "b0.mp4",
    "c0.mp4",
    "d0.mp4",
    "e0.mp4",
    "f0.mp4"
]

# 원본 관절 이름과 기존 landmark_key 대응
landmark_mapping = {
    "왼쪽발목": "left_ankle",
    "오른쪽발목": "right_ankle",
    "왼쪽발가락": "left_toe",
    "오른쪽발가락": "right_toe",
    "왼쪽무릎": "left_knee",
    "오른쪽무릎": "right_knee"
}

# CSV 파일 경로 입력
print("CSV 파일 경로를 쉼표(,)로 구분하여 입력하세요.")
print("최대 6개까지 입력할 수 있습니다.")

input_paths = input("파일 경로: ").strip()

# 쉼표 기준으로 경로 분리
csv_paths = [
    path.strip().strip('"').strip("'")
    for path in input_paths.split(",")
    if path.strip()
]

# 입력 개수 확인
if len(csv_paths) > 6:
    raise ValueError("CSV 파일은 최대 6개까지 입력할 수 있습니다.")

# 결과 데이터 저장
all_data = []

for i, file_path in enumerate(csv_paths):

    if not os.path.exists(file_path):
        print(f"파일을 찾을 수 없습니다: {file_path}")
        continue

    # CSV 읽기
    df = pd.read_csv(file_path, encoding="utf-8-sig")

    video_name = video_names[i]

    # 각 프레임의 관절 데이터 추출
    for _, row in df.iterrows():

        frame_index = int(row["프레임"])

        for korean_name, english_name in landmark_mapping.items():

            x_normalized = float(row[f"{korean_name}_x"])
            y_normalized = float(row[f"{korean_name}_y"])

            # 정규화 좌표 -> 픽셀 좌표
            x_px = x_normalized * FRAME_WIDTH
            y_px = y_normalized * FRAME_HEIGHT

            all_data.append({
                "video_file": video_name,
                "frame_index_0_based": frame_index,
                "landmark_key": english_name,
                "x_mean_px": round(x_px, 4),
                "y_mean_px": round(y_px, 4)
            })

# 데이터프레임 생성
new_df = pd.DataFrame(all_data)

# 기존 파일이 존재하고 비어 있지 않으면 데이터 추가
if os.path.exists(output_file) and os.path.getsize(output_file) > 0:

    existing_df = pd.read_csv(output_file, encoding="utf-8-sig")

    new_df = pd.concat(
        [existing_df, new_df],
        ignore_index=True
    )

# CSV 저장
new_df.to_csv(output_file, index=False, encoding="utf-8-sig")

print("\n===== 작업 완료 =====")
print(f"처리한 CSV 파일: {len(csv_paths)}개")
print(f"새로 추가한 데이터: {len(all_data)}개")
print(f"전체 데이터: {len(new_df)}개")
print(f"저장 파일: {output_file}")
