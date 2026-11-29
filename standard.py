
import os
import csv
import statistics
import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path

import cv2
from PIL import Image, ImageTk


# ==========================================
# 1. 측정할 관절 정의
# ==========================================

LANDMARKS = [
    {"key": "left_ankle", "label": "왼쪽 발목", "color": "#FF5555"},
    {"key": "right_ankle", "label": "오른쪽 발목", "color": "#55AAFF"},
    {"key": "left_toe", "label": "왼쪽 엄지발가락", "color": "#55DD88"},
    {"key": "right_toe", "label": "오른쪽 엄지발가락", "color": "#FFAA33"},
    {"key": "left_knee", "label": "왼쪽 무릎", "color": "#CC77FF"},
    {"key": "right_knee", "label": "오른쪽 무릎", "color": "#FFFF55"},
]

CLICKS_PER_LANDMARK = 5


# ==========================================
# 2. 메인 프로그램
# ==========================================

class ManualCoordinateLabeler:

    def __init__(self, root):

        self.root = root
        self.root.title("태권도 옆차기 관절 기준 좌표 측정 프로그램")
        self.root.geometry("1100x850")
        self.root.minsize(900, 650)

        # 영상 정보
        self.cap = None
        self.video_path = None
        self.frame_count = 0
        self.fps = 0
        self.frame_width = 0
        self.frame_height = 0

        self.current_frame_idx = 0
        self.frame_bgr = None

        # 화면 좌표 변환
        self.tk_image = None
        self.offset_x = 0
        self.offset_y = 0
        self.display_width = 0
        self.display_height = 0
        self.scale_x = 1.0
        self.scale_y = 1.0

        # 측정 상태
        self.mode = "no_video"

        self.measurements = {
            item["key"]: [] for item in LANDMARKS
        }

        self.current_landmark_index = 0
        self.results = []

        # 클릭한 점 표시 여부
        self.show_points = True

        self.create_widgets()

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.close_program
        )

    # ======================================
    # 3. GUI 구성
    # ======================================

    def create_widgets(self):

        # ==================================
        # 전체 창 레이아웃
        # 왼쪽: 영상 / 오른쪽: 조작 및 결과
        # 세로 영상에 맞춰 영상 영역을 세로로 넉넉하게 확보
        # ==================================

        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_columnconfigure(1, weight=0, minsize=390)
        self.root.grid_rowconfigure(3, weight=1)

        # ==================================
        # 1. 영상 업로드 영역
        # ==================================

        top_frame = tk.Frame(self.root)
        top_frame.grid(
            row=0, column=0, columnspan=2,
            sticky="ew", padx=12, pady=5
        )

        self.upload_button = tk.Button(
            top_frame,
            text="영상 업로드",
            command=self.upload_video,
            width=15,
            height=2
        )
        self.upload_button.pack(side="left")

        self.file_info = tk.Label(
            top_frame,
            text="영상을 업로드해 주세요.",
            anchor="w",
            font=("Arial", 10)
        )
        self.file_info.pack(side="left", padx=15)

        # ==================================
        # 2. 프레임 정보
        # ==================================

        self.frame_info = tk.Label(
            self.root,
            text="현재 선택된 프레임: 없음",
            font=("Arial", 11)
        )
        self.frame_info.grid(
            row=1, column=0, columnspan=2, pady=3
        )

        # ==================================
        # 3. 측정 안내 영역
        # ==================================

        instruction_frame = tk.LabelFrame(
            self.root,
            text="현재 측정 안내",
            padx=10,
            pady=5
        )
        instruction_frame.grid(
            row=2, column=0, columnspan=2,
            sticky="ew", padx=12, pady=3
        )

        self.status_label = tk.Label(
            instruction_frame,
            text="먼저 영상을 업로드해 주세요.",
            font=("Arial", 14, "bold"),
            fg="blue"
        )
        self.status_label.pack(pady=3)

        self.detail_label = tk.Label(
            instruction_frame,
            text="",
            font=("Arial", 10),
            fg="gray"
        )
        self.detail_label.pack()

        # ==================================
        # 4. 왼쪽 영상 표시 영역
        # ==================================

        self.canvas = tk.Canvas(
            self.root,
            width=600,
            height=700,
            bg="#222222",
            highlightthickness=1,
            highlightbackground="#777777"
        )
        self.canvas.grid(
            row=3, column=0,
            sticky="nsew", padx=12, pady=8
        )

        self.canvas.bind("<Button-1>", self.on_canvas_click)
        self.canvas.bind("<Configure>", self.on_canvas_resize)

        # ==================================
        # 5. 오른쪽 조작 패널
        # ==================================

        side_panel = tk.Frame(self.root, width=390)
        side_panel.grid(
            row=3, column=1,
            sticky="nsew", padx=(0, 12), pady=8
        )
        side_panel.grid_propagate(False)

        # 영상 조작 및 측정 버튼
        controls_frame = tk.LabelFrame(
            side_panel,
            text="영상 조작 및 측정",
            padx=8,
            pady=6
        )
        controls_frame.pack(fill="x", pady=(0, 7))

        self.visibility_button = tk.Button(
            controls_frame,
            text="측정한 점 숨기기",
            command=self.toggle_points,
            width=24,
            height=1,
            state="disabled"
        )
        self.visibility_button.pack(fill="x", pady=3)

        # 프레임 이동 슬라이더
        slider_label = tk.Label(
            controls_frame,
            text="프레임 선택",
            anchor="w"
        )
        slider_label.pack(fill="x", pady=(5, 0))

        self.slider = tk.Scale(
            controls_frame,
            from_=0,
            to=0,
            orient="horizontal",
            resolution=1,
            showvalue=True,
            command=self.on_slider_change,
            state="disabled"
        )
        self.slider.pack(fill="x")

        # 이전 / 다음 프레임
        navigation_frame = tk.Frame(controls_frame)
        navigation_frame.pack(fill="x", pady=3)

        self.prev_button = tk.Button(
            navigation_frame,
            text="이전 프레임",
            command=self.previous_frame,
            state="disabled"
        )
        self.prev_button.pack(side="left", expand=True, fill="x", padx=2)

        self.next_button = tk.Button(
            navigation_frame,
            text="다음 프레임",
            command=self.next_frame,
            state="disabled"
        )
        self.next_button.pack(side="left", expand=True, fill="x", padx=2)

        # 측정 관련 버튼: 2행 2열 배치
        action_frame = tk.Frame(controls_frame)
        action_frame.pack(fill="x", pady=4)

        self.start_button = tk.Button(
            action_frame,
            text="현재 프레임으로 측정 시작",
            command=self.start_measurement,
            state="disabled",
            width=22,
            height=2
        )
        self.start_button.grid(
            row=0, column=0, columnspan=2,
            sticky="ew", padx=2, pady=2
        )

        self.reselect_button = tk.Button(
            action_frame,
            text="다른 프레임 선택",
            command=self.reselect_frame,
            state="disabled",
            width=16,
            height=2
        )
        self.reselect_button.grid(
            row=1, column=0, sticky="ew", padx=2, pady=2
        )

        self.restart_button = tk.Button(
            action_frame,
            text="다시 측정",
            command=self.start_measurement,
            state="disabled",
            width=12,
            height=2
        )
        self.restart_button.grid(
            row=1, column=1, sticky="ew", padx=2, pady=2
        )

        self.save_button = tk.Button(
            action_frame,
            text="CSV 저장",
            command=self.save_csv,
            state="disabled",
            width=16,
            height=2
        )
        self.save_button.grid(
            row=2, column=0, columnspan=2,
            sticky="ew", padx=2, pady=2
        )

        action_frame.grid_columnconfigure(0, weight=1)
        action_frame.grid_columnconfigure(1, weight=1)

        # ==================================
        # 6. 관절별 측정 진행 상황
        # ==================================

        progress_frame = tk.LabelFrame(
            side_panel,
            text="관절별 측정 진행 상황",
            padx=8,
            pady=5
        )
        progress_frame.pack(fill="x", pady=7)

        self.progress_labels = []

        # 좁은 오른쪽 패널에 맞춰 2열 x 3행 배치
        for i, landmark in enumerate(LANDMARKS):
            item_frame = tk.Frame(progress_frame)
            item_frame.grid(
                row=i // 2,
                column=i % 2,
                padx=5,
                pady=4,
                sticky="w"
            )

            name_label = tk.Label(
                item_frame,
                text=landmark["label"],
                fg=landmark["color"],
                font=("Arial", 9, "bold")
            )
            name_label.pack(anchor="w")

            progress_label = tk.Label(
                item_frame,
                text="0 / 5",
                font=("Arial", 10)
            )
            progress_label.pack(anchor="w")

            self.progress_labels.append(progress_label)

        # ==================================
        # 7. 측정 결과
        # ==================================

        result_frame = tk.LabelFrame(
            side_panel,
            text="측정 결과",
            padx=8,
            pady=5
        )
        result_frame.pack(
            fill="both",
            expand=True,
            pady=(0, 2)
        )

        self.result_text = tk.Text(
            result_frame,
            height=12,
            font=("Consolas", 8),
            wrap="none",
            state="disabled"
        )
        self.result_text.pack(
            fill="both",
            expand=True
        )

    # ======================================
    # 4. 영상 업로드
    # ======================================

    def upload_video(self):

        path = filedialog.askopenfilename(
            title="측정할 영상 선택",
            filetypes=[
                ("Video Files", "*.mp4 *.avi *.mov *.mkv *.wmv"),
                ("All Files", "*.*")
            ]
        )

        if not path:
            return

        if self.cap is not None:
            self.cap.release()

        self.cap = cv2.VideoCapture(path)

        if not self.cap.isOpened():

            messagebox.showerror(
                "오류",
                "영상을 열 수 없습니다."
            )

            self.cap = None
            return

        self.video_path = path

        self.frame_count = int(
            self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        self.fps = self.cap.get(
            cv2.CAP_PROP_FPS
        )

        self.frame_width = int(
            self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        self.frame_height = int(
            self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        if self.frame_count <= 0:

            messagebox.showerror(
                "오류",
                "영상의 프레임 정보를 읽을 수 없습니다."
            )

            self.cap.release()
            self.cap = None
            return

        self.mode = "select"

        self.file_info.config(
            text=(
                f"{Path(path).name} | "
                f"{self.frame_width}×{self.frame_height} | "
                f"{self.fps:.2f} FPS"
            )
        )

        self.slider.config(
            from_=0,
            to=self.frame_count - 1,
            state="normal"
        )

        self.prev_button.config(state="normal")
        self.next_button.config(state="normal")
        self.start_button.config(state="normal")
        self.reselect_button.config(state="normal")

        self.restart_button.config(state="disabled")
        self.save_button.config(state="disabled")

        self.visibility_button.config(
            state="disabled"
        )

        self.current_frame_idx = 0

        self.clear_measurement_data()

        self.load_frame(0)

        self.status_label.config(
            text="최고 높이에 도달한 프레임을 선택하세요.",
            fg="blue"
        )

        self.detail_label.config(
            text="슬라이더 또는 이전/다음 프레임 버튼을 사용하세요."
        )

        self.update_progress()

    # ======================================
    # 5. 프레임 불러오기
    # ======================================

    def load_frame(self, index):

        if self.cap is None:
            return

        index = max(
            0,
            min(index, self.frame_count - 1)
        )

        self.cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            index
        )

        ret, frame = self.cap.read()

        if not ret:

            messagebox.showwarning(
                "프레임 오류",
                f"{index}번 프레임을 읽을 수 없습니다."
            )
            return

        self.frame_bgr = frame

        self.current_frame_idx = index

        self.frame_height, self.frame_width = (
            frame.shape[:2]
        )

        self.slider.set(index)

        self.frame_info.config(
            text=(
                f"현재 프레임: {index + 1} / "
                f"{self.frame_count} "
                f"(프레임 인덱스: {index})"
            )
        )

        self.render_frame()

    # ======================================
    # 6. 프레임 이동
    # ======================================

    def on_slider_change(self, value):

        if self.mode != "select":
            return

        index = int(float(value))

        if index != self.current_frame_idx:
            self.load_frame(index)

    def previous_frame(self):

        if self.mode == "select":
            self.load_frame(
                self.current_frame_idx - 1
            )

    def next_frame(self):

        if self.mode == "select":
            self.load_frame(
                self.current_frame_idx + 1
            )

    # ======================================
    # 7. 영상 화면 표시
    # ======================================

    def render_frame(self):

        if self.frame_bgr is None:
            return

        self.canvas.update_idletasks()

        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()

        if canvas_width <= 1 or canvas_height <= 1:
            return

        h, w = self.frame_bgr.shape[:2]

        scale = min(
            (canvas_width - 20) / w,
            (canvas_height - 20) / h,
            1.0
        )

        self.display_width = max(
            1,
            int(round(w * scale))
        )

        self.display_height = max(
            1,
            int(round(h * scale))
        )

        self.scale_x = self.display_width / w
        self.scale_y = self.display_height / h

        self.offset_x = (
            canvas_width - self.display_width
        ) // 2

        self.offset_y = (
            canvas_height - self.display_height
        ) // 2

        resized = cv2.resize(
            self.frame_bgr,
            (self.display_width, self.display_height),
            interpolation=cv2.INTER_AREA
        )

        rgb = cv2.cvtColor(
            resized,
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(rgb)

        self.tk_image = ImageTk.PhotoImage(image)

        self.canvas.delete("all")

        self.canvas.create_image(
            self.offset_x,
            self.offset_y,
            anchor="nw",
            image=self.tk_image
        )

        # 클릭한 점 표시
        if self.show_points:

            for landmark in LANDMARKS:

                key = landmark["key"]
                color = landmark["color"]

                for click_index, (x, y) in enumerate(
                    self.measurements[key]
                ):

                    canvas_x = (
                        self.offset_x + x * self.scale_x
                    )

                    canvas_y = (
                        self.offset_y + y * self.scale_y
                    )

                    radius = 4

                    self.canvas.create_oval(
                        canvas_x - radius,
                        canvas_y - radius,
                        canvas_x + radius,
                        canvas_y + radius,
                        fill=color,
                        outline="white",
                        width=1
                    )

                    self.canvas.create_text(
                        canvas_x + 9,
                        canvas_y - 9,
                        text=str(click_index + 1),
                        fill=color,
                        font=("Arial", 9, "bold")
                    )

    def on_canvas_resize(self, event):

        if self.frame_bgr is not None:
            self.render_frame()

    # ======================================
    # 8. 점 표시 / 숨기기
    # ======================================

    def toggle_points(self):

        self.show_points = not self.show_points

        if self.show_points:

            self.visibility_button.config(
                text="측정한 점 숨기기"
            )

        else:

            self.visibility_button.config(
                text="측정한 점 보이기"
            )

        self.render_frame()

    # ======================================
    # 9. 측정 시작
    # ======================================

    def start_measurement(self):

        if self.frame_bgr is None:
            return

        self.clear_measurement_data()

        self.mode = "mark"

        self.current_landmark_index = 0

        # 측정 시작 시 점을 다시 표시
        self.show_points = True

        self.visibility_button.config(
            text="측정한 점 숨기기",
            state="normal"
        )

        self.slider.config(state="disabled")
        self.prev_button.config(state="disabled")
        self.next_button.config(state="disabled")

        self.start_button.config(state="disabled")
        self.restart_button.config(state="normal")

        self.reselect_button.config(state="normal")
        self.save_button.config(state="disabled")

        self.clear_result_text()

        self.update_progress()
        self.update_status()

        self.render_frame()

    def clear_measurement_data(self):

        self.measurements = {
            item["key"]: [] for item in LANDMARKS
        }

        self.results = []

        self.current_landmark_index = 0

        self.update_progress()

    # ======================================
    # 10. 관절 좌표 클릭
    # ======================================

    def on_canvas_click(self, event):

        if self.mode != "mark":
            return

        # 영상 표시 영역 밖 클릭 방지
        if not (
            self.offset_x <= event.x
            <= self.offset_x + self.display_width

            and

            self.offset_y <= event.y
            <= self.offset_y + self.display_height
        ):
            return

        # 화면 좌표를 원본 영상 좌표로 변환
        x = (
            event.x - self.offset_x
        ) / self.scale_x

        y = (
            event.y - self.offset_y
        ) / self.scale_y

        x = max(
            0,
            min(x, self.frame_width - 1)
        )

        y = max(
            0,
            min(y, self.frame_height - 1)
        )

        landmark = LANDMARKS[
            self.current_landmark_index
        ]

        key = landmark["key"]

        self.measurements[key].append((x, y))

        click_count = len(
            self.measurements[key]
        )

        self.update_progress()

        if click_count < CLICKS_PER_LANDMARK:

            self.update_status()

        else:

            self.current_landmark_index += 1

            if (
                self.current_landmark_index
                >= len(LANDMARKS)
            ):

                self.finish_measurement()

            else:

                self.update_status()

        self.render_frame()

    # ======================================
    # 11. 현재 측정 관절 안내
    # ======================================

    def update_status(self):

        if self.current_landmark_index >= len(LANDMARKS):
            return

        landmark = LANDMARKS[
            self.current_landmark_index
        ]

        key = landmark["key"]

        current_count = len(
            self.measurements[key]
        )

        self.status_label.config(
            text=(
                f"[{self.current_landmark_index + 1}/6] "
                f"{landmark['label']} 측정 중"
            ),
            fg=landmark["color"]
        )

        self.detail_label.config(
            text=(
                f"영상에서 {landmark['label']}의 중심을 클릭하세요. "
                f"현재 {current_count + 1} / 5회"
            )
        )

    # ======================================
    # 12. 측정 진행 상황 표시
    # ======================================

    def update_progress(self):

        for i, landmark in enumerate(LANDMARKS):

            key = landmark["key"]

            count = len(
                self.measurements[key]
            )

            progress = self.progress_labels[i]

            progress.config(
                text=f"{count} / {CLICKS_PER_LANDMARK}"
            )

            if count == CLICKS_PER_LANDMARK:

                progress.config(
                    fg="green",
                    font=("Arial", 10, "bold")
                )

            elif (
                self.mode == "mark"
                and i == self.current_landmark_index
            ):

                progress.config(
                    fg="blue",
                    font=("Arial", 10, "bold")
                )

            else:

                progress.config(
                    fg="black",
                    font=("Arial", 10)
                )

    # ======================================
    # 13. 측정 완료 및 평균 계산
    # ======================================

    def finish_measurement(self):

        self.mode = "done"

        self.results = []

        for landmark in LANDMARKS:

            key = landmark["key"]

            points = self.measurements[key]

            xs = [
                point[0] for point in points
            ]

            ys = [
                point[1] for point in points
            ]

            x_mean = statistics.mean(xs)
            y_mean = statistics.mean(ys)

            x_std = statistics.stdev(xs)
            y_std = statistics.stdev(ys)

            x_norm = x_mean / (self.frame_width - 1)
            y_norm = y_mean / (self.frame_height - 1)

            result = {
                "key": key,
                "label": landmark["label"],
                "x_mean": x_mean,
                "y_mean": y_mean,
                "x_std": x_std,
                "y_std": y_std,
                "x_norm": x_norm,
                "y_norm": y_norm
            }

            self.results.append(result)

        self.show_results()

        self.slider.config(state="disabled")
        self.prev_button.config(state="disabled")
        self.next_button.config(state="disabled")

        self.start_button.config(state="disabled")
        self.restart_button.config(state="normal")

        self.reselect_button.config(state="normal")
        self.save_button.config(state="normal")

        self.visibility_button.config(state="normal")

        self.status_label.config(
            text="모든 관절의 측정이 완료되었습니다!",
            fg="blue"
        )

        self.detail_label.config(
            text="결과를 확인하고 CSV 파일로 저장할 수 있습니다."
        )

        self.update_progress()

    # ======================================
    # 14. 측정 결과 출력
    # ======================================

    def show_results(self):

        self.clear_result_text()

        output = []

        output.append(
            f"영상 파일: {Path(self.video_path).name}"
        )

        output.append(
            f"선택 프레임: {self.current_frame_idx + 1}"
        )

        output.append(
            f"영상 해상도: "
            f"{self.frame_width} x {self.frame_height}"
        )

        output.append("")

        output.append(
            "관절               X 평균(px)  Y 평균(px)  "
            "X 정규화   Y 정규화   X 표준편차  Y 표준편차"
        )

        output.append("-" * 100)

        for result in self.results:

            line = (
                f"{result['label']:<16}"
                f"{result['x_mean']:>11.2f}"
                f"{result['y_mean']:>12.2f}"
                f"{result['x_norm']:>12.5f}"
                f"{result['y_norm']:>12.5f}"
                f"{result['x_std']:>12.2f}"
                f"{result['y_std']:>12.2f}"
            )

            output.append(line)

        output.append("")
        output.append(
            "※ 평균 좌표: 5회 클릭 좌표의 산술평균"
        )

        output.append(
            "※ 표준편차: 반복 클릭 좌표의 산포"
        )

        output.append(
            "※ 좌표 원점: 영상의 왼쪽 위 모서리"
        )

        self.result_text.config(state="normal")

        self.result_text.insert(
            "end",
            "\n".join(output)
        )

        self.result_text.config(state="disabled")

    def clear_result_text(self):

        self.result_text.config(state="normal")

        self.result_text.delete(
            "1.0",
            "end"
        )

        self.result_text.config(state="disabled")

    # ======================================
    # 15. CSV 저장
    # ======================================

    def save_csv(self):

        if not self.results:
            return

        default_name = (
            Path(self.video_path).stem
            + f"_frame_{self.current_frame_idx + 1}_coordinates.csv"
        )

        save_path = filedialog.asksaveasfilename(
            title="측정 결과 저장",
            defaultextension=".csv",
            initialfile=default_name,
            filetypes=[
                ("CSV Files", "*.csv")
            ]
        )

        if not save_path:
            return

        # 평균 좌표 파일
        summary_fields = [
            "video_file",
            "frame_index_0_based",
            "fps",
            "frame_width_px",
            "frame_height_px",
            "landmark_key",
            "landmark_label",
            "click_count",
            "x_mean_px",
            "y_mean_px",
            "x_std_px",
            "y_std_px",
            "x_normalized",
            "y_normalized"
        ]

        with open(
            save_path,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=summary_fields
            )

            writer.writeheader()

            for result in self.results:

                writer.writerow({
                    "video_file": Path(self.video_path).name,
                    "frame_index_0_based": self.current_frame_idx,
                    "fps": self.fps,
                    "frame_width_px": self.frame_width,
                    "frame_height_px": self.frame_height,
                    "landmark_key": result["key"],
                    "landmark_label": result["label"],
                    "click_count": CLICKS_PER_LANDMARK,
                    "x_mean_px": round(result["x_mean"], 4),
                    "y_mean_px": round(result["y_mean"], 4),
                    "x_std_px": round(result["x_std"], 4),
                    "y_std_px": round(result["y_std"], 4),
                    "x_normalized": round(result["x_norm"], 6),
                    "y_normalized": round(result["y_norm"], 6)
                })

        # 개별 클릭 좌표 파일
        raw_path = (
            os.path.splitext(save_path)[0]
            + "_raw_clicks.csv"
        )

        raw_fields = [
            "video_file",
            "frame_index_0_based",
            "landmark_key",
            "landmark_label",
            "click_number",
            "x_px",
            "y_px"
        ]

        with open(
            raw_path,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=raw_fields
            )

            writer.writeheader()

            for landmark in LANDMARKS:

                key = landmark["key"]

                for i, (x, y) in enumerate(
                    self.measurements[key]
                ):

                    writer.writerow({
                        "video_file": Path(self.video_path).name,
                        "frame_index_0_based": self.current_frame_idx,
                        "landmark_key": key,
                        "landmark_label": landmark["label"],
                        "click_number": i + 1,
                        "x_px": round(x, 4),
                        "y_px": round(y, 4)
                    })

        messagebox.showinfo(
            "저장 완료",
            "측정 결과를 저장했습니다.\n\n"
            f"평균 좌표:\n{save_path}\n\n"
            f"개별 클릭 좌표:\n{raw_path}"
        )

    # ======================================
    # 16. 다른 프레임 선택
    # ======================================

    def reselect_frame(self):

        if self.frame_bgr is None:
            return

        self.mode = "select"

        self.clear_measurement_data()
        self.clear_result_text()

        self.slider.config(state="normal")
        self.prev_button.config(state="normal")
        self.next_button.config(state="normal")

        self.start_button.config(state="normal")
        self.restart_button.config(state="disabled")

        self.reselect_button.config(state="normal")
        self.save_button.config(state="disabled")

        self.visibility_button.config(state="disabled")

        self.show_points = True

        self.status_label.config(
            text="새로운 기준 프레임을 선택해 주세요.",
            fg="blue"
        )

        self.detail_label.config(
            text="프레임을 선택한 뒤 측정을 시작하세요."
        )

        self.render_frame()
        self.update_progress()

    # ======================================
    # 17. 프로그램 종료
    # ======================================

    def close_program(self):

        if self.cap is not None:
            self.cap.release()

        self.root.destroy()


# ==========================================
# 18. 프로그램 실행
# ==========================================

if __name__ == "__main__":

    root = tk.Tk()

    app = ManualCoordinateLabeler(root)

    root.mainloop()
