import os
import time
import cv2
import numpy as np
from flask import Flask, render_template, request, redirect
from ultralytics import YOLO

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['RESULT_FOLDER'] = 'static/results'

# Pastikan folder penyimpanan tersedia
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULT_FOLDER'], exist_ok=True)

# Load Model YOLO (v8 atau v11 kustom kamu)

MODEL_KEY = "yolo11n-6"  # Ganti dengan model yang digunakan (misal: "yolo8n" atau "yolo11n")
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_ROOT, "runs", "detect", MODEL_KEY, "weights", "best.pt")
TRACKER_PATH = os.path.join(PROJECT_ROOT, "webapp", "trackers", "custom_botsort.yaml")
model = YOLO(MODEL_PATH)

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process():
    if 'file' not in request.files:
        return redirect(request.url)

    file = request.files['file']
    if file.filename == '':
        return redirect(request.url)

    input_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(input_path)

    output_filename = f"res_{file.filename}"
    output_path = os.path.join(app.config['RESULT_FOLDER'], output_filename)

    is_video = file.filename.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))
    unique_track_ids = set()

    if is_video:
        cap = cv2.VideoCapture(input_path)
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Codec mp4v agar bisa diputar di browser HTML5
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        current_frame = 0

        # KONFIGURASI JEDA (dalam detik)
        # Contoh: 0.01 detik = 10 milidetik jeda antar frame
        FRAME_DELAY_SECONDS = 0.01

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            current_frame += 1

            # --- TRACKING DENGAN BOT-SORT BAWAAN ULTRALYTICS ---
            results = model.track(
                source=frame,
                tracker=TRACKER_PATH,
                conf=0.30,
                persist=True,
                verbose=False
            )[0]

            # 1. Visualisasi Bounding Box & Track ID
            if results.boxes is not None and results.boxes.id is not None:
                boxes = results.boxes.xyxy.cpu().numpy()
                track_ids = results.boxes.id.cpu().numpy().astype(int)

                for box, track_id in zip(boxes, track_ids):
                    x1, y1, x2, y2 = map(int, box)
                    unique_track_ids.add(track_id)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        f"ID: {track_id}",
                        (x1, max(15, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

            # 2. OSD Teks: Total Mangga & Nomor Frame Saat Ini
            total_mangga_text = f"Total Mangga: {len(unique_track_ids)}"
            frame_text = f"Frame: {current_frame} / {total_frames}"

            # Tampilkan Total Mangga di Kiri Atas
            cv2.putText(
                frame,
                total_mangga_text,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2
            )

            # Tampilkan Nomor Frame tepat di bawah Total Mangga
            cv2.putText(
                frame,
                frame_text,
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )

            # Simpan frame yang sudah ditandai ke video output
            out.write(frame)

            # 3. Jeda beberapa milidetik per frame (Opsional)
            if FRAME_DELAY_SECONDS > 0:
                time.sleep(FRAME_DELAY_SECONDS)

        cap.release()
        out.release()

    else:
        # Jika Input Berupa Gambar
        frame = cv2.imread(input_path)
        results = model(source=frame, conf=0.20, verbose=False)[0]

        if hasattr(results, 'boxes') and len(results.boxes) > 0:
            boxes = results.boxes.xyxy.cpu().numpy()

            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box)
                track_id = i + 1
                unique_track_ids.add(track_id)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"ID: {track_id}",
                    (x1, max(15, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

        # Teks untuk gambar
        cv2.putText(
            frame,
            f"Total Mangga: {len(unique_track_ids)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2
        )
        cv2.putText(
            frame,
            "Frame: 1 / 1 (Image)",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )

        cv2.imwrite(output_path, frame)

    return render_template(
        'index.html',
        result_file=output_filename,
        total_count=len(unique_track_ids),
        is_video=is_video
    )


if __name__ == '__main__':
    app.run(debug=True, port=5000)