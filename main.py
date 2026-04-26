import cv2
import requests
import time
import os
from ultralytics import YOLO

# ================= CONFIG =================

# Pakai tanpa ?tcp → TCP di-set via environment

# RTSP_URL = ""
RTSP_URL = ""

# Paksa RTSP pakai TCP (fix packet drop)
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best.pt")

TELEGRAM_TOKEN = ""
CHAT_ID = ""

CONF_THRESHOLD = 0.5
TRIGGER_COUNT = 3

# kirim maksimal tiap 1 jam
COOLDOWN = 3600  

# sesuaikan dengan class model kamu
SAMPAH_CLASSES = [0]

# =========================================

print("🚀 Loading model...")
model = YOLO(MODEL_PATH)

print("📡 Connecting to stream...")
cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

last_sent = 0
last_state = False  # untuk detect perubahan kondisi

# ================= TELEGRAM =================

def send_telegram(text):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    requests.post(url, data={
        "chat_id": CHAT_ID,
        "text": text
    })

def send_photo(frame):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
    _, img = cv2.imencode('.jpg', frame)

    requests.post(
        url,
        files={"photo": ("image.jpg", img.tobytes())},
        data={"chat_id": CHAT_ID}
    )

# ===========================================

print("✅ YOLO monitoring started...")

while True:
    ret, frame = cap.read()

    # 🔴 handle frame kosong / reconnect
    if not ret or frame is None:
        print("⚠️ Frame kosong / reconnecting...")
        time.sleep(1)
        cap.release()
        cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
        continue

    # 🔵 inference
    results = model(frame, verbose=False)

    sampah_count = 0

    # 🔴 fix NoneType error
    if results and results[0].boxes is not None:
        for box in results[0].boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])

            if cls in SAMPAH_CLASSES and conf > CONF_THRESHOLD:
                sampah_count += 1

    now = time.time()

    # 🟢 kondisi saat ini
    current_state = sampah_count >= TRIGGER_COUNT

    # 🔥 SMART ALERT LOGIC
    if current_state:
        # kirim kalau:
        # 1. kondisi baru muncul
        # 2. atau sudah lewat 1 jam
        if (not last_state) or (now - last_sent > COOLDOWN):
            print(f"🚨 Sampah detected: {sampah_count}")

            annotated = results[0].plot()
            send_photo(annotated)

            last_sent = now

    # update state
    last_state = current_state

    # 🖥️ display
    annotated = results[0].plot()
    cv2.imshow("YOLO Monitor", annotated)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()