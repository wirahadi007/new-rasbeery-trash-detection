import cv2
import requests
import time
import os
from ultralytics import YOLO

# ================= CONFIG =================

RTSP_URL = ""  # isi RTSP camera kamu

# Paksa RTSP pakai TCP
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best.pt")

# TELEGRAM
TELEGRAM_TOKEN = ""
CHAT_ID = ""

# YOLO
CONF_THRESHOLD = 0.5
TRIGGER_COUNT = 3

# kirim maksimal tiap 1 jam
COOLDOWN = 3600  

# ====== CLASS INDEX (SESUAIKAN DENGAN MODEL) ======
# contoh:
# 0 = organik
# 1 = daun
# 2 = plastik
# 3 = kaleng
ORGANIK_CLASSES = [0, 1]
ANORGANIK_CLASSES = [2, 3]

# ================================================

print("🚀 Loading model...")
model = YOLO(MODEL_PATH)
print("Model classes:", model.names)

print("📡 Connecting to stream...")
cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

last_sent = 0
last_state = False

# ================= TELEGRAM =================

def send_photo(frame, caption):
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
        _, img = cv2.imencode(".jpg", frame)

        requests.post(
            url,
            files={"photo": ("sampah.jpg", img.tobytes())},
            data={
                "chat_id": CHAT_ID,
                "caption": caption
            },
            timeout=10
        )
    except Exception as e:
        print("Telegram error:", e)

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

    organik_count = 0
    anorganik_count = 0
    total_sampah = 0

    # 🔴 aman dari NoneType
    if results and results[0].boxes is not None:
        for box in results[0].boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])

            if conf < CONF_THRESHOLD:
                continue

            if cls in ORGANIK_CLASSES:
                organik_count += 1
                total_sampah += 1

            elif cls in ANORGANIK_CLASSES:
                anorganik_count += 1
                total_sampah += 1

    # ================= PERCENTAGE =================
    if total_sampah > 0:
        organik_pct = (organik_count / total_sampah) * 100
        anorganik_pct = (anorganik_count / total_sampah) * 100
    else:
        organik_pct = 0
        anorganik_pct = 0

    now = time.time()
    current_state = total_sampah >= TRIGGER_COUNT

    # ================= ALERT LOGIC =================
    if current_state:
        if (not last_state) or (now - last_sent > COOLDOWN):
            print(f"🚨 Sampah detected: {total_sampah}")

            annotated = results[0].plot()

            caption = (
                f"🚨 Sampah Terdeteksi\n\n"
                f"🗑️ Total Sampah : {total_sampah}\n"
                f"🍃 Organik      : {organik_count} ({organik_pct:.1f}%)\n"
                f"🧴 Anorganik    : {anorganik_count} ({anorganik_pct:.1f}%)"
            )

            send_photo(annotated, caption)
            last_sent = now

    last_state = current_state

    annotated = results[0].plot()

    cv2.putText(annotated, f"Total: {total_sampah}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.putText(annotated,
                f"Organik: {organik_count} ({organik_pct:.1f}%)",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.putText(annotated,
                f"Anorganik: {anorganik_count} ({anorganik_pct:.1f}%)",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    cv2.imshow("YOLO Sampah Monitor", annotated)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
