import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
import os
import csv
from datetime import datetime

# --- 1. KONFIGURASI (USER SETTING) ---

# PILIH SUMBER INPUT:
# Isi dengan angka 0 untuk Webcam
# Isi dengan "nama_video.mp4" untuk memproses video file
# INPUT_SOURCE = 0  
INPUT_SOURCE = "test.mp4" # <--- Contoh kalau mau pakai video

EMOTION_MODEL_PATH = 'models/emotion_model.h5'
EMOTION_LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Siapkan nama file Log (Format: log_TahunBulanTanggal_JamMenit.csv)
timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_FILENAME = f"laporan_monitoring_{timestamp_str}.csv"

# --- 2. SETUP LOGGING (EXCEL/CSV) ---
print(f"[INFO] Membuat file log: {LOG_FILENAME}")
log_file = open(LOG_FILENAME, mode='w', newline='')
log_writer = csv.writer(log_file, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)
# Tulis Header (Judul Kolom)
log_writer.writerow(['Timestamp', 'Sumber', 'Emosi Terdeteksi', 'Confidence (%)', 'Status Postur', 'Jarak Hidung-Bahu'])

# --- 3. LOAD AI MODELS ---
print("[INFO] Loading Models...")
if not os.path.exists(EMOTION_MODEL_PATH):
    print("[ERROR] Model emosi tidak ditemukan!")
    exit()

emotion_model = load_model(EMOTION_MODEL_PATH)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

def preprocess_face(frame, face_box):
    x, y, w, h = face_box
    face_img = frame[y:y+h, x:x+w]
    try:
        face_gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        face_resized = cv2.resize(face_gray, (48, 48))
        face_normalized = face_resized / 255.0
        face_reshaped = np.reshape(face_normalized, (1, 48, 48, 1))
        return face_reshaped
    except:
        return None

# --- 4. MULAI PROSES ---
cap = cv2.VideoCapture(INPUT_SOURCE)

if not cap.isOpened():
    print(f"[ERROR] Tidak bisa membuka input: {INPUT_SOURCE}")
    exit()

print("[INFO] System Started. Tekan 'q' untuk stop.")

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("[INFO] Video selesai atau kamera terputus.")
        break

    # Jika pakai kamera depan, kita flip. Kalau video, biasanya tidak perlu.
    if INPUT_SOURCE == 0 or INPUT_SOURCE == 1:
        frame = cv2.flip(frame, 1)
    
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb_frame)
    
    # -- A. Analisa Postur --
    posture_status = "Tidak Terdeteksi"
    vertical_dist = 0.0
    color_posture = (200, 200, 200)

    if results.pose_landmarks:
        mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        landmarks = results.pose_landmarks.landmark
        
        nose = [landmarks[mp_pose.PoseLandmark.NOSE.value].x, landmarks[mp_pose.PoseLandmark.NOSE.value].y]
        shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
        
        vertical_dist = abs(nose[1] - shoulder[1])
        
        # Logika Postur
        if vertical_dist < 0.15: 
            posture_status = "BURUK (Membungkuk)"
            color_posture = (0, 0, 255)
        else:
            posture_status = "BAIK (Tegak)"
            color_posture = (0, 255, 0)

    # -- B. Analisa Emosi --
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.3, minNeighbors=5)
    
    current_emotion = "Netral/Tidak Ada Wajah"
    current_conf = 0.0

    if len(faces) > 0:
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 255, 0), 2)
            processed = preprocess_face(frame, (x, y, w, h))
            
            if processed is not None:
                pred = emotion_model.predict(processed, verbose=0)
                idx = np.argmax(pred)
                current_emotion = EMOTION_LABELS[idx]
                current_conf = pred[0][idx] * 100
                
                text = f"{current_emotion} ({current_conf:.1f}%)"
                cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    
    # -- C. LOGGING KE FILE CSV --
    # Kita catat setiap frame (atau bisa diatur per detik)
    now = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    
    # Tulis baris baru di Excel
    log_writer.writerow([
        now, 
        "Webcam" if INPUT_SOURCE == 0 else "Video File",
        current_emotion, 
        f"{current_conf:.2f}", 
        posture_status, 
        f"{vertical_dist:.4f}"
    ])

    # -- Tampilan --
    cv2.rectangle(frame, (0,0), (400, 50), (0,0,0), -1)
    cv2.putText(frame, f"Postur: {posture_status}", (10, 35), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_posture, 2)
    
    # Info Logging di layar
    cv2.putText(frame, "Merekam Log...", (10, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)

    cv2.imshow('AI Monitoring Framework v2', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
log_file.close() # Penting: Tutup file agar data tersimpan
print(f"[INFO] Selesai. Log tersimpan di: {LOG_FILENAME}")