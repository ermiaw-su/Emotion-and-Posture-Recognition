# 🧠 AI Emotion & Posture Monitoring System

Project ini adalah sistem pemantauan cerdas berbasis **Computer Vision** yang mendeteksi **Emosi Wajah** dan **Postur Duduk** pengguna secara real-time. 

Sistem ini dirancang untuk memantau fokus dan kesejahteraan pengguna di depan komputer, dilengkapi dengan fitur **Black Box Logging** yang merekam data analisis ke dalam file Excel (CSV) secara otomatis.

## ✨ Fitur Utama
1.  **Emotion Recognition**: Mendeteksi 7 jenis emosi (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral) menggunakan Deep Learning (CNN).
2.  **Posture Correction**: Mendeteksi apakah pengguna duduk tegak atau membungkuk (slouching) menggunakan MediaPipe Pose.
3.  **Dual Input Mode**: Bisa bekerja menggunakan **Webcam (Live)** atau **File Video (Upload)**.
4.  **Auto-Logging System**: Menyimpan riwayat deteksi (Waktu, Emosi, Status Postur) ke file `.csv` untuk analisis lebih lanjut.

## 🛠️ Tech Stack & Dependencies
Project ini dibangun menggunakan Python 3.10 dengan kombinasi versi library khusus untuk stabilitas di Windows:

* **Python**: 3.10
* **TensorFlow**: 2.10.1 (Stable for Windows GPU/CPU)
* **MediaPipe**: 0.10.9
* **OpenCV**: 4.8.x
* **Protobuf**: 3.20.3 (Kunci agar TF dan MediaPipe kompatibel)

## 🚀 Instalasi (PENTING!)
Project ini sangat sensitif terhadap versi library. Ikuti langkah ini agar tidak terjadi error konflik (`AttributeError` atau `Protobuf error`).

1.  **Clone/Download Repo ini**
2.  **Buat Virtual Environment (Python 3.10)**:
    ```bash
    py -3.10 -m venv venv
    venv\Scripts\activate
    ```
3.  **Install "The Golden Combination" Libraries**:
    Jalankan perintah ini persis seperti tertulis:
    ```bash
    pip install tensorflow==2.10.1 mediapipe==0.10.9 protobuf==3.20.3 opencv-python numpy==1.24.3 scipy
    ```

## 📂 Cara Menjalankan

### 1. Training Model Emosi (Hanya sekali)
Sebelum menjalankan aplikasi utama, latih dulu "otak" AI-nya.
```bash
python train_emotion.py