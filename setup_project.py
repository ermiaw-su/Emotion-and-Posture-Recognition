import os

# Definisi struktur folder
structure = [
    "dataset/emotion/train",
    "dataset/emotion/test",
    "dataset/posture/images",
    "dataset/posture/masks",
    "models",
]

# Definisi file kosong yang akan dibuat
files = [
    "utils.py",
    "train_emotion.py",
    "train_posture.py",
    "main.py",
    "requirements.txt"
]

def create_structure():
    # Buat Folder
    for folder in structure:
        os.makedirs(folder, exist_ok=True)
        print(f"[OK] Folder created: {folder}")

    # Buat File
    for file in files:
        with open(file, 'w') as f:
            pass # Membuat file kosong
        print(f"[OK] File created: {file}")

if __name__ == "__main__":
    create_structure()
    print("\n--- Setup Selesai! Hapus file ini jika tidak diperlukan lagi. ---")