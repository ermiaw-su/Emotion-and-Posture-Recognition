import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

def load_image(path, target_size=None, grayscale=False):
    """
    Fungsi helper untuk memuat gambar agar konsisten
    di training dan main app.
    """
    if not os.path.exists(path):
        print(f"[ERROR] Gambar tidak ditemukan: {path}")
        return None
    
    # Load gambar
    if grayscale:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    else:
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # Convert BGR ke RGB
        
    # Resize jika diminta
    if target_size:
        img = cv2.resize(img, target_size)
        
    # Normalisasi (0-1) - Penting untuk Neural Network
    img = img / 255.0
    
    return img

def test_utils():
    print("Utils module berhasil dimuat!")

if __name__ == "__main__":
    test_utils()