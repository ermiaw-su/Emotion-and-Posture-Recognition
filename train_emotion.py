import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Dropout, Flatten, BatchNormalization
from tensorflow.keras.optimizers import Adam

# --- 1. KONFIGURASI ---
TRAIN_DIR = 'dataset/emotion/train'
TEST_DIR = 'dataset/emotion/test'
IMG_SIZE = (48, 48)  # Ukuran standar FER2013
BATCH_SIZE = 64
EPOCHS = 25          # Bisa ditambah jika akurasi kurang (misal: 50)

def build_model():
    """
    Membangun arsitektur CNN sederhana namun efektif untuk pengenalan wajah.
    """
    model = Sequential([
        # Block 1
        Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(48, 48, 1)),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # Block 2
        Conv2D(64, kernel_size=(3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # Block 3
        Conv2D(128, kernel_size=(3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # Flatten & Dense
        Flatten(),
        Dense(512, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(7, activation='softmax') # 7 Kelas Emosi (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral)
    ])

    model.compile(optimizer=Adam(learning_rate=0.0001),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def main():
    # --- 2. DATA GENERATOR (Augmentasi Data) ---
    # Agar model lebih pintar, kita "mengacak" gambar sedikit (zoom, geser, balik horizontal)
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=10,
        zoom_range=0.1,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True
    )

    test_datagen = ImageDataGenerator(rescale=1./255)

    print("[INFO] Memuat data training...")
    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        color_mode='grayscale', # Hemat memori & lebih cepat
        class_mode='categorical'
    )

    print("[INFO] Memuat data validasi...")
    validation_generator = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        color_mode='grayscale',
        class_mode='categorical'
    )

    # --- 3. TRAINING ---
    model = build_model()
    print(model.summary())

    print("[INFO] Mulai Training (ini akan memakan waktu)...")
    history = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=validation_generator,
        validation_steps=validation_generator.samples // BATCH_SIZE
    )

    # --- 4. SIMPAN MODEL ---
    if not os.path.exists('models'):
        os.makedirs('models')
        
    model.save('models/emotion_model.h5')
    print("[SUCCESS] Model berhasil disimpan di models/emotion_model.h5")

if __name__ == "__main__":
    main()