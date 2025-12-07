# === train_melon_model_with_unknown.py ===
"""
Training dengan kelas Unknown untuk mendeteksi out-of-distribution images
"""

import os
import shutil
import glob
import tempfile
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, BatchNormalization
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import firebase_admin
from firebase_admin import credentials, storage
import splitfolders

# === 1️⃣ Inisialisasi Firebase ===
cred_path = r"D:\melonFILE\uilogin-c62bc-firebase-adminsdk-lvldt-691a13321c.json"
cred = credentials.Certificate(cred_path)
firebase_admin.initialize_app(cred, {'storageBucket': 'uilogin-c62bc.appspot.com'})
bucket = storage.bucket()

# === 2️⃣ Download Dataset dari Firebase ===
def download_folder_from_firebase(prefix, local_dir):
    blobs = bucket.list_blobs(prefix=prefix)
    for blob in blobs:
        if blob.name.endswith('/'):
            continue
        local_path = os.path.join(local_dir, os.path.relpath(blob.name, prefix))
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        blob.download_to_filename(local_path)
        print(f"📥 Downloaded: {blob.name}")

dataset_dir = tempfile.mkdtemp()
print(f"\n📂 Folder dataset sementara: {dataset_dir}")

download_folder_from_firebase("Dataset", dataset_dir)
print("✅ Dataset berhasil diunduh!\n")

# === 3️⃣ Cleanup Duplicate Folders ===
print("\n🔧 Membersihkan duplikasi folder...")
folder_mapping = {
    "Downy Mildew": "Downy_Mildew",
    "Leaf Blight": "Leaf_Blight",
    "Powdery Mildew": "Powdery_Mildew",
}

for old_name, new_name in folder_mapping.items():
    old_path = os.path.join(dataset_dir, old_name)
    new_path = os.path.join(dataset_dir, new_name)

    if os.path.exists(old_path):
        os.makedirs(new_path, exist_ok=True)
        for file in os.listdir(old_path):
            shutil.move(os.path.join(old_path, file), os.path.join(new_path, file))
        os.rmdir(old_path)
        print(f"✅ Merged: {old_name} → {new_name}")

print("✅ Dataset cleanup selesai!\n")

# === 🆕 4️⃣ CREATE UNKNOWN CLASS ===
print("\n" + "="*60)
print("🆕 MEMBUAT KELAS 'UNKNOWN' (NON-MELON)")
print("="*60)

# Download dataset Unknown dari Firebase (jika ada)
unknown_dir = os.path.join(dataset_dir, "Unknown")
os.makedirs(unknown_dir, exist_ok=True)

try:
    download_folder_from_firebase("Dataset/Unknown", unknown_dir)
    print(f"✅ Downloaded Unknown dataset dari Firebase")
except Exception as e:
    print(f"⚠️  Tidak ada folder Unknown di Firebase: {e}")
    print("💡 PENTING: Tambahkan gambar non-melon ke Firebase di folder 'Dataset/Unknown'")
    print("   Contoh: orang, hewan, kendaraan, tanaman lain, background, dll.")
    print("\n🔧 Untuk sekarang, kita skip kelas Unknown...")
    print("   Model akan tetap trained, tapi tanpa deteksi OOD yang optimal.")

# Cek jumlah gambar Unknown
unknown_count = len(glob.glob(os.path.join(unknown_dir, "*.*")))
print(f"\n📊 Jumlah gambar Unknown: {unknown_count}")

if unknown_count == 0:
    print("\n⚠️  WARNING: Tidak ada data Unknown!")
    print("💡 Sangat disarankan untuk menambahkan ~200-500 gambar non-melon")
    print("   untuk meningkatkan deteksi out-of-distribution.")
    
    # Optional: Hapus folder Unknown jika kosong
    if os.path.exists(unknown_dir):
        os.rmdir(unknown_dir)

# === Split Dataset (70/20/10) ===
split_dir = r"D:\melonFILE\DatasetSplit"
train_dir = os.path.join(split_dir, "train")
val_dir = os.path.join(split_dir, "val")
test_dir = os.path.join(split_dir, "test")

# Hapus split lama jika ada
if os.path.exists(split_dir):
    shutil.rmtree(split_dir)

splitfolders.ratio(
    dataset_dir,
    output=split_dir,
    seed=42,
    ratio=(0.7, 0.2, 0.1)
)

print("📌 Dataset sukses dipisah → Train / Val / Test")

# === 5️⃣ Data Augmentation ===
datagen_train = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.25,
    height_shift_range=0.25,
    shear_range=0.22,
    zoom_range=0.25,
    brightness_range=[0.65, 1.35],
    horizontal_flip=True,
    vertical_flip=False,
    fill_mode='nearest'
)

datagen_val = ImageDataGenerator(rescale=1./255)

train_data = datagen_train.flow_from_directory(
    train_dir,
    target_size=(150,150),
    batch_size=32,
    class_mode='categorical'
)

val_data = datagen_val.flow_from_directory(
    val_dir,
    target_size=(150,150),
    batch_size=32,
    class_mode='categorical'
)

test_data = datagen_val.flow_from_directory(
    test_dir,
    target_size=(150,150),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

print("\n📊 Kelas terdeteksi:", train_data.class_indices)
print(f"📈 Total training samples: {train_data.samples}")
print(f"📉 Total validation samples: {val_data.samples}")
print(f"📊 Total test samples: {test_data.samples}")

# === 6️⃣ Model dengan Label Smoothing untuk OOD Detection ===
base_model = MobileNetV2(input_shape=(150, 150, 3), include_top=False, weights='imagenet')
base_model.trainable = False

model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    BatchNormalization(),
    Dense(256, activation='relu'),
    Dropout(0.35),
    BatchNormalization(),
    Dense(128, activation='relu'),
    Dropout(0.35),
    Dense(train_data.num_classes, activation='softmax')
])

# 🆕 GUNAKAN LABEL SMOOTHING untuk better OOD detection
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0007),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),  # 🆕 TAMBAHKAN INI
    metrics=['accuracy']
)

# === CALLBACKS ===
os.makedirs("output", exist_ok=True)
callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=8,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.4,
        patience=3,
        min_lr=1e-7,
        verbose=1
    ),
    ModelCheckpoint(
        'output/melon_model_best.h5',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

# === 7️⃣ TRAINING PHASE 1 ===
print("\n" + "="*60)
print("🚀 TRAINING PHASE 1 — Freeze Base Model")
print("="*60)
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=20,
    callbacks=callbacks,
    verbose=1
)

# === 8️⃣ Fine Tuning Phase 2 ===
base_model.trainable = True
for layer in base_model.layers[:100]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.00005),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=['accuracy']
)

print("\n" + "="*60)
print("🔥 TRAINING PHASE 2 — Fine Tuning")
print("="*60)
history_fine = model.fit(
    train_data,
    validation_data=val_data,
    epochs=15,
    callbacks=callbacks,
    verbose=1
)

# === 9️⃣ Save Model ===
model.save("output/melon_model.h5")
print("\n✅ Model H5 tersimpan: output/melon_model.h5")

# === 🔟 Convert to TFLite ===
best_model = tf.keras.models.load_model("output/melon_model_best.h5")
converter = tf.lite.TFLiteConverter.from_keras_model(best_model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open("output/model_melon.tflite", "wb") as f:
    f.write(tflite_model)
print("✅ Model TFLite tersimpan: output/model_melon.tflite")

# === Save labels ===
labels = [None] * len(train_data.class_indices)
for label, index in train_data.class_indices.items():
    labels[index] = label

with open("output/labels.txt", "w") as f:
    f.write("\n".join(labels))

print("\n📋 Urutan label:", labels)

# === 🧪 Evaluasi Test ===
print("\n" + "="*60)
print("🧪 EVALUASI AKHIR PADA TEST SET")
print("="*60)

try:
    loss, acc = best_model.evaluate(test_data, verbose=1)
    print(f"\n🎯 Akurasi Testing: {acc*100:.2f}% | Loss: {loss:.4f}")
    
    # Per-class accuracy
    from sklearn.metrics import classification_report, confusion_matrix
    import numpy as np
    import seaborn as sns
    import matplotlib.pyplot as plt

    predictions = best_model.predict(test_data)
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_data.classes

    print("\n📊 Classification Report:")
    print(classification_report(y_true, y_pred, target_names=labels))
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('output/confusion_matrix.png')
    print("\n✅ Confusion matrix saved: output/confusion_matrix.png")
    
except Exception as e:
    print(f"\n⚠️  Error saat evaluasi test set: {e}")
    loss, acc = 0, 0

# === 🚀 UPLOAD FIREBASE ===
from google.cloud import storage

def upload_to_firebase(local_path, bucket_path):
    client = storage.Client.from_service_account_json(cred_path)
    bucket = client.bucket("uilogin-c62bc.appspot.com")
    blob = bucket.blob(bucket_path)
    blob.upload_from_filename(local_path)
    print(f"🚀 Upload: {bucket_path}")

print("\n" + "="*60)
print("📤 UPLOADING MODELS TO FIREBASE STORAGE")
print("="*60)

upload_to_firebase("output/melon_model.h5", "models/melon_model.h5")
upload_to_firebase("output/labels.txt", "models/labels.txt")
upload_to_firebase("output/model_melon.tflite", "models/model_melon.tflite")

print("\n" + "="*60)
print("🎉 TRAINING SELESAI!")
print("="*60)
print(f"✅ Test Accuracy: {acc*100:.2f}%")
print(f"✅ Model berhasil di-upload ke Firebase Storage")
print(f"✅ Ready untuk digunakan di aplikasi Flutter!")

# 🆕 WARNING jika tidak ada Unknown class
if "Unknown" not in labels and "unknown" not in labels:
    print("\n⚠️  PERHATIAN: Model dilatih TANPA kelas 'Unknown'")
    print("💡 Untuk deteksi OOD yang lebih baik:")
    print("   1. Kumpulkan 200-500 gambar non-melon (orang, hewan, kendaraan, dll)")
    print("   2. Upload ke Firebase Storage: Dataset/Unknown/")
    print("   3. Training ulang dengan script ini")
    print("   4. Gunakan predict_single_image_improved.py untuk prediksi")
else:
    print(f"\n✅ Model memiliki kelas Unknown dengan {train_data.class_indices.get('Unknown', 0)} samples")
    print("✅ Deteksi out-of-distribution akan lebih akurat!")

print("="*60)