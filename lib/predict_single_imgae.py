"""
Improved prediction script dengan OOD detection
Mendeteksi gambar yang bukan daun melon
"""

import numpy as np
import tensorflow as tf
from PIL import Image
import sys
import os

# === CONFIG ===
MODEL_PATH = r"D:\PBLS5\melonguard\lib\output\model_melon.tflite"
LABELS_PATH = r"D:\PBLS5\melonguard\lib\output\labels.txt"

# === THRESHOLDS untuk OOD Detection ===
# === THRESHOLDS untuk OOD Detection ===
MIN_CONFIDENCE = 0.55        # ⬆️ Naikkan dari 0.70 ke 0.85
MIN_TOP_GAP = 0.50           # ⬆️ Naikkan dari 0.40 ke 0.50
MAX_ENTROPY_THRESHOLD = 1.0  # ⬇️ Turunkan dari 1.2 ke 1.0

def load_model_and_labels():
    """Load TFLite model dan labels"""
    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    with open(LABELS_PATH, 'r') as f:
        labels = [line.strip() for line in f.readlines()]
    
    return interpreter, input_details, output_details, labels

def preprocess_image(image_path):
    """Preprocess image untuk prediksi"""
    img = Image.open(image_path).convert('RGB')
    img = img.resize((150, 150))
    img_array = np.array(img, dtype=np.float32)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array

def calculate_entropy(predictions):
    """
    Hitung entropy dari distribusi probabilitas
    Entropy tinggi = model bingung/tidak yakin
    """
    # Avoid log(0)
    predictions = np.clip(predictions, 1e-10, 1.0)
    entropy = -np.sum(predictions * np.log(predictions))
    return entropy

def is_out_of_distribution(predictions, top_conf, top_gap):
    """
    Multi-criteria OOD detection
    Returns: (is_ood, reason)
    """
    entropy = calculate_entropy(predictions)
    
    # Criterion 1: Low confidence
    if top_conf < MIN_CONFIDENCE:
        return True, f"Confidence terlalu rendah ({top_conf*100:.1f}% < {MIN_CONFIDENCE*100:.0f}%)"
    
    # Criterion 2: Small gap between top predictions
    if top_gap < MIN_TOP_GAP:
        return True, f"Model bingung - gap antar prediksi terlalu kecil ({top_gap*100:.1f}%)"
    
    # Criterion 3: High entropy (uniform distribution)
    if entropy > MAX_ENTROPY_THRESHOLD:
        return True, f"Distribusi probabilitas terlalu merata (entropy: {entropy:.2f})"
    
    # Criterion 4: Check if predictions are too uniform
    max_pred = np.max(predictions)
    mean_pred = np.mean(predictions)
    if max_pred < 2 * mean_pred:  # Top prediction tidak dominan
        return True, "Tidak ada prediksi yang dominan"
    
    return False, None

def predict(interpreter, input_details, output_details, labels, image_path):
    """Predict single image"""
    input_data = preprocess_image(image_path)
    
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    
    output_data = interpreter.get_tensor(output_details[0]['index'])
    predictions = output_data[0]
    
    # Get top 2 predictions
    top_indices = np.argsort(predictions)[-2:][::-1]
    top_idx = top_indices[0]
    second_idx = top_indices[1]
    
    top_label = labels[top_idx]
    top_conf = predictions[top_idx]
    second_conf = predictions[second_idx]
    
    top_gap = top_conf - second_conf
    
    return top_label, top_conf, top_gap, predictions

def print_result(image_path, label, confidence, gap, all_predictions, labels):
    """Print hasil dengan format rapi"""
    print("\n" + "="*70)
    print("📊 HASIL PREDIKSI - MELON DISEASE CLASSIFIER")
    print("="*70)
    print(f"📁 Image: {os.path.basename(image_path)}")
    
    # Calculate entropy
    entropy = calculate_entropy(all_predictions)
    
    # Check OOD
    is_ood, ood_reason = is_out_of_distribution(all_predictions, confidence, gap)
    
    print(f"\n🔍 Analisis Model:")
    print(f"   • Top Confidence: {confidence*100:.2f}%")
    print(f"   • Gap to 2nd: {gap*100:.2f}%")
    print(f"   • Entropy: {entropy:.3f} (lower = more certain)")
    
    if is_ood:
        print("\n" + "="*70)
        print("⚠️  PERINGATAN: GAMBAR DITOLAK (OUT-OF-DISTRIBUTION)")
        print("="*70)
        print(f"❌ Alasan: {ood_reason}")
        print("\n💡 Kemungkinan Penyebab:")
        print("   • Bukan gambar daun melon")
        print("   • Gambar terlalu blur atau gelap")
        print("   • Objek dalam gambar tidak sesuai dengan training data")
        print("   • Background terlalu dominan")
        print("\n🔧 Saran:")
        print("   • Pastikan gambar adalah DAUN MELON yang jelas")
        print("   • Ambil foto dengan pencahayaan baik")
        print("   • Fokus pada daun (tidak blur)")
        print("   • Hindari background yang ramai")
        print("\n📍 Prediksi Terbaik (TIDAK RELIABEL):")
        print(f"   {label} - {confidence*100:.2f}%")
        print("\n⚠️  JANGAN GUNAKAN PREDIKSI INI UNTUK KEPUTUSAN PENTING!")
        
    else:
        print("\n" + "="*70)
        print("✅ PREDIKSI VALID - Model Yakin dengan Hasilnya")
        print("="*70)
        print(f"\n🎯 Hasil Prediksi:")
        print(f"   Kelas: {label}")
        print(f"   Confidence: {confidence*100:.2f}%")
        print(f"   Status: ✅ Terpercaya")
    
    # Show all predictions
    print(f"\n📈 Distribusi Probabilitas:")
    print("-"*70)
    
    sorted_indices = np.argsort(all_predictions)[::-1]
    
    for idx in sorted_indices:
        conf = all_predictions[idx]
        bar_length = int(conf * 50)
        bar = "█" * bar_length + "░" * (50 - bar_length)
        marker = "👈" if idx == sorted_indices[0] else "  "
        print(f"  {labels[idx]:20s} [{bar}] {conf*100:6.2f}% {marker}")
    
    print("="*70 + "\n")

if __name__ == "__main__":
    print("🍉 Melon Disease Classifier - Improved OOD Detection\n")
    
    if len(sys.argv) < 2:
        print("❌ Usage: python predict_single_image_improved.py <image_path>")
        print("\nExample:")
        print('  python predict_single_image_improved.py "D:/images/leaf.jpg"')
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    # Validate files
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model not found: {MODEL_PATH}")
        sys.exit(1)
    
    if not os.path.exists(LABELS_PATH):
        print(f"❌ Labels not found: {LABELS_PATH}")
        sys.exit(1)
    
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        sys.exit(1)
    
    print("🔧 Loading model...")
    interpreter, input_details, output_details, labels = load_model_and_labels()
    print(f"✅ Model loaded successfully")
    print(f"✅ Classes: {labels}\n")
    
    print(f"🔍 Analyzing image: {os.path.basename(image_path)}")
    
    try:
        label, confidence, gap, all_preds = predict(
            interpreter, input_details, output_details, labels, image_path
        )
        
        print_result(image_path, label, confidence, gap, all_preds, labels)
        
    except Exception as e:
        print(f"\n❌ Error during prediction: {e}")
        import traceback
        traceback.print_exc()