"""
Upload SEMUA dataset (5 kelas) ke Firebase Storage sekaligus
Struktur lokal: D:/DATA (D:)/melonFILE/Dataset/
"""

import os
import firebase_admin
from firebase_admin import credentials, storage
from PIL import Image
from tqdm import tqdm

# === CONFIG ===
LOCAL_DATASET_ROOT = r"D:\melonFILE\Dataset"  # Sesuaikan dengan path Anda
FIREBASE_CRED = r"D:\melonFILE\uilogin-c62bc-firebase-adminsdk-lvldt-691a13321c.json"
FIREBASE_BUCKET = "uilogin-c62bc.appspot.com"

# Kelas yang akan diupload
CLASSES = [
    "Downy_Mildew",
    "Healthy", 
    "Leaf_Blight",
    "Powdery_Mildew",
    "Unknown"
]

def validate_local_dataset():
    """Validasi struktur folder lokal"""
    print("="*70)
    print("🔍 VALIDATING LOCAL DATASET STRUCTURE")
    print("="*70)
    
    if not os.path.exists(LOCAL_DATASET_ROOT):
        print(f"❌ Root folder tidak ditemukan: {LOCAL_DATASET_ROOT}")
        print("\n💡 Struktur yang diharapkan:")
        print(f"   {LOCAL_DATASET_ROOT}/")
        print("   ├── Downy_Mildew/")
        print("   ├── Healthy/")
        print("   ├── Leaf_Blight/")
        print("   ├── Powdery_Mildew/")
        print("   └── Unknown/")
        return False
    
    print(f"✅ Root folder ditemukan: {LOCAL_DATASET_ROOT}\n")
    
    # Check setiap kelas
    dataset_summary = {}
    total_images = 0
    missing_classes = []
    
    for class_name in CLASSES:
        class_path = os.path.join(LOCAL_DATASET_ROOT, class_name)
        
        if not os.path.exists(class_path):
            print(f"⚠️  {class_name:20s}: FOLDER TIDAK ADA")
            missing_classes.append(class_name)
            dataset_summary[class_name] = 0
            continue
        
        # Count images
        images = [f for f in os.listdir(class_path) 
                  if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        dataset_summary[class_name] = len(images)
        total_images += len(images)
        
        # Status
        if len(images) == 0:
            print(f"⚠️  {class_name:20s}: 0 images (KOSONG!)")
        elif len(images) < 50:
            print(f"⚠️  {class_name:20s}: {len(images):4d} images (Terlalu sedikit!)")
        elif len(images) < 100:
            print(f"✅ {class_name:20s}: {len(images):4d} images (Cukup)")
        else:
            print(f"✅ {class_name:20s}: {len(images):4d} images (Bagus!)")
    
    print("-"*70)
    print(f"📊 Total Images: {total_images}")
    print("="*70)
    
    # Warnings
    if missing_classes:
        print(f"\n⚠️  WARNING: {len(missing_classes)} kelas tidak ditemukan!")
        print("   Missing:", ", ".join(missing_classes))
        
        proceed = input("\n❓ Lanjut upload tanpa kelas ini? (y/n): ").lower()
        if proceed != 'y':
            print("❌ Upload dibatalkan")
            return False
    
    if total_images < 500:
        print(f"\n⚠️  WARNING: Total gambar terlalu sedikit ({total_images})")
        print("💡 Minimum recommended: 1000+ images untuk 5 kelas")
        
        proceed = input("\n❓ Tetap lanjut upload? (y/n): ").lower()
        if proceed != 'y':
            print("❌ Upload dibatalkan")
            return False
    
    return dataset_summary

def validate_images_in_folder(folder_path):
    """Validasi dan perbaiki gambar dalam folder"""
    images = [f for f in os.listdir(folder_path) 
              if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    
    valid_images = []
    corrupted = []
    
    for img_file in images:
        img_path = os.path.join(folder_path, img_file)
        
        try:
            # Test open
            img = Image.open(img_path)
            img.verify()
            
            # Reopen and check mode
            img = Image.open(img_path)
            
            # Convert to RGB if needed
            if img.mode != 'RGB':
                img = img.convert('RGB')
                img.save(img_path)
            
            valid_images.append(img_file)
            
        except Exception as e:
            corrupted.append((img_file, str(e)))
    
    return valid_images, corrupted

def upload_class_to_firebase(bucket, class_name, local_folder, firebase_prefix="Dataset"):
    """Upload satu kelas ke Firebase"""
    
    if not os.path.exists(local_folder):
        print(f"⚠️  Skip {class_name}: Folder tidak ada")
        return 0
    
    print(f"\n📤 Uploading class: {class_name}")
    print("-"*70)
    
    # Validate images
    print("   🔍 Validating images...")
    valid_images, corrupted = validate_images_in_folder(local_folder)
    
    if corrupted:
        print(f"   ⚠️  Found {len(corrupted)} corrupted files:")
        for img_file, error in corrupted[:5]:  # Show first 5
            print(f"      • {img_file}: {error}")
        if len(corrupted) > 5:
            print(f"      ... and {len(corrupted) - 5} more")
        
        # Delete corrupted
        delete = input("   ❓ Delete corrupted files? (y/n): ").lower()
        if delete == 'y':
            for img_file, _ in corrupted:
                os.remove(os.path.join(local_folder, img_file))
                print(f"      🗑️  Deleted: {img_file}")
    
    if not valid_images:
        print(f"   ❌ No valid images in {class_name}")
        return 0
    
    print(f"   ✅ Valid images: {len(valid_images)}")
    
    # Upload with progress bar
    uploaded = 0
    failed = []
    
    print(f"   🚀 Uploading to Firebase Storage...")
    
    for img_file in tqdm(valid_images, desc=f"   {class_name}", ncols=70):
        local_path = os.path.join(local_folder, img_file)
        firebase_path = f"{firebase_prefix}/{class_name}/{img_file}"
        
        try:
            blob = bucket.blob(firebase_path)
            blob.upload_from_filename(local_path)
            uploaded += 1
            
        except Exception as e:
            failed.append((img_file, str(e)))
    
    if failed:
        print(f"   ⚠️  Failed to upload {len(failed)} files")
        for img_file, error in failed[:3]:
            print(f"      • {img_file}: {error}")
    
    print(f"   ✅ Successfully uploaded: {uploaded}/{len(valid_images)}")
    
    return uploaded

def clear_firebase_dataset(bucket, prefix="Dataset"):
    """Hapus dataset lama di Firebase (optional)"""
    print("\n🗑️  Checking existing dataset in Firebase...")
    
    blobs = list(bucket.list_blobs(prefix=prefix))
    
    if not blobs:
        print("✅ Firebase Storage kosong, tidak ada yang perlu dihapus")
        return True
    
    print(f"⚠️  Found {len(blobs)} existing files in Firebase Storage")
    print("💡 Files akan DITIMPA saat upload (overwrite)")
    
    delete = input("\n❓ Hapus semua file lama di Firebase dulu? (y/n): ").lower()
    
    if delete == 'y':
        print("🗑️  Deleting old files...")
        deleted = 0
        
        for blob in tqdm(blobs, desc="Deleting", ncols=70):
            try:
                blob.delete()
                deleted += 1
            except:
                pass
        
        print(f"✅ Deleted {deleted} files")
        return True
    else:
        print("⏭️  Skip deletion, files akan di-overwrite saat upload")
        return True

def verify_firebase_upload(bucket, prefix="Dataset"):
    """Verify hasil upload di Firebase"""
    print("\n" + "="*70)
    print("🔍 VERIFYING FIREBASE STORAGE")
    print("="*70)
    
    blobs = bucket.list_blobs(prefix=prefix)
    
    class_counts = {}
    
    for blob in blobs:
        if blob.name.endswith('/'):
            continue
        
        # Extract class name
        parts = blob.name.split('/')
        if len(parts) >= 2:
            class_name = parts[1]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
    
    print("\n📊 Firebase Storage - Upload Summary:")
    print("-"*70)
    
    if not class_counts:
        print("❌ Tidak ada data di Firebase!")
        return False
    
    total = 0
    for class_name in CLASSES:
        count = class_counts.get(class_name, 0)
        total += count
        
        if count == 0:
            print(f"  ❌ {class_name:20s}: {count:4d} images (KOSONG!)")
        else:
            print(f"  ✅ {class_name:20s}: {count:4d} images")
    
    print("-"*70)
    print(f"  📊 TOTAL: {total} images")
    print("="*70)
    
    return total > 0

def main():
    print("="*70)
    print("🍉 MELON GUARD - UPLOAD ALL DATASET TO FIREBASE")
    print("="*70)
    print(f"\n📁 Local Dataset: {LOCAL_DATASET_ROOT}")
    print(f"☁️  Firebase Bucket: {FIREBASE_BUCKET}")
    print(f"📦 Classes to upload: {len(CLASSES)}")
    
    # Step 1: Validate local
    print("\n" + "="*70)
    print("STEP 1: Validate Local Dataset")
    print("="*70)
    
    dataset_summary = validate_local_dataset()
    
    if not dataset_summary:
        print("\n❌ Validation failed!")
        return
    
    # Confirm
    print("\n" + "="*70)
    proceed = input("❓ Lanjut upload semua ke Firebase? (y/n): ").lower()
    if proceed != 'y':
        print("❌ Upload dibatalkan")
        return
    
    # Step 2: Initialize Firebase
    print("\n" + "="*70)
    print("STEP 2: Initialize Firebase")
    print("="*70)
    
    try:
        if not firebase_admin._apps:
            cred = credentials.Certificate(FIREBASE_CRED)
            firebase_admin.initialize_app(cred, {
                'storageBucket': FIREBASE_BUCKET
            })
        
        bucket = storage.bucket()
        print("✅ Firebase initialized")
        
    except Exception as e:
        print(f"❌ Firebase initialization failed: {e}")
        return
    
    # Step 3: Clear old data (optional)
    print("\n" + "="*70)
    print("STEP 3: Clean Firebase Storage")
    print("="*70)
    
    clear_firebase_dataset(bucket)
    
    # Step 4: Upload each class
    print("\n" + "="*70)
    print("STEP 4: Upload Dataset")
    print("="*70)
    
    total_uploaded = 0
    
    for class_name in CLASSES:
        local_folder = os.path.join(LOCAL_DATASET_ROOT, class_name)
        uploaded = upload_class_to_firebase(bucket, class_name, local_folder)
        total_uploaded += uploaded
    
    # Step 5: Verify
    print("\n" + "="*70)
    print("STEP 5: Verify Upload")
    print("="*70)
    
    verify_firebase_upload(bucket)
    
    # Done
    print("\n" + "="*70)
    print("🎉 UPLOAD COMPLETE!")
    print("="*70)
    print(f"✅ Total uploaded: {total_uploaded} images")
    print(f"☁️  Location: gs://{FIREBASE_BUCKET}/Dataset/")
    print("\n🚀 NEXT STEP:")
    print("   python train_melon_model_with_unknown.py")
    print("="*70)

if __name__ == "__main__":
    # Install tqdm jika belum ada
    try:
        from tqdm import tqdm
    except ImportError:
        print("⚠️  Installing tqdm for progress bar...")
        import subprocess
        subprocess.check_call(["pip", "install", "tqdm"])
        from tqdm import tqdm
    
    main()