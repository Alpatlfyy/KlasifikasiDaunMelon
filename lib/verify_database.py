"""
Quick verification script - Check Firebase Storage dataset
"""

import firebase_admin
from firebase_admin import credentials, storage

# === CONFIG ===
FIREBASE_CRED = r"D:\melonFILE\uilogin-c62bc-firebase-adminsdk-lvldt-691a13321c.json"
FIREBASE_BUCKET = "uilogin-c62bc.appspot.com"

def verify_dataset():
    print("="*70)
    print("🔍 VERIFYING FIREBASE STORAGE DATASET")
    print("="*70)
    
    try:
        # Initialize Firebase
        if not firebase_admin._apps:
            cred = credentials.Certificate(FIREBASE_CRED)
            firebase_admin.initialize_app(cred, {
                'storageBucket': FIREBASE_BUCKET
            })
        
        bucket = storage.bucket()
        
        # Count files per class
        print("\n📊 Counting files in Firebase Storage...\n")
        
        blobs = bucket.list_blobs(prefix="Dataset/")
        
        class_counts = {}
        
        for blob in blobs:
            if blob.name.endswith('/'):
                continue
            
            parts = blob.name.split('/')
            if len(parts) >= 2:
                class_name = parts[1]
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        # Display results
        print("📁 Dataset Summary:")
        print("-"*70)
        
        total = 0
        classes = ['Downy_Mildew', 'Healthy', 'Leaf_Blight', 'Powdery_Mildew', 'Unknown']
        
        for class_name in classes:
            count = class_counts.get(class_name, 0)
            total += count
            
            if count == 0:
                status = "❌ KOSONG!"
            elif count < 50:
                status = "⚠️  Terlalu sedikit"
            elif count < 100:
                status = "✅ Cukup"
            else:
                status = "✅ Bagus!"
            
            print(f"  {class_name:20s}: {count:4d} images  {status}")
        
        print("-"*70)
        print(f"  {'TOTAL':20s}: {total:4d} images")
        print("="*70)
        
        # Check Unknown composition (if possible)
        if 'Unknown' in class_counts and class_counts['Unknown'] > 0:
            print("\n💡 Unknown Class Details:")
            unknown_blobs = bucket.list_blobs(prefix="Dataset/Unknown/")
            
            # Try to categorize
            leaf_keywords = ['leaf', 'daun', 'tomato', 'tomat', 'bayam', 'spinach', 'anggur', 'grape']
            leaf_count = 0
            
            for blob in unknown_blobs:
                filename = blob.name.lower()
                if any(keyword in filename for keyword in leaf_keywords):
                    leaf_count += 1
            
            non_leaf_count = class_counts['Unknown'] - leaf_count
            
            print(f"   • Non-organic (orang, hewan, mobil): ~{non_leaf_count} images")
            print(f"   • Daun lain (tomat, bayam, anggur): ~{leaf_count} images")
            
            if leaf_count > 0:
                leaf_ratio = (leaf_count / class_counts['Unknown']) * 100
                print(f"   • Ratio daun lain: {leaf_ratio:.1f}%")
                
                if leaf_ratio > 60:
                    print("\n   ⚠️  WARNING: Terlalu banyak daun lain!")
                    print("   💡 Ideal: 30-50% daun lain, sisanya non-organic")
                elif leaf_ratio < 20:
                    print("\n   ⚠️  WARNING: Terlalu sedikit daun lain!")
                    print("   💡 Tambah 50-100 gambar daun lain")
                else:
                    print("\n   ✅ Ratio bagus! Balanced antara daun dan non-organic")
        
        # Final recommendation
        print("\n🎯 Recommendation:")
        if total < 800:
            print("   ⚠️  Dataset agak kecil, tapi bisa dicoba")
            print("   💡 Ideal: 1000+ images total")
        elif total < 1500:
            print("   ✅ Dataset cukup baik untuk training!")
        else:
            print("   ✅✅ Dataset sangat baik! Ready untuk training!")
        
        if class_counts.get('Unknown', 0) == 0:
            print("   ❌ CRITICAL: Unknown class kosong!")
            print("   🔧 Upload dulu gambar Unknown ke Firebase")
            return False
        
        print("\n🚀 Next Step:")
        print("   python train_melon_model_with_unknown.py")
        print("="*70)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    verify_dataset()