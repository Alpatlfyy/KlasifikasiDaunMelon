import os
from PIL import Image
import shutil

# Path ke dataset
dataset_paths = [
    "D:/melonFILE/Dataset",
    "D:/melonFILE/DatasetSplit/train",
    "D:/melonFILE/DatasetSplit/val",
    "D:/melonFILE/DatasetSplit/test"
]

print("🔍 Validating dataset images...\n")
print("="*60)

total_files = 0
corrupt_files = 0
invalid_files = 0
valid_files = 0

# Allowed image extensions
valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}

def validate_images(base_path):
    global total_files, corrupt_files, invalid_files, valid_files

    if not os.path.exists(base_path):
        print(f"⏭️  Path tidak ditemukan: {base_path}\n")
        return

    print(f"\n📂 Scanning: {base_path}")
    print("-"*60)

    for root, dirs, files in os.walk(base_path):
        for filename in files:
            filepath = os.path.join(root, filename)
            total_files += 1

            # Get file extension
            _, ext = os.path.splitext(filename.lower())

            # Check 1: Valid extension
            if ext not in valid_extensions:
                print(f"❌ INVALID EXT: {filepath}")
                print(f"   Extension: {ext}")
                invalid_files += 1

                # Backup dan hapus
                backup_path = filepath + ".backup"
                shutil.move(filepath, backup_path)
                print(f"   → Moved to: {backup_path}\n")
                continue

            # Check 2: File size
            if os.path.getsize(filepath) == 0:
                print(f"❌ EMPTY FILE: {filepath}")
                corrupt_files += 1

                # Backup dan hapus
                backup_path = filepath + ".backup"
                shutil.move(filepath, backup_path)
                print(f"   → Moved to: {backup_path}\n")
                continue

            # Check 3: Try to open with PIL
            try:
                with Image.open(filepath) as img:
                    # Verify image
                    img.verify()

                # Reopen untuk actual load (verify() closes the file)
                with Image.open(filepath) as img:
                    img.load()

                valid_files += 1

            except Exception as e:
                print(f"❌ CORRUPT: {filepath}")
                print(f"   Error: {str(e)}")
                corrupt_files += 1

                # Backup dan hapus
                backup_path = filepath + ".backup"
                try:
                    shutil.move(filepath, backup_path)
                    print(f"   → Moved to: {backup_path}\n")
                except Exception as move_error:
                    print(f"   ⚠️  Cannot move: {move_error}\n")

# Validate all paths
for path in dataset_paths:
    validate_images(path)

# Summary
print("\n" + "="*60)
print("📊 VALIDATION SUMMARY")
print("="*60)
print(f"✅ Valid images:   {valid_files}")
print(f"❌ Corrupt images: {corrupt_files}")
print(f"❌ Invalid files:  {invalid_files}")
print(f"📁 Total scanned:  {total_files}")
print("="*60)

if corrupt_files > 0 or invalid_files > 0:
    print("\n⚠️  File bermasalah telah di-backup dengan suffix '.backup'")
    print("💡 Cek file-file tersebut dan hapus jika tidak diperlukan")
else:
    print("\n🎉 Semua file valid! Dataset siap untuk training.")

print("\n🔄 Sekarang jalankan ulang: python train_melon_model.py")