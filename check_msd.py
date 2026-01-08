"""
Check what's inside MillionSongSubset folder
"""

import os
from pathlib import Path

print("="*60)
print("Checking MillionSongSubset Structure")
print("="*60)

msd_path = Path('MillionSongSubset')

print("\n📁 Contents of MillionSongSubset folder:")
if msd_path.exists():
    items = list(msd_path.iterdir())
    print(f"Found {len(items)} items:\n")
    
    for item in items:
        if item.is_dir():
            print(f"📁 {item.name}/ (folder)")
            # Check what's inside this folder
            sub_items = list(item.iterdir())
            if len(sub_items) <= 10:
                for sub in sub_items:
                    print(f"   - {sub.name}")
            else:
                print(f"   ({len(sub_items)} items inside)")
        else:
            size = item.stat().st_size / 1024
            print(f"📄 {item.name} ({size:.1f} KB)")
    
    # Try to find .h5 files anywhere
    print("\n🔍 Searching for .h5 files...")
    h5_files = []
    for root, dirs, files in os.walk(msd_path):
        for file in files:
            if file.endswith('.h5'):
                h5_files.append(os.path.join(root, file))
                if len(h5_files) <= 5:
                    print(f"   Found: {os.path.join(root, file)}")
    
    print(f"\n✅ Total .h5 files found: {len(h5_files)}")
    
    if len(h5_files) == 0:
        print("\n❌ No .h5 files found!")
        print("\nPossible reasons:")
        print("1. The .tar.gz file wasn't extracted properly")
        print("2. You need to extract it with 7-Zip or WinRAR")
        print("3. The files are in a compressed format")
    else:
        print("\n✅ Audio files found! We can proceed.")
        
else:
    print("❌ MillionSongSubset folder doesn't exist!")

print("="*60)