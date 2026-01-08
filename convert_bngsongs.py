"""
STEP 1: Convert Excel files to CSV
This makes them easier to work with
"""

import pandas as pd
import os

print("="*60)
print("STEP 1: Converting Excel to CSV")
print("="*60)

# Check what files we have
print("\nChecking files in current directory...")
files = os.listdir('.')
print(f"Found {len(files)} files")

excel_files = [f for f in files if f.endswith(('.xlsx', '.xls'))]
print(f"\nExcel files found: {len(excel_files)}")
for f in excel_files:
    print(f"  - {f}")

# Convert BanglaSongLyrics
print("\n" + "-"*60)
print("Converting BanglaSongLyrics...")
print("-"*60)
try:
    df_lyrics = pd.read_excel('BanglaSongLyrics.xlsx')
    print(f" Loaded successfully!")
    print(f"   Rows: {len(df_lyrics)}")
    print(f"   Columns: {list(df_lyrics.columns)}")
    
    # Show first few rows
    print("\nFirst 3 songs:")
    print(df_lyrics.head(3))
    
    # Save as CSV
    df_lyrics.to_csv('bangla_lyrics.csv', index=False, encoding='utf-8')
    print(f"\n Saved as: bangla_lyrics.csv")
    
except FileNotFoundError:
    print(" File not found: BanglaSongLyrics.xlsx")
    print("   Looking for similar files...")
    similar = [f for f in excel_files if 'bangla' in f.lower() and 'lyric' in f.lower()]
    if similar:
        print(f"   Found: {similar}")
        print(f"   Please rename it to: BanglaSongLyrics.xlsx")
except Exception as e:
    print(f" Error: {e}")

# Convert BanglaMusicDataset
print("\n" + "-"*60)
print("Converting BanglaMusicDataset...")
print("-"*60)
try:
    df_music = pd.read_excel('BanglaMusicDataset.xlsx')
    print(f" Loaded successfully!")
    print(f"   Rows: {len(df_music)}")
    print(f"   Columns: {list(df_music.columns)}")
    
    # Show first few rows
    print("\nFirst 3 entries:")
    print(df_music.head(3))
    
    # Save as CSV
    df_music.to_csv('bangla_music.csv', index=False, encoding='utf-8')
    print(f"\n Saved as: bangla_music.csv")
    
except FileNotFoundError:
    print(" File not found: BanglaMusicDataset.xlsx")
    print("   Looking for similar files...")
    similar = [f for f in excel_files if 'bangla' in f.lower() and 'music' in f.lower()]
    if similar:
        print(f"   Found: {similar}")
        print(f"   Please rename it to: BanglaMusicDataset.xlsx")
except Exception as e:
    print(f" Error: {e}")

print("\n" + "="*60)
print("STEP 1 COMPLETE!")
print("="*60)
print("\nWhat you should have now:")
print("  ✓ bangla_lyrics.csv")
print("  ✓ bangla_music.csv")
print("\nNext: Run step2_check_english.py")