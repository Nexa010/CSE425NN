"""
STEP 1: Load English Songs from Million Song Dataset
Run this first to make sure everything works!
"""

import os
import h5py
import numpy as np
import pandas as pd
from pathlib import Path

def load_mxm_lyrics(train_path, test_path):
    """Load musiXmatch lyrics files"""
    print("📖 Loading English lyrics...")
    
    # Read training file
    with open(train_path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()
    
    # First line has the vocabulary (5000 words)
    vocab = lines[0].strip().split(',')[2:]  # Skip track_id and mxm_id columns
    print(f"   Vocabulary size: {len(vocab)} words")
    
    # Parse lyrics
    lyrics_dict = {}
    
    for line in lines[1:]:
        if line.startswith('%') or line.strip() == '':
            continue
        
        parts = line.strip().split(',')
        if len(parts) < 2:
            continue
            
        track_id = parts[0]
        mxm_id = parts[1]
        
        # Parse word counts (format: word_index:count)
        word_counts = {}
        for item in parts[2:]:
            if ':' in item:
                try:
                    idx, count = item.split(':')
                    word_counts[int(idx)] = int(count)
                except:
                    continue
        
        lyrics_dict[track_id] = {
            'mxm_id': mxm_id,
            'word_counts': word_counts
        }
    
    # Add test file
    print("📖 Loading test lyrics...")
    with open(test_path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()
    
    for line in lines[1:]:
        if line.startswith('%') or line.strip() == '':
            continue
        
        parts = line.strip().split(',')
        if len(parts) < 2:
            continue
            
        track_id = parts[0]
        mxm_id = parts[1]
        
        word_counts = {}
        for item in parts[2:]:
            if ':' in item:
                try:
                    idx, count = item.split(':')
                    word_counts[int(idx)] = int(count)
                except:
                    continue
        
        lyrics_dict[track_id] = {
            'mxm_id': mxm_id,
            'word_counts': word_counts
        }
    
    print(f"✅ Loaded {len(lyrics_dict)} songs with lyrics")
    return lyrics_dict, vocab

def find_h5_files(msd_folder):
    """Find all .h5 audio files in Million Song Subset"""
    print("\n🔍 Searching for audio files...")
    
    h5_files = []
    msd_path = Path(msd_folder)
    
    if not msd_path.exists():
        print(f"❌ ERROR: Folder not found: {msd_path}")
        print(f"   Please check if MillionSongSubset is extracted correctly")
        return []
    
    for root, dirs, files in os.walk(msd_path):
        for file in files:
            if file.endswith('.h5'):
                h5_files.append(os.path.join(root, file))
    
    print(f"✅ Found {len(h5_files)} audio files")
    return h5_files

def extract_features_from_h5(h5_path):
    """Extract audio features from a single .h5 file"""
    try:
        with h5py.File(h5_path, 'r') as f:
            # Get track ID - try several common locations
            track_id = None
            try:
                track_id_val = f['analysis']['songs']['track_id'][0]
                track_id = track_id_val.decode('utf-8') if isinstance(track_id_val, (bytes, bytearray)) else str(track_id_val)
            except Exception:
                try:
                    track_id_val = f['metadata']['songs']['song_id'][0]
                    track_id = track_id_val.decode('utf-8') if isinstance(track_id_val, (bytes, bytearray)) else str(track_id_val)
                except Exception:
                    # Last resort: try to read any field named 'track_id' under metadata/songs
                    try:
                        val = None
                        for name in f.get('metadata/songs').dtype.names:
                            if name and 'track' in name.lower():
                                val = f['metadata']['songs'][0][name]
                                break
                        if val is not None:
                            track_id = val.decode('utf-8') if isinstance(val, (bytes, bytearray)) else str(val)
                    except Exception:
                        track_id = None

            if not track_id:
                raise ValueError('track_id not found in h5')

            # Extract timbre features (12-dimensional)
            try:
                timbre = f['analysis']['segments_timbre'][:]
            except Exception:
                timbre = []
            if len(timbre) > 0:
                timbre_mean = np.mean(timbre, axis=0)
                timbre_std = np.std(timbre, axis=0)
            else:
                timbre_mean = np.zeros(12)
                timbre_std = np.zeros(12)
            
            # Extract basic audio features
            try:
                tempo = float(f['analysis']['songs']['tempo'][0])
            except Exception:
                tempo = 0.0
            try:
                duration = float(f['analysis']['songs']['duration'][0])
            except Exception:
                duration = 0.0
            try:
                loudness = float(f['analysis']['songs']['loudness'][0])
            except Exception:
                loudness = 0.0
            
            # Extract musical features
            try:
                key = int(f['analysis']['songs']['key'][0])
                mode = int(f['analysis']['songs']['mode'][0])
                time_sig = int(f['analysis']['songs']['time_signature'][0])
            except:
                key, mode, time_sig = 0, 1, 4
            
            # Get song metadata
            try:
                title = f['metadata']['songs']['title'][0].decode('utf-8')
                artist = f['metadata']['songs']['artist_name'][0].decode('utf-8')
            except:
                title = "Unknown"
                artist = "Unknown"
            
            return {
                'track_id': track_id,
                'title': title,
                'artist': artist,
                'tempo': tempo,
                'duration': duration,
                'loudness': loudness,
                'key': key,
                'mode': mode,
                'time_signature': time_sig,
                'timbre_mean': timbre_mean.tolist(),
                'timbre_std': timbre_std.tolist()
            }
    except Exception as e:
        print(f"⚠️ Error reading {h5_path}: {e}")
        return None

def create_english_dataset(msd_folder, lyrics_train, lyrics_test, output_csv):
    """Main function to create English dataset"""
    print("\n" + "="*60)
    print("CREATING ENGLISH DATASET")
    print("="*60)
    
    # Step 1: Load lyrics
    lyrics_dict, vocab = load_mxm_lyrics(lyrics_train, lyrics_test)
    
    # Step 2: Find audio files
    h5_files = find_h5_files(msd_folder)
    
    if len(h5_files) == 0:
        print("❌ No audio files found! Please check your folder structure.")
        return None, None
    
    # Step 3: Extract features and match with lyrics
    print("\n🎵 Processing audio files and matching with lyrics...")
    
    all_songs = []
    matched_count = 0
    
    for i, h5_path in enumerate(h5_files):
        # Progress update
        if (i + 1) % 500 == 0:
            print(f"   Processed {i+1}/{len(h5_files)} files... ({matched_count} matched)")
        
        # Extract features
        features = extract_features_from_h5(h5_path)
        if features is None:
            continue
        
        track_id = features['track_id']
        
        # Check if lyrics exist
        if track_id in lyrics_dict:
            features['has_lyrics'] = True
            features['word_counts'] = lyrics_dict[track_id]['word_counts']
            matched_count += 1
        else:
            features['has_lyrics'] = False
            features['word_counts'] = {}
        
        features['language'] = 'English'
        all_songs.append(features)
    
    # Step 4: Create DataFrame
    print(f"\n📊 Creating dataset...")
    df = pd.DataFrame(all_songs)
    
    # Expand timbre features into separate columns
    timbre_mean_cols = [f'timbre_mean_{i}' for i in range(12)]
    timbre_std_cols = [f'timbre_std_{i}' for i in range(12)]
    
    df[timbre_mean_cols] = pd.DataFrame(df['timbre_mean'].tolist(), index=df.index)
    df[timbre_std_cols] = pd.DataFrame(df['timbre_std'].tolist(), index=df.index)
    
    df = df.drop(['timbre_mean', 'timbre_std'], axis=1)
    
    # Save
    df.to_csv(output_csv, index=False)
    
    # Summary
    print("\n" + "="*60)
    print("✅ ENGLISH DATASET CREATED!")
    print("="*60)
    print(f"Total songs processed: {len(df)}")
    print(f"Songs with lyrics: {matched_count} ({matched_count/len(df)*100:.1f}%)")
    print(f"Songs without lyrics: {len(df) - matched_count}")
    print(f"\nSaved to: {output_csv}")
    print("="*60)
    
    # Save vocabulary
    vocab_file = 'english_vocabulary.txt'
    with open(vocab_file, 'w', encoding='utf-8') as f:
        for word in vocab:
            f.write(f"{word}\n")
    print(f"Vocabulary saved to: {vocab_file}")
    
    return df, vocab

# ============ MAIN EXECUTION ============
if __name__ == "__main__":
    print("\n🚀 STARTING DATA LOADING PROCESS\n")
    
    # TODO: UPDATE THESE PATHS TO MATCH YOUR FOLDER STRUCTURE
    MSD_FOLDER = 'MillionSongSubset'  # Folder containing the MSD .h5 files
    LYRICS_TRAIN = 'mxm_dataset_train.txt'
    LYRICS_TEST = 'mxm_dataset_test.txt'
    OUTPUT_CSV = 'data/english/english_songs.csv'
    
    # Check if files exist
    print("Checking files...")
    if not os.path.exists(MSD_FOLDER):
        print(f"❌ ERROR: Folder '{MSD_FOLDER}' not found!")
        print("   Please make sure MillionSongSubset is extracted in this folder.")
        exit(1)
    
    if not os.path.exists(LYRICS_TRAIN):
        print(f"❌ ERROR: File '{LYRICS_TRAIN}' not found!")
        exit(1)
    
    if not os.path.exists(LYRICS_TEST):
        print(f"❌ ERROR: File '{LYRICS_TEST}' not found!")
        exit(1)
    
    print("✅ All files found!\n")
    
    # Create dataset
    df, vocab = create_english_dataset(MSD_FOLDER, LYRICS_TRAIN, LYRICS_TEST, OUTPUT_CSV)
    
    if df is not None:
        print("\n🎉 SUCCESS! Now you can:")
        print("   1. Check 'english_songs.csv' to see your data")
        print("   2. Filter to only songs with lyrics for your VAE")