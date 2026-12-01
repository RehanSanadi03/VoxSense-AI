import os
import glob
import numpy as np
import librosa
from tqdm import tqdm
from sklearn.model_selection import GroupShuffleSplit

# ==========================================
# 1. CONFIGURATION & HYPERPARAMETERS
# ==========================================
DATA_DIR = os.path.join("data", "AudioWAV")   # Input directory containing CREMA-D .wav files
SAVE_DIR = "processed_data"                   # Output directory for preprocessed NumPy arrays
SAMPLE_RATE = 16000                           # 16 kHz is the standard sampling rate for speech processing
DURATION = 3.0                                # Fixed clip window in seconds
MAX_LEN = int(SAMPLE_RATE * DURATION)         # Exact number of audio samples per clip (48,000)

# Map CREMA-D's 6 categorical emotion codes into 3 sentiment classes
EMOTION_TO_SENTIMENT = {
    "ANG": 0,  # Angry   -> Negative (0)
    "DIS": 0,  # Disgust -> Negative (0)
    "FEA": 0,  # Fear    -> Negative (0)
    "SAD": 0,  # Sad     -> Negative (0)
    "NEU": 1,  # Neutral -> Neutral  (1)
    "HAP": 2,  # Happy   -> Positive (2)
}


# ==========================================
# 2. MULTI-DOMAIN ACOUSTIC FEATURE EXTRACTOR
# ==========================================
def extract_multi_features(file_path: str) -> np.ndarray:
    """
    Loads an audio clip and extracts 60 acoustic features per time frame:
      - 20 MFCCs (vocal tract spectral envelope)
      - 20 Delta MFCCs (temporal rate of change / speech dynamics)
      - 12 Chroma bins (pitch class & harmonic energy)
      - 7 Spectral Contrast bands (peaks vs. valleys in spectrum)
      - 1 RMS Energy contour (frame-level loudness / vocal intensity)
    Returns array of shape: (time_steps, 60) -> (94, 60) for 3.0s @ 16kHz
    """
    # Load audio and resample to 16 kHz mono
    y, sr = librosa.load(file_path, sr=SAMPLE_RATE)

    # Enforce uniform length: zero-pad short clips, truncate longer clips
    if len(y) < MAX_LEN:
        y = np.pad(y, (0, MAX_LEN - len(y)), mode="constant")
    else:
        y = y[:MAX_LEN]

    # 1. Mel-Frequency Cepstral Coefficients (20) + first-order derivatives (20)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_delta = librosa.feature.delta(mfcc)

    # 2. Chromagram from Short-Time Fourier Transform (12 pitch classes)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)

    # 3. Spectral Contrast across 6 sub-bands + 1 base band (7 features)
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)

    # 4. Root Mean Square Energy (1 feature)
    rms = librosa.feature.rms(y=y)

    # Stack vertically -> shape (60, time_steps), then transpose to (time_steps, 60)
    features = np.vstack([mfcc, mfcc_delta, chroma, contrast, rms])
    return features.T


# ==========================================
# 3. SPEAKER-INDEPENDENT DATASET PIPELINE
# ==========================================
def main():
    os.makedirs(SAVE_DIR, exist_ok=True)
    wav_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.wav")))

    if len(wav_files) == 0:
        raise FileNotFoundError(f"No .wav files found in '{DATA_DIR}'. Check your folder path.")

    print(f"Found {len(wav_files)} audio files. Extracting 60-dim multi-domain features...")

    X, y, actors, valid_paths = [], [], [], []

    for fpath in tqdm(wav_files, desc="Extracting Features"):
        fname = os.path.basename(fpath)
        parts = fname.split("_")  # CREMA-D format: ActorID_Sentence_Emotion_Intensity.wav
        if len(parts) < 3:
            continue

        actor_id = parts[0]      # e.g., '1001'
        emotion_code = parts[2]  # e.g., 'ANG'

        if emotion_code not in EMOTION_TO_SENTIMENT:
            continue

        feats = extract_multi_features(fpath)
        X.append(feats)
        y.append(EMOTION_TO_SENTIMENT[emotion_code])
        actors.append(actor_id)
        valid_paths.append(fpath)

    X = np.array(X, dtype=np.float32)         # Shape: (N, 94, 60)
    y = np.array(y, dtype=np.int64)           # Shape: (N,)
    actors = np.array(actors)                 # Shape: (N,)
    valid_paths = np.array(valid_paths)       # Shape: (N,)

    # GroupShuffleSplit guarantees zero overlap of Actor IDs between Train and Test
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=actors))

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    test_paths = valid_paths[test_idx]

    # Z-score standardization computed STRICTLY on X_train to prevent data leakage
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True) + 1e-8
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    # Save processed arrays and scaler statistics for training and inference
    np.save(os.path.join(SAVE_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(SAVE_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(SAVE_DIR, "X_test.npy"), X_test)
    np.save(os.path.join(SAVE_DIR, "y_test.npy"), y_test)
    np.save(os.path.join(SAVE_DIR, "test_paths.npy"), test_paths)
    np.savez(os.path.join(SAVE_DIR, "scaler_stats.npz"), mean=mean, std=std)

    print("\n--- Preprocessing Complete ---")
    print(f"X_train shape : {X_train.shape} | y_train shape: {y_train.shape}")
    print(f"X_test shape  : {X_test.shape}  | y_test shape : {y_test.shape}")
    print(f"Train Actors  : {len(np.unique(actors[train_idx]))} | Test Actors: {len(np.unique(actors[test_idx]))}")
    print(f"Actor Overlap : {len(set(actors[train_idx]).intersection(set(actors[test_idx])))} (Must be 0)")


if __name__ == "__main__":
    main()