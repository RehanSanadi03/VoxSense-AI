# VoxSense-XAI: Explainable Multimodal Speech Sentiment Recognition

**VoxSense-XAI** is an end-to-end, speaker-independent speech sentiment recognition and Explainable AI (XAI) framework. It combines acoustic prosody (*how something is spoken*) and lexical semantics (*what words are spoken*) using a custom **1D CNN + Bidirectional LSTM + Bahdanau Temporal Attention** network, OpenAI Whisper ASR, and RoBERTa sentiment analysis.

The project provides an interactive Gradio dashboard supporting microphone recording and audio file uploads, multimodal sentiment prediction, speech transcription, and temporal attention visualization.

## Key Features

- **Speaker-independent evaluation:** Uses `GroupShuffleSplit` based on CREMA-D Actor IDs to prevent speaker leakage between training and testing.
- **60-dimensional acoustic feature extraction:** Combines 20 MFCCs, 20 Delta MFCCs, 12 Chroma features, 7 Spectral Contrast features, and 1 RMS energy feature.
- **Hybrid deep learning architecture:** Custom 1D CNN + 2-layer BiLSTM + Bahdanau Temporal Attention.
- **Multimodal sentiment recognition:** Combines acoustic sentiment predictions with Whisper transcription and RoBERTa text sentiment analysis.
- **Explainable AI:** Visualizes learned temporal attention weights over the audio waveform alongside a Log-Mel spectrogram.
- **Live interactive dashboard:** Supports microphone input and `.wav` / `.mp3` audio uploads through Gradio.
- **Pretrained model hosting:** Uses Hugging Face Hub to distribute the trained acoustic model and scaler separately from the GitHub source code.
- **Automatic model downloading:** Downloads and caches the pretrained model artifacts automatically when the application starts.

## System Architecture

```text
                   RAW AUDIO INPUT
                  (Microphone / WAV / MP3)
                           |
                    16 kHz Mono Audio
                           |
             +-------------+-------------+
             |                           |
             v                           v
      ACOUSTIC BRANCH              SEMANTIC BRANCH
             |                           |
      60 Acoustic Features          Whisper ASR
             |                           |
      MFCC + Delta MFCC              Transcript
      Chroma + Contrast                  |
      RMS Energy                    RoBERTa NLP
             |                           |
      CNN Feature Extraction       Text Probabilities
             |                           |
        2-Layer BiLSTM                  P_text
             |
      Bahdanau Attention
             |
       P_audio
             |
             +-------------+
                           |
                    LATE FUSION
                           |
             P_final = 0.35 * P_audio
                      + 0.65 * P_text
                           |
              NEGATIVE / NEUTRAL / POSITIVE
                           |
                    XAI VISUALIZATION
             Waveform + Attention + Log-Mel
```

## Multimodal Fusion

The system combines acoustic and textual sentiment probabilities using weighted late fusion:

\[
P_{final}=0.35P_{audio}+0.65P_{text}
\]

Where:

- `P_audio`: Sentiment probabilities from the trained CNN-BiLSTM network.
- `P_text`: Sentiment probabilities from RoBERTa.
- `P_final`: Final multimodal sentiment probabilities.

If no meaningful transcript is detected, the system uses acoustic probabilities directly.

## Dataset

The project uses the **CREMA-D (Crowd-Sourced Emotional Multimodal Actors Dataset)**.

Dataset characteristics:

- 7,442 audio clips.
- 91 actors.
- Six acted emotional categories.
- Speaker-independent training and testing.

### Sentiment Mapping

| Sentiment | Label ID | CREMA-D Emotion Codes |
|---|---:|---|
| Negative | 0 | ANG, DIS, FEA, SAD |
| Neutral | 1 | NEU |
| Positive | 2 | HAP |

The raw dataset is not included in this GitHub repository. Download CREMA-D separately and place its WAV files inside `data/AudioWAV/`.

## Repository Structure

```text
VoxSense-XAI/
│
├── data/
│   └── AudioWAV/                  # Local CREMA-D dataset
│
├── processed_data/                # Generated features and scaler
│   ├── X_train.npy
│   ├── y_train.npy
│   ├── X_test.npy
│   ├── y_test.npy
│   ├── test_paths.npy
│   └── scaler_stats.npz
│
├── saved_models/
│   └── best_research_model.pt
│
├── results/
│   ├── classification_report.txt
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   └── attention_heatmap.png
│
├── src/
│   ├── app.py                     # Gradio multimodal dashboard
│   ├── model.py                   # CNN-BiLSTM + Attention
│   ├── preprocess.py              # Feature extraction and splitting
│   ├── train.py                   # Model training
│   └── visualize.py               # Evaluation and XAI plots
│
├── requirements.txt
├── run_demo.bat
├── .gitignore
└── README.md
```

**Note:** The dataset, trained checkpoint, processed feature arrays, and generated results are excluded from GitHub. The pretrained inference artifacts are hosted on Hugging Face.

## Quick Start — Run the Pretrained Demo

**You do not need to download CREMA-D, run preprocessing, or train the model to use the interactive dashboard.**

The pretrained acoustic model and scaler are hosted separately on Hugging Face.

### 1. Clone the Repository

```bash
git clone https://github.com/RehanSanadi03/VoxSense-AI.git

cd VoxSense-AI
```

### 2. Run the One-Click Windows Launcher

Double-click:

```text
run_demo.bat
```

Alternatively, run it through PowerShell:

```powershell
.\run_demo.bat
```

The launcher automatically:

1. Creates a Python virtual environment.
2. Activates the environment.
3. Installs dependencies from `requirements.txt`.
4. Starts the VoxSense-XAI application.

### 3. Automatic Pretrained Model Download

When `src/app.py` starts, it automatically downloads the following artifacts from Hugging Face Hub:

| File | Purpose |
|---|---|
| `best_research_model.pt` | Trained CNN-BiLSTM model checkpoint |
| `scaler_stats.npz` | Training normalization statistics |

Hugging Face caches the downloaded artifacts locally, avoiding repeated downloads on subsequent launches.

**Hugging Face Model Repository:**

https://huggingface.co/RehanSanadi/VoxSense-XAI

### 4. Launch the Dashboard

The Gradio application starts locally:

```text
http://127.0.0.1:7860
```

The actual port may differ if the default port is occupied.

### 5. Use the Dashboard

You can:

1. Record speech directly through your microphone.
2. Upload `.wav` or `.mp3` audio.
3. Obtain a Whisper-generated transcript.
4. Compare vocal-tone and word-meaning sentiment predictions.
5. View the final fused sentiment probabilities.
6. Inspect temporal attention and Log-Mel visualizations.

## Installation — Manual Setup

If you prefer manual installation instead of the Windows launcher:

### Windows

```powershell
python -m venv .venv

.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt

python src/app.py
```

### Linux / macOS

```bash
python3 -m venv .venv

source .venv/bin/activate

pip install -r requirements.txt

python src/app.py
```

### GPU Acceleration

The application automatically detects CUDA availability.

For NVIDIA GPU acceleration, install a CUDA-compatible PyTorch build appropriate for your system and driver.

Verify GPU availability:

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not available')"
```

CPU inference is also supported.

## Research & Training Pipeline

For researchers who want to reproduce the training process or train their own model, the following pipeline is available.

**Note:** This workflow requires the CREMA-D dataset.

### Step 1: Prepare the Dataset

Place the extracted CREMA-D WAV files inside:

```text
data/AudioWAV/
```

### Step 2: Extract Acoustic Features and Split by Speaker

```bash
python src/preprocess.py
```

This process:

- Extracts 60 acoustic features per frame.
- Generates fixed-length feature tensors.
- Splits data using `GroupShuffleSplit`.
- Uses Actor IDs to prevent speaker overlap.
- Fits normalization statistics using training data only.
- Saves processed datasets and scaler statistics.

### Step 3: Train the Deep Learning Model

```bash
python src/train.py
```

Training configuration includes:

- 1D CNN feature extraction.
- 2-layer Bidirectional LSTM.
- Bahdanau temporal attention.
- Class-weighted training.
- SpecAugment time masking.
- AdamW optimizer.
- ReduceLROnPlateau learning-rate scheduling.
- Gradient clipping.

The best checkpoint is saved to:

```text
saved_models/best_research_model.pt
```

### Step 4: Generate Evaluation and XAI Visualizations

```bash
python src/visualize.py
```

Generates evaluation outputs, including:

- Classification report.
- Training curves.
- Confusion matrix.
- Attention heatmap.

### Step 5: Run the Application

```bash
python src/app.py
```

The application loads the pretrained artifacts from Hugging Face by default. To evaluate a newly trained model, publish its matching checkpoint and scaler to the configured model repository.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| GPU Acceleration | NVIDIA CUDA |
| Audio Processing | Librosa, SoundFile |
| Speech Recognition | OpenAI Whisper |
| NLP Sentiment Analysis | Hugging Face Transformers, RoBERTa |
| Feature Engineering | MFCC, Delta MFCC, Chroma, Spectral Contrast, RMS |
| Data Processing | NumPy, Scikit-learn |
| Explainable AI | Bahdanau Temporal Attention |
| Visualization | Matplotlib, Seaborn |
| Interactive Dashboard | Gradio |
| Model Hosting | Hugging Face Hub |
| Version Control | Git, GitHub |

## Model Hosting and Deployment

The project separates application source code from pretrained inference artifacts.

**GitHub Repository**

https://github.com/RehanSanadi03/VoxSense-AI

Stores:
- Python source code.
- Model architecture.
- Feature extraction scripts.
- Training scripts.
- Evaluation scripts.
- Dependencies and documentation.

**Hugging Face Repository**

https://huggingface.co/RehanSanadi/VoxSense-XAI

Stores:
- Pretrained PyTorch checkpoint.
- Feature normalization statistics.

This approach keeps the GitHub repository lightweight while allowing users to download the pretrained model automatically.

## Important Notes

- The pretrained demo does not require the CREMA-D dataset.
- Training and evaluation require the original dataset.
- The first application launch requires an internet connection to download the Hugging Face artifacts and pretrained Whisper/RoBERTa models.
- Downloaded model files are cached locally.
- CUDA is used when available; otherwise, inference runs on CPU.
- CREMA-D sample demonstrations require local test paths and audio files. Microphone recording and audio upload do not require those samples.
- The repository does not include raw audio, processed datasets, trained checkpoints, or generated evaluation outputs.

## Project Objective

VoxSense-XAI aims to explore how acoustic prosody and lexical semantics can complement each other in speech sentiment recognition while providing interpretable temporal attention visualizations.

By combining deep learning, speech recognition, NLP, multimodal fusion, and Explainable AI, the project provides an end-to-end framework for analyzing both the vocal characteristics and semantic meaning of spoken language.

---

**VoxSense-XAI — Understanding not just what people say, but how they say it.**