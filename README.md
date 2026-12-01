# VoxSense-XAI: Explainable Multimodal Speech Sentiment Recognition

**VoxSense-XAI** is an end-to-end, speaker-independent speech sentiment recognition and Explainable AI (XAI) framework. It bridges **acoustic prosody** (*how* something is said) and **lexical semantics** (*what* words are spoken) by combining a custom **1D CNN + Bidirectional LSTM + Bahdanau Temporal Attention** network with **OpenAI Whisper ASR** and **RoBERTa** sentiment analysis in an interactive live microphone dashboard.

## Key Highlights & Research Contributions

- **Zero Speaker Leakage (`GroupShuffleSplit`):** Evaluates generalization strictly on unseen speakers by partitioning the CREMA-D corpus by Actor ID (80% train / 20% test), preventing inflated accuracy from random frame or clip splits.
- **60-Dimensional Multi-Domain Acoustic Fusion:** Extracts and fuses 20 MFCCs, 20 Delta MFCCs, 12 Chroma pitch bins, 7 Spectral Contrast bands, and 1 RMS energy contour per frame (`(94, 60)` tensors at 16 kHz).
- **Hybrid 1D CNN-BiLSTM + Bahdanau Attention Architecture:** Captures local spectral bursts via 1D convolutions, models sentence-wide bidirectional prosodic flow via a 2-layer BiLSTM, and pools salient emotional syllables using additive temporal self-attention.
- **Built-In Explainable AI (XAI):** Exports learned temporal attention weights ($\alpha_t$) and overlays them on the spoken audio waveform and Log-Mel spectrogram, visually highlighting which syllables drove the model's decision.
- **Multimodal Late Fusion (`src/app.py`):** Combines vocal prosody probabilities ($P_{\text{audio}}$) with Whisper + RoBERTa semantic text probabilities ($P_{\text{text}}$), helping address limitations of audio-only emotion models (for example, recognizing *"not good"* when spoken calmly).

## System Architecture

```text
                    ┌──────────────────────────────────────────────┐
                    │   Raw Audio Input (.wav / Live Microphone)   │
                    │          Resampled to 16 kHz Mono            │
                    └──────────────────────┬───────────────────────┘
                                           │
             ┌─────────────────────────────┴─────────────────────────────┐
             ▼                                                           ▼
┌─────────────────────────────────┐                         ┌─────────────────────────────────┐
│     ACOUSTIC PROSODY BRANCH     │                         │     LEXICAL SEMANTIC BRANCH     │
│     (src/preprocess.py)         │                         │     (src/app.py)                │
│                                 │                         │                                 │
│ 1. Pad / Trim to 3.0s (48k smp) │                         │ 1. Trim Silence (librosa)       │
│ 2. Extract 60 Acoustic Features │                         │ 2. Whisper-base.en ASR          │
│    (MFCC, Delta, Chroma,        │                         │    (Speech ──► Text Transcript) │
│     Spectral Contrast, RMS)     │                         │ 3. RoBERTa Sentiment Model      │
│ 3. Leak-Free Z-Score Scaling    │                         │    (Text ──► P_text [3 classes])│
└────────────────┬────────────────┘                         └────────────────┬────────────────┘
                 │                                                           │
                 ▼                                                           │
┌─────────────────────────────────┐                                          │
│   DEEP NEURAL NETWORK           │                                          │
│   (src/model.py & src/train.py) │                                          │
│                                 │                                          │
│ • 1D CNN Blocks (60─►128─►256)  │                                          │
│ • 2-Layer BiLSTM (256─►256)     │                                          │
│ • Bahdanau Temporal Attention   │──────► XAI Attention Weights (α_t)       │
│ • MLP Classifier ──► P_audio    │        (Waveform + Heatmap Plot)         │
└────────────────┬────────────────┘                                          │
                 │                                                           │
                 └─────────────────────────────┬─────────────────────────────┘
                                               ▼
                    ┌──────────────────────────────────────────────┐
                    │       MULTIMODAL LATE FUSION (src/app.py)    │
                    │    P_final = 0.35 · P_audio + 0.65 · P_text  │
                    │   Output: Negative | Neutral | Positive      │
                    └──────────────────────────────────────────────┘
```

## Repository Structure

```text
ann & dl/
├── data/
│   └── AudioWAV/                  # Raw CREMA-D .wav files (7,442 clips, 91 actors)
├── processed_data/                # Generated feature tensors & leak-free scaler stats
│   ├── X_train.npy
│   ├── y_train.npy
│   ├── X_test.npy
│   ├── y_test.npy
│   ├── test_paths.npy
│   └── scaler_stats.npz
├── saved_models/
│   └── best_research_model.pt     # Best speaker-independent PyTorch checkpoint
├── results/                       # Publication-ready 300-DPI evaluation outputs
│   ├── classification_report.txt
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   └── attention_heatmap.png
├── src/
│   ├── app.py                     # Interactive Gradio multimodal live voice dashboard
│   ├── model.py                   # 1D CNN + BiLSTM + Bahdanau Temporal Attention network
│   ├── preprocess.py              # Multi-feature extraction & Actor-ID GroupShuffleSplit
│   ├── train.py                   # GPU training loop with class weights & SpecAugment
│   └── visualize.py               # Evaluation & XAI attention plot generator
├── requirements.txt
└── README.md
```

## Dataset & Sentiment Mapping

This project uses the **CREMA-D (Crowd-Sourced Emotional Multimodal Actors Dataset)**, consisting of 7,442 clips spoken by 91 actors across six acted emotions. These emotions are mapped into a three-class sentiment taxonomy:

| Sentiment Class | Label ID | Mapped CREMA-D Emotion Codes |
|---|---:|---|
| Negative | `0` | `ANG` (Angry), `DIS` (Disgust), `FEA` (Fear), `SAD` (Sad) |
| Neutral | `1` | `NEU` (Neutral) |
| Positive | `2` | `HAP` (Happy) |

Place all `.wav` files inside `data/AudioWAV/` before running preprocessing.

The repository does not include the raw audio, trained checkpoints, processed feature arrays, or generated results. These local files are excluded by `.gitignore`; run the pipeline below to create the processed data, model, and results.

## Installation & Setup

### 1. Create and Activate a Virtual Environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Project Dependencies

Install the project dependencies:

```bash
pip install -r requirements.txt
```

For NVIDIA GPU acceleration, install the CUDA-enabled PyTorch wheel matching your driver (for example, `cu128`):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Verify GPU availability (the GPU name is printed when CUDA is available):

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not available')"
```

## Usage Pipeline

Run all scripts sequentially from the project root directory.

### Step 1: Extract Acoustic Features & Split by Speaker

```bash
python src/preprocess.py
```

- Extracts `(94, 60)` acoustic feature matrices at 16 kHz.
- Splits 80% train / 20% test using `GroupShuffleSplit` on Actor IDs (`Actor Overlap: 0`).
- Standardizes features using training statistics only and saves outputs to `processed_data/`.

### Step 2: Train the CNN-BiLSTM + Attention Network

```bash
python src/train.py
```

- Trains `ResearchAudioSentimentNet` for 50 epochs using inverse-frequency class weights (`compute_class_weight("balanced")`), SpecAugment time masking, AdamW (`lr=1e-3`), `ReduceLROnPlateau`, and gradient clipping (`max_norm=1.0`).
- Saves the best checkpoint to `saved_models/best_research_model.pt` and exports precision, recall, and F1 metrics to `results/classification_report.txt`.

### Step 3: Generate 300-DPI Evaluation & XAI Figures

```bash
python src/visualize.py
```

- Exports `results/training_curves.png`, `results/confusion_matrix.png`, and `results/attention_heatmap.png`.

### Step 4: Launch the Live Multimodal Voice Dashboard

```bash
python src/app.py
```

- Opens the dark-themed **Gradio** web interface at `http://127.0.0.1:7860`.
- Record directly from your microphone, upload a `.wav` or `.mp3` file, or test speaker-independent CREMA-D samples to view:
  1. **Whisper ASR Speech Transcript**
  2. **Vocal Tone (`CNN-BiLSTM`) vs. Word Meaning (`RoBERTa`) vs. Fused Sentiment** cards
  3. **Dual-Panel XAI Visualization** (Audio Waveform + Temporal Attention Curve $\alpha_t$ + Log-Mel Spectrogram)

## Technology Stack

- **Deep Learning & GPU Acceleration:** PyTorch (`torch`), NVIDIA CUDA
- **Digital Signal Processing (DSP):** Librosa, SoundFile, NumPy
- **Speech-to-Text & Semantic NLP:** Hugging Face `transformers` (`openai/whisper-base.en`, `cardiffnlp/twitter-roberta-base-sentiment-latest`)
- **Evaluation & Splitting:** Scikit-Learn (`GroupShuffleSplit`, `classification_report`, `confusion_matrix`)
- **Visualization & Interactive UI:** Matplotlib, Seaborn, Gradio