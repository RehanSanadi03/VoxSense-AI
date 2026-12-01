
import os
import numpy as np
import librosa
import librosa.display
import torch
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import gradio as gr

from transformers import pipeline
from huggingface_hub import hf_hub_download

from model import ResearchAudioSentimentNet
from preprocess import SAMPLE_RATE, DURATION, MAX_LEN


# ==========================================
# 1. LOAD ACOUSTIC CNN-BiLSTM + ASR + NLP MODELS
# ==========================================

# Hugging Face repository
HF_REPO_ID = "RehanSanadi/VoxSense-XAI"

# Automatically download pretrained artifacts.
# Hugging Face caches downloaded files locally.
print("Checking VoxSense-XAI pretrained artifacts...")

MODEL_PATH = hf_hub_download(
    repo_id=HF_REPO_ID,
    filename="best_research_model.pt"
)

SCALER_PATH = hf_hub_download(
    repo_id=HF_REPO_ID,
    filename="scaler_stats.npz"
)

print("Pretrained model and scaler are ready.")

# Local test samples (optional)
TEST_PATHS_FILE = os.path.join(
    "processed_data",
    "test_paths.npy"
)

CLASS_NAMES = ["Negative", "Neutral", "Positive"]

SENTIMENT_COLORS = {
    "Negative": "#ef4444",
    "Neutral": "#38bdf8",
    "Positive": "#22c55e"
}

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

HF_DEVICE = 0 if torch.cuda.is_available() else -1


# A. Load Acoustic Scaler & Trained ResearchAudioSentimentNet

scaler = np.load(SCALER_PATH)

MEAN = scaler["mean"]
STD = scaler["std"]

acoustic_model = ResearchAudioSentimentNet(
    input_features=60,
    num_classes=3
).to(DEVICE)

acoustic_model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE)
)

acoustic_model.eval()


# B. Load Pretrained Speech-to-Text (Whisper)
#    & 3-Class Text Sentiment (RoBERTa)

print(
    "Loading Whisper ASR & RoBERTa Semantic Sentiment "
    "models (first run downloads approximately 450MB)..."
)

asr_pipe = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-base.en",
    device=HF_DEVICE
)

text_sentiment_pipe = pipeline(
    "text-classification",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest",
    top_k=None,
    device=HF_DEVICE
)


# Collect speaker-independent test clips
# for 1-click demo testing (optional)

SAMPLE_CLIPS = []

if os.path.exists(TEST_PATHS_FILE):

    all_test_paths = [
        str(p)
        for p in np.load(TEST_PATHS_FILE)
        if os.path.exists(str(p))
    ]

    for code in ["ANG", "NEU", "HAP", "SAD"]:

        matches = [
            p for p in all_test_paths
            if f"_{code}_" in os.path.basename(p)
        ]

        if matches:
            SAMPLE_CLIPS.append([matches[0]])


# ==========================================
# 2. FEATURE EXTRACTION & MULTIMODAL FUSION
# ==========================================

def build_empty_html() -> str:

    return """
    <div style="background:#1e293b; border:1px solid #334155;
    border-radius:12px; padding:18px; text-align:center;
    color:#94a3b8;">

        <div style="font-size:15px; font-weight:600;">
            Awaiting Audio Input
        </div>

        <div style="font-size:13px; margin-top:4px;">
            Speak into your microphone or upload a clip
            to analyze both Vocal Tone and Word Meaning.
        </div>

    </div>
    """


def extract_window_features(
    y_window: np.ndarray,
    sr: int
) -> np.ndarray:

    """Extracts the 60 acoustic features from a fixed-length 3.0s audio window."""

    mfcc = librosa.feature.mfcc(
        y=y_window,
        sr=sr,
        n_mfcc=20
    )

    mfcc_delta = librosa.feature.delta(mfcc)

    chroma = librosa.feature.chroma_stft(
        y=y_window,
        sr=sr
    )

    contrast = librosa.feature.spectral_contrast(
        y=y_window,
        sr=sr
    )

    rms = librosa.feature.rms(y=y_window)

    return np.vstack([
        mfcc,
        mfcc_delta,
        chroma,
        contrast,
        rms
    ]).T


def get_semantic_probs(transcript: str) -> np.ndarray:

    """Maps RoBERTa output labels to
    [Negative, Neutral, Positive] probability vector."""

    if not transcript or len(transcript.strip()) < 2:

        return np.array(
            [1 / 3, 1 / 3, 1 / 3],
            dtype=np.float32
        )

    results = text_sentiment_pipe(transcript[:512])[0]

    label_map = {
        "negative": 0,
        "neutral": 1,
        "positive": 2
    }

    probs = np.zeros(3, dtype=np.float32)

    for item in results:

        key = item["label"].lower()

        if key in label_map:

            probs[label_map[key]] = float(item["score"])

    return probs


def analyze_voice(audio_filepath: str):

    if audio_filepath is None or not os.path.exists(audio_filepath):

        return (
            {
                "Negative": 0.0,
                "Neutral": 0.0,
                "Positive": 0.0
            },
            build_empty_html(),
            None
        )

    # 1. Load 16kHz audio and trim leading/trailing dead silence

    y_raw, sr = librosa.load(
        audio_filepath,
        sr=SAMPLE_RATE
    )

    y_trimmed, _ = librosa.effects.trim(
        y_raw,
        top_db=25
    )

    if len(y_trimmed) < int(0.4 * SAMPLE_RATE):

        y_trimmed = y_raw

    # 2. Speech-to-Text Transcription (Whisper)
    #    + Semantic Sentiment (RoBERTa)

    asr_out = asr_pipe({
        "array": y_trimmed,
        "sampling_rate": SAMPLE_RATE
    })

    transcript = asr_out.get("text", "").strip()

    text_probs = get_semantic_probs(transcript)

    # 3. Acoustic Prosody Branch
    #    (Trained 1D CNN + BiLSTM + Attention)

    windows = []

    if len(y_trimmed) <= MAX_LEN:

        y_pad = np.pad(
            y_trimmed,
            (0, MAX_LEN - len(y_trimmed)),
            mode="constant"
        )

        windows.append(y_pad)

    else:

        hop = MAX_LEN // 2

        for start in range(
            0,
            len(y_trimmed) - MAX_LEN + 1,
            hop
        ):

            windows.append(
                y_trimmed[start:start + MAX_LEN]
            )

        if not windows:

            windows.append(y_trimmed[:MAX_LEN])

    batch_feats = np.stack([
        extract_window_features(w, sr)
        for w in windows
    ], axis=0)

    batch_norm = (batch_feats - MEAN) / STD

    x_tensor = torch.tensor(
        batch_norm,
        dtype=torch.float32
    ).to(DEVICE)

    with torch.no_grad():

        logits, attn_weights = acoustic_model(x_tensor)

        audio_probs = (
            torch.softmax(logits, dim=1)
            .mean(dim=0)
            .cpu()
            .numpy()
        )

        best_win_idx = int(
            np.argmax([
                np.mean(w ** 2)
                for w in windows
            ])
        )

        attn = attn_weights[best_win_idx].cpu().numpy()

        y_audio = windows[best_win_idx]

    # 4. Multimodal Late Fusion
    #    35% Acoustic Prosody + 65% Spoken Word Semantics

    if len(transcript) >= 2:

        fused_probs = (
            0.35 * audio_probs
            + 0.65 * text_probs
        )

    else:

        fused_probs = audio_probs

    confidence_dict = {
        CLASS_NAMES[i]: float(fused_probs[i])
        for i in range(3)
    }

    pred_idx = int(np.argmax(fused_probs))

    pred_label = CLASS_NAMES[pred_idx]

    pred_conf = fused_probs[pred_idx] * 100

    badge_color = SENTIMENT_COLORS[pred_label]

    audio_top = CLASS_NAMES[int(np.argmax(audio_probs))]

    text_top = CLASS_NAMES[int(np.argmax(text_probs))]

    # 5. Upsample 23 attention steps to match
    #    the 48,000 audio samples

    attn_upsampled = np.interp(
        np.linspace(
            0,
            len(attn) - 1,
            num=len(y_audio)
        ),
        np.arange(len(attn)),
        attn
    )

    attn_norm = (
        (attn_upsampled - attn_upsampled.min())
        /
        (
            attn_upsampled.max()
            - attn_upsampled.min()
            + 1e-8
        )
    )

    time_axis = np.linspace(
        0,
        DURATION,
        num=len(y_audio)
    )

    peak_time = time_axis[np.argmax(attn_norm)]

    # 6. Styled Multimodal KPI + Transcript Card

    display_transcript = (
        f'"{transcript}"'
        if transcript
        else "(No clear speech detected)"
    )

    summary_html = f"""
    <div style="background:#1e293b; border:1px solid #334155;
    border-radius:12px; padding:12px 16px; margin-bottom:10px;">

        <div style="color:#94a3b8; font-size:11.5px;
        text-transform:uppercase; letter-spacing:0.05em;">

            Transcribed Speech (Whisper ASR)

        </div>

        <div style="color:#f8fafc; font-size:16px;
        font-weight:600; margin-top:4px; font-style:italic;">

            {display_transcript}

        </div>

    </div>

    <div style="display:grid; grid-template-columns: repeat(4, 1fr);
    gap:10px;">

        <div style="background:#1e293b; border:1px solid {badge_color};
        border-radius:12px; padding:12px; text-align:center;">

            <div style="color:#94a3b8; font-size:11px;
            text-transform:uppercase;">Fused Sentiment</div>

            <div style="color:{badge_color}; font-size:21px;
            font-weight:800; margin-top:4px;">{pred_label}</div>

            <div style="color:#cbd5e1; font-size:12px;">
                {pred_conf:.1f}% conf
            </div>

        </div>

        <div style="background:#1e293b; border:1px solid #334155;
        border-radius:12px; padding:12px; text-align:center;">

            <div style="color:#94a3b8; font-size:11px;
            text-transform:uppercase;">Vocal Tone (CNN-BiLSTM)</div>

            <div style="color:#f8fafc; font-size:18px;
            font-weight:700; margin-top:6px;">{audio_top}</div>

            <div style="color:#94a3b8; font-size:12px;">
                {audio_probs[np.argmax(audio_probs)]*100:.1f}%
            </div>

        </div>

        <div style="background:#1e293b; border:1px solid #334155;
        border-radius:12px; padding:12px; text-align:center;">

            <div style="color:#94a3b8; font-size:11px;
            text-transform:uppercase;">Word Meaning (RoBERTa)</div>

            <div style="color:#f8fafc; font-size:18px;
            font-weight:700; margin-top:6px;">{text_top}</div>

            <div style="color:#94a3b8; font-size:12px;">
                {text_probs[np.argmax(text_probs)]*100:.1f}%
            </div>

        </div>

        <div style="background:#1e293b; border:1px solid #334155;
        border-radius:12px; padding:12px; text-align:center;">

            <div style="color:#94a3b8; font-size:11px;
            text-transform:uppercase;">Peak Attention</div>

            <div style="color:#fbbf24; font-size:20px;
            font-weight:800; margin-top:6px;">{peak_time:.2f}s</div>

        </div>

    </div>
    """

    # 7. Dark-Themed Dual-Panel XAI Figure

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(11, 5.4),
        dpi=150,
        sharex=True
    )

    fig.patch.set_facecolor("#0f172a")

    ax1.set_facecolor("#1e293b")

    librosa.display.waveshow(
        y_audio,
        sr=sr,
        ax=ax1,
        color="#38bdf8",
        alpha=0.85
    )

    ax1.set_ylabel(
        "Amplitude",
        color="#cbd5e1",
        fontsize=9.5
    )

    ax1.tick_params(colors="#94a3b8")

    ax1.grid(
        True,
        linestyle="--",
        alpha=0.2,
        color="#94a3b8"
    )

    for spine in ax1.spines.values():

        spine.set_color("#334155")

    ax1_twin = ax1.twinx()

    ax1_twin.fill_between(
        time_axis,
        0,
        attn_norm,
        color="#f43f5e",
        alpha=0.38
    )

    ax1_twin.plot(
        time_axis,
        attn_norm,
        color="#fb7185",
        linewidth=1.3
    )

    ax1_twin.set_ylim(0, 1.1)

    ax1_twin.set_ylabel(
        "Attention Weight (α)",
        color="#fb7185",
        fontsize=9.5,
        fontweight="bold"
    )

    ax1_twin.tick_params(
        axis="y",
        labelcolor="#fb7185"
    )

    for spine in ax1_twin.spines.values():

        spine.set_color("#334155")

    ax1.set_title(
        f"Explainable AI (XAI) Temporal Attention Map — "
        f"{pred_label} ({pred_conf:.1f}%)",
        color="#f8fafc",
        fontsize=11.5,
        fontweight="bold",
        pad=10
    )

    ax2.set_facecolor("#1e293b")

    mel_spec = librosa.feature.melspectrogram(
        y=y_audio,
        sr=sr,
        n_mels=64
    )

    mel_db = librosa.power_to_db(
        mel_spec,
        ref=np.max
    )

    librosa.display.specshow(
        mel_db,
        sr=sr,
        x_axis="time",
        y_axis="mel",
        ax=ax2,
        cmap="magma"
    )

    ax2.set_title(
        "Log-Mel Acoustic Spectrogram (Frequency vs. Time)",
        color="#f8fafc",
        fontsize=10.5,
        fontweight="bold"
    )

    ax2.set_xlabel(
        "Time (seconds)",
        color="#cbd5e1",
        fontsize=9.5
    )

    ax2.set_ylabel(
        "Frequency (Hz)",
        color="#cbd5e1",
        fontsize=9.5
    )

    ax2.tick_params(colors="#94a3b8")

    for spine in ax2.spines.values():

        spine.set_color("#334155")

    plt.tight_layout()

    return confidence_dict, summary_html, fig


# ==========================================
# 3. CUSTOM THEME & GRADIO DASHBOARD LAYOUT
# ==========================================

custom_theme = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="slate",
    neutral_hue="slate"
).set(
    body_background_fill="#0b1120",
    block_background_fill="#111827",
    block_border_color="#1f2937",
    block_title_text_color="#e2e8f0",
    body_text_color="#f1f5f9"
)


CUSTOM_CSS = """
.gradio-container {
    max-width: 1200px !important;
    margin: auto;
}

#hero-banner {
    background: linear-gradient(
        135deg,
        #1e1b4b 0%,
        #0f172a 60%,
        #172554 100%
    );

    border: 1px solid #312e81;
    border-radius: 14px;
    padding: 20px 26px;
    margin-bottom: 14px;
}
"""


with gr.Blocks(
    title="VoxSense-XAI | Multimodal Speech Sentiment Dashboard",
    theme=custom_theme,
    css=CUSTOM_CSS
) as demo:

    gr.HTML(
        f"""
        <div id="hero-banner">

            <div style="display:flex;
            justify-content:space-between;
            align-items:center;
            flex-wrap:wrap;
            gap:10px;">

                <div>

                    <h1 style="margin:0; font-size:24px;
                    color:#f8fafc; font-weight:800;">

                        VoxSense-XAI: Multimodal Speech
                        Sentiment & Explainability Dashboard

                    </h1>

                    <p style="margin:6px 0 0 0;
                    color:#cbd5e1; font-size:14px;">

                        <b>Acoustic Branch:</b>
                        1D CNN + BiLSTM + Temporal Attention

                        |

                        <b>Semantic Branch:</b>
                        Whisper ASR + RoBERTa Sentiment Fusion

                    </p>

                </div>

                <div style="background:#1e293b;
                border:1px solid #334155;
                padding:8px 14px;
                border-radius:999px;
                font-size:12.5px;
                color:#38bdf8;
                font-weight:600;">

                    Inference Device: {DEVICE.type.upper()}

                </div>

            </div>

        </div>
        """
    )

    with gr.Row(equal_height=False):

        with gr.Column(scale=5):

            audio_input = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="1. Record Voice or Upload Audio (.wav / .mp3)"
            )

            with gr.Row():

                analyze_btn = gr.Button(
                    "Analyze Sentiment",
                    variant="primary",
                    scale=3
                )

                clear_btn = gr.ClearButton(
                    components=[audio_input],
                    value="Reset",
                    scale=1
                )

            if SAMPLE_CLIPS:

                gr.Examples(
                    examples=SAMPLE_CLIPS,
                    inputs=audio_input,
                    label=(
                        "Quick Test: Speaker-Independent "
                        "CREMA-D Samples (ANG / NEU / HAP / SAD)"
                    )
                )

        with gr.Column(scale=7):

            label_output = gr.Label(
                num_top_classes=3,
                label="2. Fused Multimodal Sentiment Probabilities"
            )

            summary_cards = gr.HTML(
                value=build_empty_html()
            )

    with gr.Row():

        xai_plot = gr.Plot(
            label=(
                "3. Explainable AI (XAI): "
                "Temporal Attention & Acoustic Spectrogram"
            )
        )

    audio_input.change(
        fn=analyze_voice,
        inputs=audio_input,
        outputs=[
            label_output,
            summary_cards,
            xai_plot
        ]
    )

    analyze_btn.click(
        fn=analyze_voice,
        inputs=audio_input,
        outputs=[
            label_output,
            summary_cards,
            xai_plot
        ]
    )


if __name__ == "__main__":

    print(f"VoxSense-XAI running on: {DEVICE}")

    demo.launch(inbrowser=True)
