import os
import numpy as np
import librosa
import librosa.display
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

from model import ResearchAudioSentimentNet

# ==========================================
# 1. CONFIGURATION
# ==========================================
DATA_DIR = "processed_data"
MODEL_PATH = os.path.join("saved_models", "best_research_model.pt")
RESULTS_DIR = "results"
SAMPLE_RATE = 16000
DURATION = 3.0
MAX_LEN = int(SAMPLE_RATE * DURATION)
CLASS_NAMES = ["Negative", "Neutral", "Positive"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# 2. PLOT 1: TRAINING CURVES
# ==========================================
def plot_training_curves():
    hist_path = os.path.join(RESULTS_DIR, "training_history.npz")
    if not os.path.exists(hist_path):
        return

    data = np.load(hist_path)
    epochs = range(1, len(data["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=300)

    ax1.plot(epochs, data["train_loss"], color="#1f77b4", linewidth=2)
    ax1.set_title("Training Loss Curve", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Weighted Cross-Entropy Loss")
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.plot(epochs, data["val_acc"] * 100, color="#2ca02c", linewidth=2)
    ax2.set_title("Speaker-Independent Validation Accuracy", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "training_curves.png"), dpi=300)
    plt.close()


# ==========================================
# 3. PLOT 2: NORMALIZED CONFUSION MATRIX
# ==========================================
def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    # Annotate each cell with both percentage and raw count
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm_norm[i, j] * 100:.1f}%\n({cm[i, j]})"

    plt.figure(figsize=(7, 5.5), dpi=300)
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        cbar_kws={"label": "Recall / Row Proportion"}
    )
    plt.title("Speaker-Independent Confusion Matrix (VoxSense-XAI)", fontsize=12, fontweight="bold")
    plt.xlabel("Predicted Sentiment", fontsize=11)
    plt.ylabel("True Sentiment", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=300)
    plt.close()


# ==========================================
# 4. PLOT 3: EXPLAINABLE AI ATTENTION HEATMAP
# ==========================================
def plot_attention_xai(model, X_test, y_test, test_paths):
    """
    Finds one correctly predicted high-confidence sample per sentiment class
    and overlays the Temporal Attention weights onto the raw audio waveform.
    """
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), dpi=300)

    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        # Find indices matching this true sentiment class
        candidate_indices = np.where(y_test == cls_idx)[0]
        chosen_idx = candidate_indices[0]
        best_conf = -1.0

        # Pick a clear, correctly classified clip for visualization
        for idx in candidate_indices[:100]:
            x_tensor = torch.tensor(X_test[idx:idx + 1]).to(DEVICE)
            with torch.no_grad():
                logits, attn = model(x_tensor)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                if np.argmax(probs) == cls_idx and probs[cls_idx] > best_conf:
                    best_conf = probs[cls_idx]
                    chosen_idx = idx
                    chosen_attn = attn.cpu().numpy()[0]

        # Load corresponding raw audio clip for waveform display
        wav_path = str(test_paths[chosen_idx])
        y_audio, sr = librosa.load(wav_path, sr=SAMPLE_RATE)
        if len(y_audio) < MAX_LEN:
            y_audio = np.pad(y_audio, (0, MAX_LEN - len(y_audio)), mode="constant")
        else:
            y_audio = y_audio[:MAX_LEN]

        # Upsample 23 attention steps to match the 48,000 audio samples
        attn_upsampled = np.interp(
            np.linspace(0, len(chosen_attn) - 1, num=len(y_audio)),
            np.arange(len(chosen_attn)),
            chosen_attn
        )
        attn_norm = (attn_upsampled - attn_upsampled.min()) / (attn_upsampled.max() - attn_upsampled.min() + 1e-8)

        ax = axes[cls_idx]
        time_axis = np.linspace(0, DURATION, num=len(y_audio))

        # Plot raw audio waveform (using librosa 1.0+ waveshow)
        librosa.display.waveshow(y_audio, sr=sr, ax=ax, color="#2b2d42", alpha=0.8)

        # Overlay temporal attention intensity as a shaded red/orange heatmap band
        ax_twin = ax.twinx()
        ax_twin.fill_between(time_axis, 0, attn_norm, color="#e63946", alpha=0.35, label="Attention Weight")
        ax_twin.set_ylim(0, 1.1)
        ax_twin.set_ylabel("Attention", color="#e63946", fontsize=9)
        ax_twin.tick_params(axis="y", labelcolor="#e63946")

        fname = os.path.basename(wav_path)
        ax.set_title(
            f"True: {cls_name} | Predicted: {cls_name} ({best_conf * 100:.1f}% conf) | File: {fname}",
            fontsize=10.5,
            fontweight="bold"
        )
        ax.set_ylabel("Amplitude")
        if cls_idx == 2:
            ax.set_xlabel("Time (seconds)")

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "attention_heatmap.png"), dpi=300)
    plt.close()


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))
    test_paths = np.load(os.path.join(DATA_DIR, "test_paths.npy"))

    model = ResearchAudioSentimentNet(input_features=X_test.shape[2], num_classes=3).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    with torch.no_grad():
        logits, _ = model(torch.tensor(X_test).to(DEVICE))
        y_pred = torch.argmax(logits, dim=1).cpu().numpy()

    plot_training_curves()
    plot_confusion_matrix(y_test, y_pred)
    plot_attention_xai(model, X_test, y_test, test_paths)
    print(f"All 300-DPI paper figures saved to '{RESULTS_DIR}/'.")


if __name__ == "__main__":
    main()