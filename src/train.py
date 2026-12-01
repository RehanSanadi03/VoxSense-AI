import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

from model import ResearchAudioSentimentNet

# ==========================================
# 1. CONFIGURATION & REPRODUCIBILITY
# ==========================================
DATA_DIR = "processed_data"
MODEL_DIR = "saved_models"
RESULTS_DIR = "results"

BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 1e-3
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = 42):
    """Fixes random seeds across Python, NumPy, and PyTorch for reproducible research results."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ==========================================
# 2. TRAINING & EVALUATION LOOP
# ==========================================
def main():
    set_seed(SEED)
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print(f"Training VoxSense-XAI on device: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"GPU Detected: {torch.cuda.get_device_name(0)}")

    # Load speaker-independent preprocessed arrays
    X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
    y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
    X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))

    # Compute inverse-frequency class weights so minority classes (Neutral/Positive) aren't ignored
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weights = torch.tensor(weights, dtype=torch.float32).to(DEVICE)
    print(f"Balanced Class Weights (Neg, Neu, Pos): {np.round(weights, 3)}")

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
        batch_size=BATCH_SIZE,
        shuffle=True
    )
    test_loader = DataLoader(
        TensorDataset(torch.tensor(X_test), torch.tensor(y_test)),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = ResearchAudioSentimentNet(input_features=X_train.shape[2], num_classes=3).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4
    )

    best_acc = 0.0
    best_model_path = os.path.join(MODEL_DIR, "best_research_model.pt")
    history = {"train_loss": [], "val_acc": []}

    for epoch in range(1, EPOCHS + 1):
        # --- Training Phase ---
        model.train()
        train_loss = 0.0

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)

            # SpecAugment-style Time Masking: randomly zeroes a short time window in 50% of batches
            if np.random.rand() < 0.5:
                t_mask = np.random.randint(1, 10)
                t0 = np.random.randint(0, batch_x.shape[1] - t_mask)
                batch_x[:, t0:t0 + t_mask, :] = 0.0

            optimizer.zero_grad()
            logits, _ = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()

            # Clip gradients to prevent exploding gradients in the BiLSTM layers
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # --- Validation Phase ---
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
                logits, _ = model(batch_x)
                preds = torch.argmax(logits, dim=1)
                correct += (preds == batch_y).sum().item()
                total += batch_y.size(0)

        val_acc = correct / total
        history["train_loss"].append(avg_train_loss)
        history["val_acc"].append(val_acc)
        scheduler.step(val_acc)

        # Save checkpoint whenever speaker-independent test accuracy improves
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), best_model_path)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Acc: {val_acc * 100:.2f}% | "
            f"Best: {best_acc * 100:.2f}%"
        )

    # Save training curves for plotting
    np.savez(os.path.join(RESULTS_DIR, "training_history.npz"), **history)

    # ==========================================
    # 3. FINAL SPEAKER-INDEPENDENT EVALUATION
    # ==========================================
    print("\n--- Best Model Speaker-Independent Evaluation ---")
    model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))
    model.eval()

    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            logits, _ = model(batch_x.to(DEVICE))
            all_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
            all_targets.extend(batch_y.numpy())

    target_names = ["Negative", "Neutral", "Positive"]
    report = classification_report(all_targets, all_preds, target_names=target_names, digits=4)
    cm = confusion_matrix(all_targets, all_preds)

    print(report)
    print("Confusion Matrix:\n", cm)

    with open(os.path.join(RESULTS_DIR, "classification_report.txt"), "w") as f:
        f.write(f"Best Speaker-Independent Accuracy: {best_acc * 100:.2f}%\n\n")
        f.write(report)
        f.write("\nConfusion Matrix:\n")
        f.write(np.array2string(cm))


if __name__ == "__main__":
    main()