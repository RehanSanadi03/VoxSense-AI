import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalAttention(nn.Module):
    """
    Additive (Bahdanau-style) Temporal Self-Attention.
    Computes a learned scalar importance score for every time step in the BiLSTM sequence,
    producing:
      1. context: weighted sum of hidden states -> (batch, hidden_dim)
      2. weights: normalized attention distribution over time -> (batch, seq_len)
         Used for Explainable AI (XAI) heatmaps showing which syllables drove the prediction.
    """
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, lstm_out: torch.Tensor):
        # lstm_out shape: (batch, seq_len, hidden_dim)
        scores = self.attn(lstm_out)                      # Raw attention scores: (batch, seq_len, 1)
        weights = F.softmax(scores, dim=1)                # Probability distribution across time steps
        context = torch.sum(lstm_out * weights, dim=1)    # Weighted sequence representation: (batch, hidden_dim)
        return context, weights.squeeze(-1)


class ResearchAudioSentimentNet(nn.Module):
    """
    Hybrid 1D CNN + Bidirectional LSTM + Temporal Attention Architecture.
    Input : (batch, seq_len=94, input_features=60)
    Output: logits (batch, num_classes=3), attn_weights (batch, seq_len_downsampled=23)
    """
    def __init__(self, input_features: int = 60, num_classes: int = 3):
        super().__init__()

        # Block 1: Extracts local short-term spectral-temporal patterns (kernel=5)
        self.conv_block1 = nn.Sequential(
            nn.Conv1d(in_channels=input_features, out_channels=128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=2),  # Downsamples time axis by 2x (94 -> 47)
            nn.Dropout(0.2)
        )

        # Block 2: Extracts higher-level acoustic motifs (kernel=3)
        self.conv_block2 = nn.Sequential(
            nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=2),  # Downsamples time axis by 2x (47 -> 23)
            nn.Dropout(0.2)
        )

        # 2-Layer Bidirectional LSTM: Models forward and backward emotional prosody
        self.bilstm = nn.LSTM(
            input_size=256,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,  # Output dim = 128 * 2 = 256
            dropout=0.3
        )

        # Temporal Attention layer over the 256-dim BiLSTM outputs
        self.attention = TemporalAttention(hidden_dim=256)

        # Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

    def forward(self, x: torch.Tensor):
        # 1. Conv1d expects (batch, channels/features, seq_len)
        x = x.permute(0, 2, 1)
        x = self.conv_block1(x)
        x = self.conv_block2(x)

        # 2. LSTM expects (batch, seq_len, features)
        x = x.permute(0, 2, 1)
        lstm_out, _ = self.bilstm(x)

        # 3. Attention pooling + classification
        context, attn_weights = self.attention(lstm_out)
        logits = self.classifier(context)
        return logits, attn_weights