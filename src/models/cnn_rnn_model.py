import torch
from torch import nn

from .cnn_model import TomatoCNN


class TomatoCNNGRU(nn.Module):
    def __init__(
        self,
        num_classes: int,
        hidden_size: int = 256,
        num_layers: int = 1,
        dropout: float = 0.3,
        pretrained_backbone: bool = True,
    ):
        super().__init__()
        self.cnn = TomatoCNN(num_classes=num_classes, pretrained=pretrained_backbone)
        self.rnn = nn.GRU(
            input_size=self.cnn.feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, channels, height, width = frames.shape
        flattened = frames.view(batch_size * sequence_length, channels, height, width)
        cnn_output = self.cnn(flattened)
        sequence_features = cnn_output.features.view(batch_size, sequence_length, -1)
        gru_output, _ = self.rnn(sequence_features)
        temporal_features = gru_output[:, -1, :]
        return self.classifier(temporal_features)
