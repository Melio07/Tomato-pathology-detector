from dataclasses import dataclass

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


@dataclass
class CNNOutput:
    logits: torch.Tensor
    features: torch.Tensor


class TomatoCNN(nn.Module):
    def __init__(self, num_classes: int, dropout: float = 0.3, pretrained: bool = True):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()

        self.backbone = backbone
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes),
        )
        self.feature_dim = in_features

    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        return self.backbone(images)

    def forward(self, images: torch.Tensor) -> CNNOutput:
        features = self.extract_features(images)
        logits = self.classifier(features)
        return CNNOutput(logits=logits, features=features)
