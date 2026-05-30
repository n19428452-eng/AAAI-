"""
models/backbone.py
------------------
ResNet-50 backbone that:
  1. Extracts domain-invariant features for classification.
  2. Exposes intermediate activation maps at 4 convolutional levels
     (low, mid-1, mid-2, high) used by the CAM attention loss.

Convolutional groups in ResNet-50 (Zagoruyko & Komodakis 2017):
  conv2_x  → low-level   features  (56×56, 256ch)
  conv3_x  → mid-level-1 features  (28×28, 512ch)
  conv4_x  → mid-level-2 features  (14×14, 1024ch)
  conv5_x  → high-level  features  (7×7,  2048ch)
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
from torchvision import models


LEVEL_TO_LAYER = {
    "low":  "layer1",   # conv2_x
    "mid1": "layer2",   # conv3_x
    "mid2": "layer3",   # conv4_x
    "high": "layer4",   # conv5_x
}

# Map config-friendly names to internal keys
LEVEL_ALIASES = {
    "low":  ["low"],
    "mid":  ["mid1", "mid2"],
    "high": ["high"],
}


class FeatureExtractor(nn.Module):
    """
    ResNet-50 up to the global average pooling layer.
    Returns both the final feature vector and intermediate attention maps.
    """

    def __init__(self, pretrained=True):
        super().__init__()
        resnet = models.resnet50(
            weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        )

        # Split ResNet into named stages for easy attention map extraction
        self.stem    = nn.Sequential(resnet.conv1, resnet.bn1,
                                     resnet.relu, resnet.maxpool)
        self.layer1  = resnet.layer1   # low-level
        self.layer2  = resnet.layer2   # mid-level 1
        self.layer3  = resnet.layer3   # mid-level 2
        self.layer4  = resnet.layer4   # high-level
        self.avgpool = resnet.avgpool
        self.feature_dim = resnet.fc.in_features  # 2048

    def forward(self, x, return_maps=False):
        """
        Args:
            x           : input tensor (B, 3, H, W)
            return_maps : if True, also return dict of activation maps

        Returns:
            features    : (B, 2048) global-average-pooled feature vector
            maps        : dict[level_key → (B, C, h, w)] — only if return_maps=True
        """
        x = self.stem(x)

        l1 = self.layer1(x)   # (B, 256,  56, 56)
        l2 = self.layer2(l1)  # (B, 512,  28, 28)
        l3 = self.layer3(l2)  # (B, 1024, 14, 14)
        l4 = self.layer4(l3)  # (B, 2048,  7,  7)

        pooled = self.avgpool(l4)                  # (B, 2048, 1, 1)
        features = torch.flatten(pooled, 1)        # (B, 2048)

        if return_maps:
            maps = {"low": l1, "mid1": l2, "mid2": l3, "high": l4}
            return features, maps

        return features


class DomainClassifier(nn.Module):
    """
    Gradient-reversal domain discriminator for DANN.
    Distinguishes source (0) from target (1) domain.
    """

    def __init__(self, feature_dim=2048, hidden_dim=1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x)


class LabelClassifier(nn.Module):
    """Final classification head."""

    def __init__(self, feature_dim=2048, num_classes=10):
        super().__init__()
        self.fc = nn.Linear(feature_dim, num_classes)

    def forward(self, x):
        return self.fc(x)


def get_attention_maps(model_output_maps, levels):
    """
    Given the maps dict from FeatureExtractor and a list of level names
    (from config: 'low', 'mid', 'high'), return the corresponding tensors.

    Args:
        model_output_maps : dict from forward(return_maps=True)
        levels            : list of strings, e.g. ["low", "mid", "high"]

    Returns:
        list of (B, C, h, w) tensors for the requested levels
    """
    selected = []
    for lvl in levels:
        keys = LEVEL_ALIASES.get(lvl, [lvl])
        for k in keys:
            if k in model_output_maps:
                selected.append(model_output_maps[k])
    return selected