"""
models/cam_splr.py
------------------
CAM+SPLR training model — Stage 2.

Implements the two-model architecture:
  - Anchor Model  : frozen copy of the DANN pre-trained model.
                    Processes CLEAN target images → reference attention maps.
  - TargetNet     : trainable model initialized from the same DANN checkpoint.
                    Processes ADVERSARIAL target images → trained with two SGD steps.

The two-step update per iteration:
  Step 1:  L1 = L_CE(adv_logits, pseudo_labels) + λ₁ * L_ATT
              → updates TargetNet params M → M'
  Step 2:  L2 = L_UDA + λ₂ * L_SSL
              → updates TargetNet params M' → M''
"""

import copy
import torch
import torch.nn as nn
from models.dann import DANN
from models.backbone import get_attention_maps


class AnchorModel(nn.Module):
    """
    Frozen copy of the pre-trained DANN.
    Used only for extracting reference attention maps from clean images.
    Weights are never updated.
    """

    def __init__(self, dann_model):
        super().__init__()
        # Deep copy so TargetNet and Anchor are fully independent
        self.model = copy.deepcopy(dann_model)
        # Freeze all parameters
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.model.eval()

    def forward(self, x_clean, attention_levels=None):
        """
        Args:
            x_clean          : clean target images (B, 3, H, W)
            attention_levels : list of level names, e.g. ["low", "mid", "high"]

        Returns:
            clean_logits : (B, num_classes)
            clean_maps   : list of attention map tensors for requested levels
        """
        with torch.no_grad():
            logits, maps = self.model.get_features_and_maps(x_clean)

        if attention_levels is not None:
            selected_maps = get_attention_maps(maps, attention_levels)
        else:
            selected_maps = list(maps.values())

        return logits, selected_maps


class TargetNet(nn.Module):
    """
    Trainable model for CAM+SPLR self-training.
    Initialized from the DANN pre-trained weights.
    Processes adversarial target images and source images.
    """

    def __init__(self, dann_model):
        super().__init__()
        self.model = copy.deepcopy(dann_model)

    def forward(self, x, attention_levels=None):
        """
        Args:
            x                : images (B, 3, H, W)
            attention_levels : list of level names for attention maps

        Returns:
            logits : (B, num_classes)
            maps   : list of selected attention map tensors (if attention_levels given)
                     else None
        """
        logits, maps = self.model.get_features_and_maps(x)

        if attention_levels is not None:
            selected_maps = get_attention_maps(maps, attention_levels)
            return logits, selected_maps

        return logits, None

    def predict(self, x):
        """Return class logits (no maps)."""
        return self.model.predict(x)

    def parameters(self, recurse=True):
        return self.model.parameters(recurse=recurse)

    def state_dict(self, *args, **kwargs):
        return self.model.state_dict(*args, **kwargs)

    def load_state_dict(self, state_dict, *args, **kwargs):
        return self.model.load_state_dict(state_dict, *args, **kwargs)

    def train(self, mode=True):
        self.model.train(mode)
        return self

    def eval(self):
        self.model.eval()
        return self


def build_cam_splr_models(dann_checkpoint_path, num_classes, device):
    """
    Load pre-trained DANN and construct Anchor + TargetNet models.

    Args:
        dann_checkpoint_path : path to saved DANN weights (.pth)
        num_classes          : number of classification categories
        device               : torch.device

    Returns:
        anchor_model : AnchorModel (frozen)
        target_net   : TargetNet   (trainable)
    """
    # Build and load DANN
    dann = DANN(num_classes=num_classes, pretrained=False)
    state = torch.load(dann_checkpoint_path, map_location=device)
    dann.load_state_dict(state["model_state_dict"])
    dann = dann.to(device)

    print(f"✓ Loaded DANN checkpoint from '{dann_checkpoint_path}'")
    print(f"  Best DANN accuracy: {state.get('best_acc', 'N/A'):.2f}%")

    # Construct Anchor (frozen) and TargetNet (trainable)
    anchor_model = AnchorModel(dann).to(device)
    target_net   = TargetNet(dann).to(device)

    return anchor_model, target_net