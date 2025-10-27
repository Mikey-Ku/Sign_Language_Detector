import torch
import torch.nn as nn
import torchvision.models as models

class CNNBaseline(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.backbone = models.mobilenet_v3_small(weights=None)
        in_feats = self.backbone.classifier[-1].in_features
        self.backbone.classifier[-1] = nn.Linear(in_feats, num_classes)

    def forward(self, x):
        return self.backbone(x)
