"""The four CNN architectures used in the study (torchvision implementations)."""
import torch.nn as nn
from torchvision import models

MODEL_NAMES = ("vgg", "resnet", "mobilenetv3", "inceptionv3")


def build_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    w = "DEFAULT" if pretrained else None
    if name == "vgg":
        m = models.vgg16_bn(weights=w)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    elif name == "resnet":
        m = models.resnet50(weights=w)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif name == "mobilenetv3":
        m = models.mobilenet_v3_small(weights=w)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    elif name == "inceptionv3":
        m = models.inception_v3(weights=w, aux_logits=True, init_weights=False)
        m.aux_logits, m.AuxLogits = False, None  # single-output model
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    else:
        raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")
    return m


def strip_head(model: nn.Module, name: str) -> nn.Module:
    """Turn a classifier into a feature extractor (used for t-SNE)."""
    if name in ("resnet", "inceptionv3"):
        model.fc = nn.Identity()                       # 2048-d pooled features
    elif name == "mobilenetv3":
        model.classifier = nn.Identity()               # 576-d pooled features
    elif name == "vgg":
        model.classifier[-1] = nn.Identity()           # 4096-d penultimate features
    return model
