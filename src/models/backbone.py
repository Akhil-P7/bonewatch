import torch
from torchvision import models


def backbone(name):
    weights = {
        "resnet18": models.ResNet18_Weights.DEFAULT,
        "resnet50": models.ResNet50_Weights.IMAGENET1K_V2,
        "efficientnet_b0": models.EfficientNet_B0_Weights.DEFAULT,
    }[name]
    model = getattr(models, name)(weights=weights)
    model.requires_grad_(False)
    if name.startswith("resnet"):
        model.layer4.requires_grad_(True)
        model.fc = torch.nn.Linear(model.fc.in_features, 1)
    else:
        model.features[-1].requires_grad_(True)
        model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, 1)
    return model


def training_mode(model):
    model.train()
    for block in model.modules():
        if isinstance(block, torch.nn.modules.batchnorm._BatchNorm) and not block.weight.requires_grad:
            block.eval()
