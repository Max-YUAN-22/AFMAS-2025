import torch
import torch.nn as nn
import torchvision.models as models

# --- Model Architecture Definitions ---

class ResNet50Classifier(nn.Module):
    """ScreeningAgent: Fast, lightweight, suitable for initial screening"""
    def __init__(self, num_classes: int = 3, pretrained: bool = True):
        super().__init__()
        weights = 'DEFAULT' if pretrained else None
        self.backbone = models.resnet50(weights=weights)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, num_classes)

    def forward(self, x):
        return self.backbone(x)

class EfficientNetB3Classifier(nn.Module):
    """DetectionAgent: Balance of accuracy and efficiency"""
    def __init__(self, num_classes: int = 3, pretrained: bool = True):
        super().__init__()
        weights = 'DEFAULT' if pretrained else None
        self.backbone = models.efficientnet_b3(weights=weights)
        num_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(num_features, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)

class DenseNet121Classifier(nn.Module):
    """EGCExpertAgent: Feature reuse, good for fine-grained classification"""
    def __init__(self, num_classes: int = 3, pretrained: bool = True):
        super().__init__()
        weights = 'DEFAULT' if pretrained else None
        self.backbone = models.densenet121(weights=weights)
        num_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Linear(num_features, num_classes)

    def forward(self, x):
        return self.backbone(x)

class ResNet101Classifier(nn.Module):
    """MLGCExpertAgent: Deeper network for complex textures"""
    def __init__(self, num_classes: int = 3, pretrained: bool = True):
        super().__init__()
        weights = 'DEFAULT' if pretrained else None
        self.backbone = models.resnet101(weights=weights)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, num_classes)

    def forward(self, x):
        return self.backbone(x)

class UNetClassifier(nn.Module):
    """SegmentationAgent: Segmentation + Classification (ResNet34 Encoder)"""
    def __init__(self, num_classes: int = 3):
        super().__init__()
        # Encoder (ResNet34 backbone)
        resnet = models.resnet34(weights='DEFAULT')
        self.encoder1 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.encoder2 = resnet.layer1
        self.encoder3 = resnet.layer2
        self.encoder4 = resnet.layer3
        self.encoder5 = resnet.layer4

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        e1 = self.encoder1(x); e2 = self.encoder2(e1); e3 = self.encoder3(e2)
        e4 = self.encoder4(e3); e5 = self.encoder5(e4)
        pooled = self.global_pool(e5)
        return self.classifier(torch.flatten(pooled, 1))

class AdversarialClassifier(nn.Module):
    """AdversarialAgent: MobileNetV3"""
    def __init__(self, num_classes: int = 3, pretrained: bool = True):
        super().__init__()
        weights = 'DEFAULT' if pretrained else None
        self.backbone = models.mobilenet_v3_small(weights=weights)
        num_features = self.backbone.classifier[3].in_features
        self.backbone.classifier[3] = nn.Linear(num_features, num_classes)

    def forward(self, x):
        return self.backbone(x)

def create_agent_model(agent_type: str, num_classes: int = 3, pretrained: bool = True) -> nn.Module:
    """Factory method to create specific agent models."""
    models_map = {
        'screening': ResNet50Classifier,
        'detection': EfficientNetB3Classifier,
        'egc_expert': DenseNet121Classifier,
        'mlgc_expert': ResNet101Classifier,
        'segmentation': UNetClassifier,
        'adversarial': AdversarialClassifier
    }
    
    if agent_type not in models_map:
        raise ValueError(f"Unknown agent type: {agent_type}. Available: {list(models_map.keys())}")
    
    # UNet doesn't take 'pretrained' arg in our implementation above
    if agent_type == 'segmentation':
        return models_map[agent_type](num_classes)
    else:
        return models_map[agent_type](num_classes, pretrained)
