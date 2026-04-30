import torch
import torch.nn as nn
import torch.nn.functional as F

import torchvision.models as models

# --- Basic Block 정의 ---
class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        # skip connection
        self.downsample = None
        if stride != 1 or in_planes != planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes)
            )

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample:
            identity = self.downsample(identity)
        out += identity
        out = self.relu(out)
        return out

class ResNet18_FPN(nn.Module):
    def __init__(self, in_channels=36, num_classes=2, feature_blocks=[1,2,3,4]):
        super().__init__()
        self.in_planes = 64
        self.feature_blocks = feature_blocks  # 어떤 block에서 feature 추출할지

        # 초기 conv
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)

        # ResNet blocks
        self.layer1 = self._make_layer(64, 2, stride=1)   # output stride 4
        self.layer2 = self._make_layer(128, 2, stride=2)  # output stride 8
        self.layer3 = self._make_layer(256, 2, stride=2)  # output stride 16
        self.layer4 = self._make_layer(512, 2, stride=2)  # output stride 32

        # Auxiliary classifier (BCE)
        self.avgpool = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, planes, blocks, stride):
        layers = []
        layers.append(BasicBlock(self.in_planes, planes, stride))
        self.in_planes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.in_planes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        features = []

        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)

        x = self.layer1(x)
        if 1 in self.feature_blocks: features.append(x)
        x = self.layer2(x)
        if 2 in self.feature_blocks: features.append(x)
        x = self.layer3(x)
        if 3 in self.feature_blocks: features.append(x)
        x = self.layer4(x)
        if 4 in self.feature_blocks: features.append(x)

        # Auxiliary BCE prediction
        aux = self.avgpool(x)
        aux = torch.flatten(aux, 1)
        logits = self.fc(aux)

        return logits, features



# ──────────────────────────────────────────────────────────────
#    Backbone: ResNet50 (첫 conv 수정 없이 그대로 사용)
#    residual map이 3채널이라 기존 ResNet50과 호환
# ──────────────────────────────────────────────────────────────
class ResNet50Backbone(nn.Module):
    def __init__(self, pretrained: bool = True, feat_dim: int = 2048):
        super().__init__()
        base = models.resnet50(
            weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        )
        # classifier 제거, feature extractor만 유지
        self.encoder = nn.Sequential(*list(base.children())[:-1])  # (B, 2048, 1, 1)
        self.feat_dim = feat_dim

    def forward(self, x):
        """x: (B, 3, H, W) → (B, 2048)"""
        x = self.encoder(x)
        return x.flatten(1)                                         # (B, 2048)
