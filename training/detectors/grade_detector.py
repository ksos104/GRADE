# description: GRADE — CLIP RN50 backbone variant
#              [GrayImg 변형] 입력 이미지를 grayscale로 변환하여 학습
#
#   전처리: RGB (B,3,H,W) → grayscale (B,1,H,W)  (ITU-R BT.601 계수)
#
#   Branch 1: patch OT → patch sort → repeat(3ch) → CLIP RN50  (feature dim: 1024)
#   Branch 2: (global OT → global sort) cat (patch OT → global sort)
#             → (B, 2, H, W) → GlobalPatchCNN → f2 (B, diff_feat_dim)
#   f_final = f1 + Proj(f2)   (residual connection, Proj: diff_feat_dim → 1024)
#     → FC(1024 → 2)
#
#   CLIP RN50 변경 사항:
#     - output dim: 1024  (torchvision ResNet50: 2048)
#     - weight: CLIP ViT-B/32 대신 RN50 visual encoder 사용
#     - fp16로 로드되므로 .float() 강제 적용
#     - freeze_clip: True → CLIP weight freeze (linear probe 모드)
#                   False → 전체 fine-tuning (default)
#
#   주의: decolor는 단일 채널에서 항등 영(zero)이 되므로 제거.
#         CLIP 입력은 grayscale을 3채널로 repeat하여 사용.
#         dataloader normalization은 yaml의 mean/std=[0.5,0.5,0.5] 유지.

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Union

try:
    import clip as clip_lib
except ImportError:
    raise ImportError(
        "openai/CLIP이 설치되어 있지 않습니다.\n"
        "pip install git+https://github.com/openai/CLIP.git"
    )

from detectors import DETECTOR
from .base_detector import AbstractDetector
from networks.resnet import ResNet50Backbone  # noqa: F401  (규칙상 import 유지)


# ──────────────────────────────────────────────────────────────
# 1. GPU OT Gaussianization 공통 유틸
# ──────────────────────────────────────────────────────────────

def zscore_gpu(x: torch.Tensor) -> torch.Tensor:
    """x: (M, N) → (M, N) z-score per row"""
    mu    = x.mean(dim=1, keepdim=True)
    sigma = x.std(dim=1, keepdim=True).clamp(min=1e-8)
    return (x - mu) / sigma


def quantile_transform_gpu(x: torch.Tensor) -> torch.Tensor:
    """
    x: (M, N) → (M, N)  N(0,1) via quantile OT
    ndtri(p) = √2 × erfinv(2p - 1)
    argsort 1번 + scatter로 rank 계산 (double argsort 대비 ~1.5배 빠름)
    """
    M, N = x.shape
    sorted_idx = torch.argsort(x, dim=1)
    ranks = torch.zeros_like(x)
    ranks.scatter_(1, sorted_idx,
                   torch.arange(N, device=x.device, dtype=x.dtype)
                        .unsqueeze(0).expand(M, -1))
    uniform = (ranks + 0.5) / N
    uniform = uniform.clamp(1e-6, 1 - 1e-6)
    return (2.0 ** 0.5) * torch.erfinv(2.0 * uniform - 1.0)


# ──────────────────────────────────────────────────────────────
# 2. OT Residual 모듈 (patch-wise / global)
# ──────────────────────────────────────────────────────────────

class PatchwiseOTResidual(nn.Module):
    """
    residual = OT_patch(x) - zscore_global(x)
    Input:  (B, 3, H, W)
    Output: (B, 3, H, W)
    """
    def __init__(self, patch_size: int = 32):
        super().__init__()
        self.patch_size = patch_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.max() <= 1.0:
            x = x * 255.0

        B, C, H, W = x.shape
        P   = self.patch_size
        H_c = (H // P) * P
        W_c = (W // P) * P
        nH  = H_c // P
        nW  = W_c // P
        M   = nH * nW

        raw_norm = zscore_gpu(x.reshape(B * C, H * W)).reshape(B, C, H, W)

        x_patch = x[:, :, :H_c, :W_c] \
                    .reshape(B, C, nH, P, nW, P) \
                    .permute(0, 1, 2, 4, 3, 5).contiguous() \
                    .reshape(B * C * M, P * P)
        gauss_patch = quantile_transform_gpu(x_patch)

        gauss_map = torch.zeros_like(x)
        gauss_map[:, :, :H_c, :W_c] = (
            gauss_patch.reshape(B, C, nH, nW, P, P)
                       .permute(0, 1, 2, 4, 3, 5).contiguous()
                       .reshape(B, C, H_c, W_c)
        )
        return gauss_map - raw_norm


class GlobalOTResidual(nn.Module):
    """
    residual = OT_global(x) - zscore_global(x)
    Input:  (B, 3, H, W)
    Output: (B, 3, H, W)
    """
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.max() <= 1.0:
            x = x * 255.0

        B, C, H, W = x.shape
        raw_norm = zscore_gpu(x.reshape(B * C, H * W)).reshape(B, C, H, W)
        x_flat   = x.reshape(B * C, H * W)
        gauss    = quantile_transform_gpu(x_flat)
        return gauss.reshape(B, C, H, W) - raw_norm


# ──────────────────────────────────────────────────────────────
# 3. Color Normalization / Sort
# ──────────────────────────────────────────────────────────────

def decolor(x: torch.Tensor) -> torch.Tensor:
    """채널 평균 제거: x - mean(x, dim=channel)"""
    return x - x.mean(dim=1, keepdim=True)


def patch_sort(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    """각 patch 내부에서 오름차순 정렬 (B, C, H, W) → (B, C, H, W)"""
    B, C, H, W = x.shape
    P   = patch_size
    H_c = (H // P) * P
    W_c = (W // P) * P
    nH  = H_c // P
    nW  = W_c // P
    M   = nH * nW

    result  = x.clone()
    patches = x[:, :, :H_c, :W_c] \
               .reshape(B, C, nH, P, nW, P) \
               .permute(0, 1, 2, 4, 3, 5).contiguous() \
               .reshape(B * C * M, P * P)
    sorted_patches, _ = torch.sort(patches, dim=1)

    result[:, :, :H_c, :W_c] = (
        sorted_patches.reshape(B, C, nH, nW, P, P)
                      .permute(0, 1, 2, 4, 3, 5).contiguous()
                      .reshape(B, C, H_c, W_c)
    )
    return result


# def global_sort(x: torch.Tensor, patch_size: int) -> torch.Tensor:
#     """전체 이미지를 한 번에 오름차순 정렬 (B, C, H, W) → (B, C, H, W)"""
#     B, C, H, W = x.shape
#     P   = patch_size
#     H_c = (H // P) * P
#     W_c = (W // P) * P

#     result = x.clone()
#     flat   = x[:, :, :H_c, :W_c].reshape(B, C, H_c * W_c)
#     sorted_flat, _ = torch.sort(flat, dim=2)
#     result[:, :, :H_c, :W_c] = sorted_flat.reshape(B, C, H_c, W_c)
#     return result
def global_sort(x: torch.Tensor) -> torch.Tensor:
    """전체 이미지를 한 번에 오름차순 정렬 (B, C, H, W) → (B, C, H, W)"""
    B, C, H, W = x.shape
    result = x.clone()
    flat = x.reshape(B, C, H * W)
    sorted_flat, _ = torch.sort(flat, dim=2)
    result = sorted_flat.reshape(B, C, H, W)
    return result


# ──────────────────────────────────────────────────────────────
# 4. Backbone: CLIP RN50 Visual Encoder
# ──────────────────────────────────────────────────────────────

class CLIPResNet50Backbone(nn.Module):
    """
    CLIP pretrained RN50 visual encoder를 backbone으로 사용.

    출력 차원: 1024  (torchvision ResNet50의 2048과 다름)

    CLIP weight 로드 시 fp16으로 초기화되므로 .float()로 fp32 변환.
    OT residual map을 입력으로 받으므로 CLIP 자체 normalization과는 무관.

    Args:
        freeze (bool): True → CLIP weight 전체 freeze (linear probe).
                       False → fine-tuning (default).
    """
    def __init__(self, freeze: bool = False):
        super().__init__()
        clip_model, _ = clip_lib.load("RN50", device="cpu")
        self.encoder = clip_model.visual.float()   # fp16 → fp32

        if freeze:
            for param in self.encoder.parameters():
                param.requires_grad = False
            print('[CLIPResNet50Backbone] CLIP weights frozen (linear probe mode)')
        else:
            print('[CLIPResNet50Backbone] CLIP weights unfrozen (fine-tuning mode)')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, 3, H, W) — OT residual map (fp32)
        → (B, 1024)
        """
        return self.encoder(x.float())   # CLIP visual encoder: (B, 1024)


# ──────────────────────────────────────────────────────────────
# 5. Branch 2: 경량 CNN (global/patch sorted map 동시 처리)
# ──────────────────────────────────────────────────────────────

class GlobalPatch1DCNN(nn.Module):
    """
    1D CNN for global/patch sorted map (보조 branch) — GrayImg 버전

    Input:  (B, 2, H, W) → (B, 2, H*W) 로 flatten해서 1D sequence로 처리
            채널 구성: [global_gray, patch_gray]
    Output: (B, feat_dim)

    Conv1d (groups=1): global/patch 두 채널이 첫 레이어부터 상호작용
    이후 일반 Conv1d: 특징 추출
    """
    def __init__(self, feat_dim: int = 64):
        super().__init__()

        self.group_encoder = nn.Sequential(
            nn.Conv1d(2, 4, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(4),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(4),

            nn.Conv1d(4, 8, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(8),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(4),
        )

        self.encoder = nn.Sequential(
            nn.Conv1d(8, 32, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(4),

            nn.Conv1d(32, feat_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(feat_dim),
            nn.ReLU(inplace=True),
        )

        self.gap = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x = x.reshape(B, C, H * W)
        x = self.group_encoder(x)
        x = self.encoder(x)
        return self.gap(x).flatten(1)


class GlobalPatch2DCNN(nn.Module):
    """
    2D Group Conv CNN for global/patch sorted map (보조 branch) — GrayImg 버전

    Input:  (B, 2, H, W)
            채널 구성: [global_gray, patch_gray]
    Output: (B, feat_dim)
    """
    def __init__(self, feat_dim: int = 64):
        super().__init__()

        self.group_encoder = nn.Sequential(
            nn.Conv2d(2, 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(4, 8, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

        self.encoder = nn.Sequential(
            nn.Conv2d(8, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, feat_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(feat_dim),
            nn.ReLU(inplace=True),
        )

        self.gap = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.group_encoder(x)
        x = self.encoder(x)
        return self.gap(x).flatten(1)


# ──────────────────────────────────────────────────────────────
# 6. Main Detector
# ──────────────────────────────────────────────────────────────

@DETECTOR.register_module()
class GRADE(AbstractDetector):
    """
    GRADE with CLIP RN50 backbone

    Branch 1: patch OT → decolor → patch sort → CLIP RN50 → f1 (B, 1024)
    Branch 2: global/patch interleave → GlobalPatchCNN → f2 (B, diff_feat_dim)
    f_final  = f1 + Proj(f2)   (Proj: diff_feat_dim → 1024)
             → FC(1024 → 2) → Real/Fake

    Config:
        config['gauss_residual']['patch_size']:    int   (default: 32)
        config['gauss_residual']['diff_feat_dim']: int   (default: 64)
        config['gauss_residual']['branch2_mode']:  str   '1d' | '2d' (default: '2d')
        config['gauss_residual']['freeze_clip']:   bool  (default: False)
    """

    # CLIP RN50 backbone의 출력 차원
    BACKBONE_DIM = 1024

    def __init__(self, config=None, load_param: Union[bool, str] = False):
        super().__init__(config, load_param)

        self.config  = config or {}
        gr_cfg = self.config.get('gauss_residual', {})

        self.patch_size    = gr_cfg.get('patch_size',    32)
        self.branch2_patch_size = gr_cfg.get('branch2_patch_size', 32)  # Branch 2에서 global/patch map 생성 시 사용할 patch size
        self.branch2_mode  = gr_cfg.get('branch2_mode', '2d')   # '1d' | '2d'
        self.diff_feat_dim = gr_cfg.get('diff_feat_dim', 64)
        self.freeze_clip   = gr_cfg.get('freeze_clip',   False)

        # OT 모듈
        self.patch_ot  = PatchwiseOTResidual(patch_size=self.patch_size)
        self.patch_ot_b2 = PatchwiseOTResidual(patch_size=self.branch2_patch_size)  # Branch 2용 patch OT
        self.global_ot = GlobalOTResidual()

        # Branch 1: CLIP RN50 backbone (output: 1024)
        self.backbone = self.build_backbone(config)

        # Branch 2: 경량 CNN
        if self.branch2_mode == '2d':
            self.aux_cnn = GlobalPatch2DCNN(feat_dim=self.diff_feat_dim)
        else:   # '1d'
            self.aux_cnn = GlobalPatch1DCNN(feat_dim=self.diff_feat_dim)
        print(f'[GRADE CLIPRN] Branch2 mode: {self.branch2_mode}')

        self.loss_fn = self.build_loss(config)

        # Projection: diff_feat_dim → 1024  (CLIP RN50 dim)
        self.proj = nn.Linear(self.diff_feat_dim, self.BACKBONE_DIM)
        # Classifier: 1024 → 2
        self.fc   = nn.Linear(self.BACKBONE_DIM, 2)

        if load_param:
            path = (load_param if isinstance(load_param, str)
                    else self.config.get('pretrained_path', None))
            if path:
                self.load_state_dict(torch.load(path, map_location='cpu'))
                print(f'[GRADE CLIPRN] Loaded weights from {path}')

    # ── AbstractDetector interface ──────────────────────────────

    def build_backbone(self, config):
        gr_cfg = (config or {}).get('gauss_residual', {})
        return CLIPResNet50Backbone(
            freeze=gr_cfg.get('freeze_clip', False)
        )

    def build_loss(self, config):
        loss_type = (config or {}).get('loss_func', 'cross_entropy')
        if loss_type == 'cross_entropy':
            return nn.CrossEntropyLoss()
        elif loss_type == 'bce':
            return nn.BCEWithLogitsLoss()
        else:
            raise ValueError(f'Unknown loss type: {loss_type}')

    @staticmethod
    def _to_gray(x: torch.Tensor) -> torch.Tensor:
        """
        RGB → grayscale (ITU-R BT.601)
        x: (B, 3, H, W) → (B, 1, H, W)
        """
        return (0.2989 * x[:, 0:1]
                + 0.5870 * x[:, 1:2]
                + 0.1140 * x[:, 2:3])

    def features(self, data_dict: dict) -> torch.Tensor:
        """
        data_dict['image']: (B, 3, H, W) raw image
        returns: (B, 1024)
        """
        x = data_dict['image']                              # (B, 3, H, W)

        # ── Grayscale 변환 ──────────────────────────────────
        x = self._to_gray(x)                               # (B, 1, H, W)

        # ── OT residual 계산 (no grad) ──────────────────────
        with torch.no_grad():
            patch_res  = self.patch_ot(x)                  # (B, 1, H, W)
            patch_res_b2 = self.patch_ot_b2(x)              # Branch 2용 patch OT residual (B, 1, H, W)
            global_res = self.global_ot(x)                 # (B, 1, H, W)

        # ── Branch 1: patch OT → patch sort → repeat(3ch) → CLIP RN50 ──
        # decolor은 단일 채널에서 항등 영(zero)이 되므로 생략
        b1 = patch_sort(patch_res, self.patch_size)        # (B, 1, H, W)
        b1 = b1.repeat(1, 3, 1, 1)                        # (B, 3, H, W) for CLIP
        f1 = self.backbone(b1)                             # (B, 1024)

        # ── Branch 2: global/patch map → 경량 CNN ──────────
        map_g = global_sort(global_res)   # (B, 1, H, W)
        map_p = global_sort(patch_res_b2)   # (B, 1, H, W)

        # [global_gray, patch_gray] → (B, 2, H, W)
        aux_input = torch.cat([map_g, map_p], dim=1)       # (B, 2, H, W)

        f2 = self.aux_cnn(aux_input)                       # (B, diff_feat_dim)
        f2 = self.proj(f2)                                 # (B, 1024)

        # ── Residual connection ─────────────────────────────
        return f1 + f2                                     # (B, 1024)

    def classifier(self, features: torch.Tensor) -> torch.Tensor:
        return self.fc(features)

    def forward(self, data_dict: dict, inference: bool = False) -> dict:
        feat   = self.features(data_dict)
        logits = self.classifier(feat)
        prob   = F.softmax(logits, dim=1)

        pred_dict = {
            'cls':  logits,
            'prob': prob[:, 1],
            'feat': feat,
            'pred': prob[:, 1],
        }

        if not inference:
            pred_dict['loss'] = self.get_losses(data_dict, pred_dict)

        return pred_dict

    def get_losses(self, data_dict: dict, pred_dict: dict) -> dict:
        loss = self.loss_fn(pred_dict['cls'], data_dict['label'])
        return {'overall': loss}

    def get_train_metrics(self, data_dict: dict, pred_dict: dict) -> dict:
        pred_label = (pred_dict['pred'] > 0.5).long()
        acc = (pred_label == data_dict['label']).float().mean().item()
        return {'acc': acc}

