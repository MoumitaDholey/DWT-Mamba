import sys
from typing import Callable, List
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from timm.layers import trunc_normal_, DropPath
from mamba_ssm import Mamba

# adjust this path to your MedMamba installation
sys.path.insert(0, '/media/maitreyamaity/Data/mamba-classifier/models/MedMamba')
from MedMamba import PatchEmbed2D, PatchMerging2D, SS_Conv_SSM, channel_shuffle

# -------------------------
# Latent Feature Encoder
# -------------------------
class LatentFeatureEncoder(nn.Module):
    def __init__(self, in_ch: int = 1, latent_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, latent_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

# -------------------------
# FilterBank
# -------------------------
class FilterBank(nn.Module):
    def __init__(self, in_chans: int):
        super().__init__()
        ll = torch.tensor([[1,1],[1,1]], dtype=torch.float32) * 0.5
        lh = torch.tensor([[1,1],[-1,-1]], dtype=torch.float32) * 0.5
        hl = torch.tensor([[1,-1],[1,-1]], dtype=torch.float32) * 0.5
        hh = torch.tensor([[1,-1],[-1,1]], dtype=torch.float32) * 0.5
        base = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1).repeat(1, in_chans, 1, 1)
        self.register_buffer('haar_filters', base.view(4*in_chans, 1, 2, 2))

    def dwt_subbands(self, x: torch.Tensor):
        B, C, H, W = x.shape
        y = F.conv2d(x, self.haar_filters, stride=2, groups=C)
        y = y.view(B, 4, C, H//2, W//2)
        return y[:,0], y[:,1], y[:,2], y[:,3]

    def normalize_batch(self, fmap: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        flat = fmap.view(fmap.size(0), -1)
        mn = flat.min(1)[0].view(-1,1,1,1)
        mx = flat.max(1)[0].view(-1,1,1,1)
        diff = mx - mn
        safe = torch.where(diff < eps, torch.ones_like(diff), diff)
        return (fmap - mn) / safe

# -------------------------
# SS_Conv_SSM Modified with SE
# -------------------------
class CrossScanMamba2D(nn.Module):
    def __init__(self, d_model, d_state=16, **kwargs):
        super().__init__()
        self.mamba_row = Mamba(d_model=d_model, d_state=d_state, **kwargs)
        self.mamba_col = Mamba(d_model=d_model, d_state=d_state, **kwargs)

    def forward(self, x):
        # x: (B, H, W, C)
        B, H, W, C = x.shape
        # Scan rows
        x_row = x.permute(0, 2, 1, 3).reshape(B*W, H, C)
        y_row = self.mamba_row(x_row).reshape(B, W, H, C).permute(0, 2, 1, 3)
        # Scan columns
        x_col = y_row.permute(0, 1, 3, 2).reshape(B*H, W, C)
        y_col = self.mamba_col(x_col).reshape(B, H, C, W).permute(0, 1, 3, 2)
        return y_col

class SS_Conv_SSM_Modified_SESSMOnly(nn.Module):
    def __init__(self, hidden_dim: int, drop_path: float=0.0,
                 norm_layer: callable=partial(nn.LayerNorm, eps=1e-6),
                 attn_drop_rate: float=0.0, d_state: int=16, reduction: int=4, **kwargs):
        super().__init__()
        self.ln_1 = norm_layer(hidden_dim//2)
        self.conv33conv33conv11 = nn.Sequential(
            nn.BatchNorm2d(hidden_dim // 2),
            nn.Conv2d(hidden_dim // 2, hidden_dim // 2, 3, 1, 1),
            nn.BatchNorm2d(hidden_dim // 2),
            nn.ReLU(),
            nn.Conv2d(hidden_dim // 2, hidden_dim // 2, 3, 1, 1),
            nn.BatchNorm2d(hidden_dim // 2),
            nn.ReLU(),
            nn.Conv2d(hidden_dim // 2, hidden_dim // 2, 1, 1),
            nn.ReLU()
        )
        self.se_ssm  = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden_dim//2, hidden_dim//(2*reduction),1,bias=False), nn.GELU(),
            nn.Conv2d(hidden_dim//(2*reduction), hidden_dim//2,1,bias=False), nn.Sigmoid()
        )
        self.cross_scan_mamba = CrossScanMamba2D(d_model=hidden_dim//2, d_state=d_state, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        left, right = x.chunk(2, dim=-1)
        conv_feat = self.conv33conv33conv11(left.permute(0,3,1,2))
        # SKIP SE here!
        conv_out  = conv_feat.permute(0,2,3,1)

        right_ln = self.ln_1(right)
        ssm_out = self.cross_scan_mamba(right_ln)
        ssm_feat = ssm_out.permute(0,3,1,2)
        ssm_feat = ssm_feat * self.se_ssm(ssm_feat)
        ssm_out  = ssm_feat.permute(0,2,3,1)

        fused = torch.cat([conv_out, ssm_out], dim=-1)
        B, H, W, C = fused.shape
        g = 2
        fused = fused.view(B, H, W, g, C // g).permute(0, 1, 2, 4, 3).reshape(B, H, W, C)
        return fused + x

# -------------------------
# GatedShuffleFusion
# -------------------------
class GatedShuffleFusion(nn.Module):
    def __init__(self, in_ch: int, groups: int=4, reduction: int=4, norm_layer=nn.LayerNorm):
        super().__init__()
        self.gates = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                nn.Linear(in_ch, in_ch//reduction, bias=False), nn.GELU(),
                nn.Linear(in_ch//reduction, in_ch, bias=False), nn.Sigmoid()
            ) for _ in range(groups)
        ])
        self.proj  = nn.Conv2d(in_ch*groups, in_ch, kernel_size=1, bias=False)
        self.norm  = norm_layer(in_ch)
        self.groups= groups
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                trunc_normal_(m.weight, std=0.02)
                if hasattr(m,'bias') and m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, streams: List[torch.Tensor]) -> torch.Tensor:
        gated = []
        for f, g in zip(streams, self.gates):
            w = g(f).view(f.size(0), f.size(1), 1, 1)
            gated.append(f * w)
        cat    = torch.cat(gated, dim=1)
        sh     = channel_shuffle(cat.permute(0,2,3,1), groups=self.groups)
        sh_cf  = sh.permute(0,3,1,2).contiguous()
        res    = sum(gated)
        x      = self.proj(sh_cf) + res
        x_ln   = self.norm(x.permute(0,2,3,1))
        return x_ln.permute(0,3,1,2).contiguous()

# -------------------------
# ModelDWTMamba with Alignment Fusion
# -------------------------
class ModelDWTMamba(FilterBank, nn.Module):
    def __init__(
        self,
        in_chans    : int = 1,
        num_classes : int = 6,
        patch_size  : int = 4,
        dims        : List[int] = [96,192,384,768],
        depths      : List[int] = [2,2,4,2],
        drop_path_rate: float=0.1,
        se_ratio    : int = 4,
        norm_layer  : Callable[...,nn.Module] = nn.LayerNorm,
        patch_norm  : bool = True,
    ):
        nn.Module.__init__(self)
        FilterBank.__init__(self, in_chans)
        self.patch_embed = PatchEmbed2D(patch_size, in_chans, dims[0], norm_layer if patch_norm else None)
        total = sum(depths)
        dpr   = torch.linspace(0, drop_path_rate, total, device=self.haar_filters.device)
        self.branches = nn.ModuleList()
        for _ in range(4):
            idx = 0
            layers = []
            for stage, num in enumerate(depths):
                for _ in range(num):
                    layers.append(SS_Conv_SSM_Modified_SESSMOnly(
                        hidden_dim=dims[stage],
                        drop_path=dpr[idx],
                        norm_layer=partial(norm_layer, eps=1e-6),
                    ))
                    idx += 1
                if stage < len(depths)-1:
                    layers.append(PatchMerging2D(dims[stage], norm_layer))
            self.branches.append(nn.Sequential(*layers))

        self.fuse = GatedShuffleFusion(dims[-1], groups=4, reduction=se_ratio, norm_layer=norm_layer)

        self.avgpool           = nn.AdaptiveAvgPool2d(1)
        self.feature_extractor = LatentFeatureEncoder(in_ch=in_chans, latent_dim=128)
        self.rich_dim          = 128

        self.align_fused = nn.Linear(dims[-1], 256)
        self.align_rich  = nn.Linear(self.rich_dim, 256)
        self.head        = nn.Linear(512, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f1, f2, f3, f4 = self.dwt_subbands(x)
        streams = [self.normalize_batch(f) for f in (f1, f2, f3, f4)]
        feats   = []
        for s, br in zip(streams, self.branches):
            t = self.patch_embed(s)
            y = br(t)
            feats.append(y.permute(0,3,1,2).contiguous())
        fused_vec = self.avgpool(self.fuse(feats)).flatten(1)
        rich_vec  = self.feature_extractor(x)

        fused_aligned = self.align_fused(fused_vec)
        rich_aligned  = self.align_rich(rich_vec)
        return self.head(torch.cat([fused_aligned, rich_aligned], dim=1))
