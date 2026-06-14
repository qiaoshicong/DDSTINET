import pywt
import pywt.data
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial


def create_wavelet_filter(wave, in_size, out_size, type=torch.float):
    w = pywt.Wavelet(wave)
    dec_hi = torch.tensor(w.dec_hi[::-1], dtype=type)
    dec_lo = torch.tensor(w.dec_lo[::-1], dtype=type)
    dec_filters = torch.stack([dec_lo.unsqueeze(0) * dec_lo.unsqueeze(1),
                               dec_lo.unsqueeze(0) * dec_hi.unsqueeze(1),
                               dec_hi.unsqueeze(0) * dec_lo.unsqueeze(1),
                               dec_hi.unsqueeze(0) * dec_hi.unsqueeze(1)], dim=0)

    dec_filters = dec_filters[:, None].repeat(in_size, 1, 1, 1)

    rec_hi = torch.tensor(w.rec_hi[::-1], dtype=type).flip(dims=[0])
    rec_lo = torch.tensor(w.rec_lo[::-1], dtype=type).flip(dims=[0])
    rec_filters = torch.stack([rec_lo.unsqueeze(0) * rec_lo.unsqueeze(1),
                               rec_lo.unsqueeze(0) * rec_hi.unsqueeze(1),
                               rec_hi.unsqueeze(0) * rec_lo.unsqueeze(1),
                               rec_hi.unsqueeze(0) * rec_hi.unsqueeze(1)], dim=0)

    rec_filters = rec_filters[:, None].repeat(out_size, 1, 1, 1)

    return dec_filters, rec_filters


def wavelet_transform(x, filters):
    b, c, h, w = x.shape
    pad = (filters.shape[2] // 2 - 1, filters.shape[3] // 2 - 1)
    x = F.conv2d(x, filters, stride=2, groups=c, padding=pad)
    x = x.reshape(b, c, 4, h // 2, w // 2)
    return x


def inverse_wavelet_transform(x, filters):
    b, c, _, h_half, w_half = x.shape
    pad = (filters.shape[2] // 2 - 1, filters.shape[3] // 2 - 1)
    x = x.reshape(b, c * 4, h_half, w_half)
    x = F.conv_transpose2d(x, filters, stride=2, groups=c, padding=pad)
    return x


class TripleHighFreqAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.query_lh = nn.Conv2d(in_channels, in_channels // 2, 1)
        self.key_hl = nn.Conv2d(in_channels, in_channels // 2, 1)
        self.key_hh = nn.Conv2d(in_channels, in_channels // 2, 1)
        self.value_hl = nn.Conv2d(in_channels, in_channels, 1)
        self.value_hh = nn.Conv2d(in_channels, in_channels, 1)

        self.query_hl = nn.Conv2d(in_channels, in_channels // 2, 1)
        self.key_lh = nn.Conv2d(in_channels, in_channels // 2, 1)
        self.value_lh = nn.Conv2d(in_channels, in_channels, 1)

        self.query_hh = nn.Conv2d(in_channels, in_channels // 2, 1)
        self.value_lh_2 = nn.Conv2d(in_channels, in_channels, 1)
        self.value_hl_2 = nn.Conv2d(in_channels, in_channels, 1)

    def forward(self, lh, hl, hh):
        # LH增强来自HL和HH
        q_lh = self.query_lh(lh)
        k_hl = self.key_hl(hl)
        k_hh = self.key_hh(hh)

        attn_hl = torch.sigmoid((q_lh * k_hl).sum(dim=1, keepdim=True))
        attn_hh = torch.sigmoid((q_lh * k_hh).sum(dim=1, keepdim=True))

        val_hl = self.value_hl(hl)
        val_hh = self.value_hh(hh)

        enhanced_lh = lh + attn_hl * val_hl + attn_hh * val_hh

        # HL增强来自LH和HH
        q_hl = self.query_hl(hl)
        k_lh = self.key_lh(lh)
        attn_lh = torch.sigmoid((q_hl * k_lh).sum(dim=1, keepdim=True))
        val_lh = self.value_lh(lh)

        enhanced_hl = hl + attn_lh * val_lh + attn_hh * val_hh  # 复用 attn_hh 和 val_hh

        # HH增强来自LH和HL
        q_hh = self.query_hh(hh)
        attn_lh_2 = torch.sigmoid((q_hh * k_lh).sum(dim=1, keepdim=True))
        attn_hl_2 = torch.sigmoid((q_hh * k_hl).sum(dim=1, keepdim=True))

        val_lh_2 = self.value_lh_2(lh)
        val_hl_2 = self.value_hl_2(hl)

        enhanced_hh = hh + attn_lh_2 * val_lh_2 + attn_hl_2 * val_hl_2

        return enhanced_lh, enhanced_hl, enhanced_hh


class TripleHighFreqFusion(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.fuse_lh = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, 1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU()
        )
        self.fuse_hl = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, 1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU()
        )
        self.fuse_hh = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, 1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU()
        )

    def forward(self, lh, hl, hh):
        # LH增强：融合HL和HH
        lh_context = self.fuse_lh(torch.cat([hl, hh], dim=1))
        enhanced_lh = lh + lh_context

        # HL增强：融合LH和HH
        hl_context = self.fuse_hl(torch.cat([lh, hh], dim=1))
        enhanced_hl = hl + hl_context

        # HH增强：融合LH和HL
        hh_context = self.fuse_hh(torch.cat([lh, hl], dim=1))
        enhanced_hh = hh + hh_context

        return enhanced_lh, enhanced_hl, enhanced_hh


class SEFusion(nn.Module):
    def __init__(self, in_channels, reduction=8):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels * 2, in_channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels * 2, 1),
            nn.Sigmoid()
        )

    def forward(self, target, aux1, aux2):
        fusion = torch.cat([aux1, aux2], dim=1)
        se_weight = self.se(fusion)
        w1, w2 = se_weight.chunk(2, dim=1)
        out = target + w1 * aux1 + w2 * aux2
        return out

class TripleHighFreqSEFusion(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.fuse_lh = SEFusion(in_channels)
        self.fuse_hl = SEFusion(in_channels)
        self.fuse_hh = SEFusion(in_channels)

    def forward(self, lh, hl, hh):
        enhanced_lh = self.fuse_lh(lh, hl, hh)
        enhanced_hl = self.fuse_hl(hl, lh, hh)
        enhanced_hh = self.fuse_hh(hh, lh, hl)
        return enhanced_lh, enhanced_hl, enhanced_hh



class CrossDirectionAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.query = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, 1),
            nn.BatchNorm2d(in_channels // 2),
            nn.ReLU(inplace=True)
        )
        self.key = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, 1),
            nn.BatchNorm2d(in_channels // 2),
            nn.ReLU(inplace=True)
        )
        self.value = nn.Conv2d(in_channels, in_channels, 1)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, q_feat, k_feat):
        B, C, H, W = q_feat.shape
        q = self.query(q_feat).view(B, C, -1)                  # [B, C, HW]
        k = self.key(k_feat).view(B, C, -1)                    # [B, C, HW]
        v = self.value(k_feat).view(B, C, -1)                  # [B, C, HW]

        attn = torch.bmm(q.permute(0, 2, 1), k) / (C ** 0.5)   # [B, HW, HW]
        attn = self.softmax(attn)

        out = torch.bmm(v, attn.permute(0, 2, 1))              # [B, C, HW]
        out = out.view(B, C, H, W)

        return out


class EnhancedHighFreqBlock(nn.Module):
    def __init__(self, in_channels, wt_type='db2'):
        super().__init__()
        # 初始化小波滤波器
        self.wt_filter, self.iwt_filter = create_wavelet_filter(wt_type, in_channels, in_channels)
        self.wt_filter = nn.Parameter(self.wt_filter, requires_grad=False)
        self.iwt_filter = nn.Parameter(self.iwt_filter, requires_grad=False)

        self.hf_processor = TripleHighFreqSEFusion(in_channels)

        # 低频补偿路径
        self.ll_compensation = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

        self.conv2d = nn.Sequential(
            nn.Conv2d(in_channels * 3, in_channels, 1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels*4, in_channels, 1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

    def forward(self, x):
        # 1. 小波分解
        wt_coeffs = wavelet_transform(x, self.wt_filter)  # [B,C,4,H,W]

        # 2. 分离各子带
        ll = wt_coeffs[:, :, 0, :, :]  # 低频
        lh = wt_coeffs[:, :, 1, :, :]  # 水平高频
        hl = wt_coeffs[:, :, 2, :, :]  # 垂直高频
        hh = wt_coeffs[:, :, 3, :, :]  # 对角高频

        # 3. 高频特征增强

        enhanced_lh, enhanced_hl, enhanced_hh = self.hf_processor(lh, hl, hh)
        hf_features = torch.cat([enhanced_lh, enhanced_hl, enhanced_hh], dim=1)
        # 4. 低频补偿
        hf_features = self.conv2d(hf_features)
        hf_mask = torch.sigmoid(hf_features)
        compensated_ll = ll + self.ll_compensation(ll*hf_mask)



        # 应用增强 (保留原始信息的基础上增加高频成分)
        enhanced = torch.cat([compensated_ll, enhanced_lh, enhanced_hl, enhanced_hh], dim=1)

        enhanced = self.conv1(enhanced)
        enhanced = self.up(enhanced)

        # 5. 重新组合子带
        enhanced_coeffs = torch.stack([ll, lh, hl, hh], dim=2)

        output = self.conv2(enhanced)
        return output


if __name__ == '__main__':
    x = torch.randn(2, 64, 128, 128)

    model = EnhancedHighFreqBlock(64, 128)
    output = model(x)
    print(output.shape)