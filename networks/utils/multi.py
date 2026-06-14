import torch
import torch.nn as nn
# from model.utils.wave import EnhancedHighFreqBlock
import torch.nn.functional as F


class ChannelShuffle(nn.Module):
    def __init__(self, groups):
        super(ChannelShuffle, self).__init__()
        self.groups = groups

    def forward(self, x):
        batch_size, channels, height, width = x.size()
        assert channels % self.groups == 0, "Channels must be divisible by groups"
        ch_per_group = channels // self.groups
        x = x.view(batch_size, self.groups, ch_per_group, height, width)
        x = x.transpose(1, 2).contiguous()  # swap groups and channels
        x = x.view(batch_size, -1, height, width)
        return x


class LightweightCrossScaleInteraction(nn.Module):
    def __init__(self, in_channels, groups=4):
        super().__init__()
        self.groups = groups
        # 通道混洗层（替代自注意力）
        self.shuffle = ChannelShuffle(groups=4)
        # 空间交互卷积
        self.spatial_mixer = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=3, stride=1, padding=1
        )

    def forward(self, x):
        # # x: 多尺度拼接特征 [B, C, H, W]
        # B, C, H, W = x.shape

        # 步骤1：通道分组混洗
        x = self.shuffle(x)  # 强制跨尺度通道交互

        # 步骤2：空间局部交互
        x = x + self.spatial_mixer(x)  # 残差连接
        return x


class DynamicScaleAttention(nn.Module):
    """动态尺度权重：为每个尺度生成自适应重要性权重"""

    def __init__(self, total_channels, reduction_ratio=8):
        super().__init__()
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(total_channels, total_channels // reduction_ratio, kernel_size=1),
            nn.PReLU(),
            nn.Conv2d(total_channels // reduction_ratio, total_channels, kernel_size=1),
            nn.Sigmoid()  # 输出0-1的权重
        )

    def forward(self, x):
        # x: 拼接后的多尺度特征 [B, C, H, W]
        scale_weights = self.channel_attention(x)  # [B, C, 1, 1]
        return x * scale_weights  # 加权特征


class ScaleLevelAttention(nn.Module):

    def __init__(self, in_channels, num_branches):
        super().__init__()
        self.score_conv = nn.Conv2d(in_channels, 1, kernel_size=1)

    def forward(self, branches):
        # 每个 branch: [B, C, H, W]
        scores = [F.adaptive_avg_pool2d(b, 1) for b in branches]  # [B, C, 1, 1]
        scores = [self.score_conv(s) for s in scores]  # [B, 1, 1, 1]
        scores = torch.cat(scores, dim=1)  # [B, num_branches, 1, 1]
        weights = F.softmax(scores, dim=1)  # [B, num_branches, 1, 1]

        stacked = torch.stack(branches, dim=1)  # [B, num_branches, C, H, W]
        weights = weights.unsqueeze(2)  # [B, num_branches, 1, 1, 1]
        fused = torch.sum(stacked * weights, dim=1)  # [B, C, H, W]
        return fused

class DirectionalConvModule(nn.Module):
    def __init__(self, in_channels, out_channels, small_kernel_size=3, large_kernel_size=7):
        super(DirectionalConvModule, self).__init__()

        self.small_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        self.large_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=7, padding=7 // 2),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        self.conv_h = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=(5, 1), padding=(2, 0)),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        self.conv_w = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=(1, 5), padding=(0, 2)),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True))

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        self.conv11 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.scale_weight_fusion = ScaleLevelAttention(in_channels, 4)
        #
        self.shuffle = LightweightCrossScaleInteraction(in_channels)

        self.conv1 = nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=1)
        self.conv11 = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=1)
        self.down = nn.MaxPool2d(2, stride=2)

    def forward(self, x):
        # b, c, h, w = x.size()
        # res = x
        # 应用小卷积核
        small_out = self.small_conv(x)
        # 应用大卷积核
        large_out = self.large_conv(x)
        # 应用垂直方向卷积
        conv_h_out = self.conv_h(x)
        # 应用水平方向卷积
        conv_w_out = self.conv_w(x)

        scales = [small_out, large_out, conv_h_out, conv_w_out]
        x_d = self.scale_weight_fusion(scales)

        x_s = self.shuffle(x_d)
        res = self.conv(x)
        output = x_s + res

        output = self.conv11(output)

        return output


if __name__ == '__main__':
    x = torch.randn(2, 64, 256, 256)

    model = DirectionalConvModule(64, 128)
    output = model(x)
    print(output.shape)