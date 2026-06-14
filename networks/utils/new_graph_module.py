import torch.nn as nn
import torch
import torch.nn.functional as F
from torch.cuda import cudart

from networks.utils.sobel import edge_conv2d, edge_conv2d64, edge_conv2d128, edge_conv2d256, edge_conv2d512, edge_conv2d1024

class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1, relu=True, bn=True, bias=False):
        super(BasicConv2d, self).__init__()
        self.out_channels = out_planes
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_planes, eps=1e-5, momentum=0.01, affine=True) if bn else None
        self.relu = nn.ReLU() if relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x

class ChannelAttention2D(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention2D, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc1   = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2   = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention2D(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention2D, self).__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = BasicConv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)


class GCN(nn.Module):
    def __init__(self, in_channels):
        super(GCN, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.sobel = edge_conv2d512
        self.conv = nn.Conv2d(in_channels, in_channels, 1)
        self.channel = ChannelAttention2D(in_channels)
        self.spatial = SpatialAttention2D()
        self.relu = nn.ReLU(inplace=True)
        self.para = torch.nn.Parameter(torch.ones((1, in_channels, 32, 32), dtype=torch.float32))
        self.adj = torch.nn.Parameter(torch.ones((in_channels, in_channels), dtype=torch.float32))

        self.conv13 = nn.Conv2d(in_channels, in_channels // 2, (1, 3), 1, (0, 1))
        self.conv31 = nn.Conv2d(in_channels, in_channels // 2, (3, 1), 1, (1, 0))
        self.conv11 = nn.Conv2d(in_channels, in_channels, 1)


    def forward(self, x):

        x_e = self.sobel(x)     # 1, 512, 32, 32
        x1 = self.conv13(x)
        x2 = self.conv31(x)
        x_spa = torch.cat([x1, x2], dim=1)
        x_e = x_e + x_spa
        x_t = self.conv(x)      # 1, 512, 32, 32
        b, c, H, W = x_e.size()
        fea_matrix = x_e.view(b, c, H * W)

        e_adj = x_e.mean(dim=(2, 3))  # b, c
        m = torch.ones((b, c, H, W), dtype=torch.float32)

        for i in range(0, b):
            t1 = e_adj[i].unsqueeze(0)
            t2 = t1.t()
            c_adj_s = torch.abs(torch.abs(torch.sigmoid(t1 - t2) - 0.5) - 0.5) * 2
            c_adj_s = (c_adj_s.t() + c_adj_s) / 2

            output0 = torch.mul(torch.mm(self.adj * c_adj_s, fea_matrix[i]).view(1, c, H, W), self.para)

            m[i] = output0

        s_adj = x_t.expand(b, c, H, W)
        combined_att = torch.mul(m.cuda(), s_adj)

        combined_att = self.conv11(combined_att)

        output = torch.nn.functional.relu(combined_att)

        return output

