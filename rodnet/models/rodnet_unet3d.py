import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv3D(nn.Module):
    """
    3D U-Net 中的基础卷积块: 包含两次 (Conv3d -> BatchNorm3d -> ReLU)
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class RODNetUNet3D(nn.Module):
    """
    针对双 4D 毫米波雷达定制的轻量级 3D U-Net (无 DCN，方便 TensorRT 部署)
    输入张量形状: (Batch_Size, Doppler_Channels, Range, Azimuth, Elevation)
    输出张量形状: (Batch_Size, n_class, Range, Azimuth, Elevation)
    """
    def __init__(self, in_channels, n_class):
        super(RODNetUNet3D, self).__init__()
        # in_channels: 等于多普勒 (Doppler) 维度的 bin 数量
        # n_class: 类别数 (例如: 汽车、人、非机动车 + 噪声背景)

        # ================= 编码器 (Encoder) - 特征提取与下采样 =================
        self.inc = DoubleConv3D(in_channels, 16)
        # MaxPool3d 会让 3D 空间分辨率减半 (Range/2, Azimuth/2, Elevation/2)
        self.down1 = nn.Sequential(nn.MaxPool3d(2), DoubleConv3D(16, 32))
        self.down2 = nn.Sequential(nn.MaxPool3d(2), DoubleConv3D(32, 64)) # 瓶颈层 (Bottleneck)

        # ================= 解码器 (Decoder) - 上采样与跳跃连接 =================
        self.up1 = nn.ConvTranspose3d(64, 32, kernel_size=2, stride=2)
        # 跳跃连接拼接后，通道数加倍: 32 (来自 up1) + 32 (来自 down1) = 64
        self.conv_up1 = DoubleConv3D(64, 32)

        self.up2 = nn.ConvTranspose3d(32, 16, kernel_size=2, stride=2)
        # 跳跃连接拼接后，通道数加倍: 16 (来自 up2) + 16 (来自 inc) = 32
        self.conv_up2 = DoubleConv3D(32, 16)

        # ================= 输出层 (Output) - 直接回归置信立方体 =================
        self.outc = nn.Conv3d(16, n_class, kernel_size=1)
        
        # 任务书要求“平方误差回归损失(MSE)”回归置信度。
        # 置信度的物理意义是 0~1 之间的高斯概率，因此在最后加一个 Sigmoid 激活函数。
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x.shape: [B, C_dop, R, A, E]
        
        # 1. 编码阶段 (下采样)
        x1 = self.inc(x)         # [B, 16, R, A, E]
        x2 = self.down1(x1)      # [B, 32, R/2, A/2, E/2]
        x3 = self.down2(x2)      # [B, 64, R/4, A/4, E/4]

        # 2. 解码阶段 1 (上采样 + 跳跃连接)
        x = self.up1(x3)         # [B, 32, R/2, A/2, E/2]
        # 跳跃连接 (Skip Connection)：按 Channel 维度 (dim=1) 拼接
        x = torch.cat([x2, x], dim=1) # [B, 64, R/2, A/2, E/2]
        x = self.conv_up1(x)     # [B, 32, R/2, A/2, E/2]

        # 3. 解码阶段 2 (上采样 + 跳跃连接)
        x = self.up2(x)          # [B, 16, R, A, E]
        x = torch.cat([x1, x], dim=1) # [B, 32, R, A, E]
        x = self.conv_up2(x)     # [B, 16, R, A, E]

        # 4. 回归置信立方体 (Confidence Cube)
        logits = self.outc(x)    # [B, n_class, R, A, E]
        conf_cube = self.sigmoid(logits) # 映射到 0~1 的高斯置信度
        
        return conf_cube