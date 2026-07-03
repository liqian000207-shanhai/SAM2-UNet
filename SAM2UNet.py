import torch
import torch.nn as nn
import torch.nn.functional as F
from sam2.build_sam import build_sam2

# 双卷积模块
# 使通道数减少一倍[B, 128, 22, 22]-> [B, 64, 22, 22]
class DoubleConv(nn.Module):
    """两次 3x3 卷积，每次后接 BN 和 ReLU；空间尺寸 H/W 不变，只改变通道数。"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # 输入 x: [B, in_channels, H, W]
        # 输出: [B, out_channels, H, W]
        return self.double_conv(x)
    
    
class Up(nn.Module):
    """U-Net 风格的上采样模块：上采样深层特征，再和浅层 skip 特征拼接。"""

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)

    def forward(self, x1, x2):
        # x1 是更深层特征: [B, 64, H, W]；x2 是浅层 skip 特征: [B, 64, 2H, 2W]。
        x1 = self.up(x1)
        # 上采样后 x1: [B, 64, 2H, 2W]，理论上应和 x2 的空间尺寸一致。
        # 但由于取整/插值可能产生 1 像素级尺寸差异，需要对齐。
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        # 对齐由于取整/插值可能产生的 1 像素级尺寸差异，形状仍对齐到 x2。
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])

        # 通道维拼接：[B, 64, 2H, 2W] + [B, 64, 2H, 2W] -> [B, 128, 2H, 2W]。
        x = torch.cat([x2, x1], dim=1)
        # DoubleConv: [B, 128, 2H, 2W] -> [B, 64, 2H, 2W]。
        return self.conv(x)

# 适配 SAM2 的预训练 encoder
class Adapter(nn.Module):
    def __init__(self, blk) -> None:
        super(Adapter, self).__init__()
        self.block = blk
        dim = blk.attn.qkv.in_features
        self.prompt_learn = nn.Sequential(
            nn.Linear(dim, 32),
            nn.GELU(),
            nn.Linear(32, dim),
            nn.GELU()
        )

    def forward(self, x):
        # SAM2 Hiera block 内部使用 token/窗口特征，最后一维是通道维 dim。
        # prompt: 形状与 x 相同，只学习一个轻量残差提示，不改变特征尺寸。
        prompt = self.prompt_learn(x)
        promped = x + prompt
        # 送回原始 SAM2 block，输出形状与该 block 的原输出保持一致。
        net = self.block(promped)
        return net
    
# 1x1 卷积 + BN + ReLU，保持空间尺寸 H/W 不变，只改变通道数。
class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)
        # 代码里虽然定义，但是在 forward 里没有用到
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # 输入 x: [B, in_planes, H, W]
        x = self.conv(x)
        # 输出 x: [B, out_planes, H_out, W_out]，H/W 由 stride、padding、dilation 决定。
        x = self.bn(x)
        return x
    
# RFB 模块：4 个分支使用不同卷积核/膨胀率扩大感受野，空间尺寸保持 H/W 不变。
class RFB_modified(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(RFB_modified, self).__init__()
        self.relu = nn.ReLU(True)
        self.branch0 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
        )
        self.branch1 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 3), padding=(0, 1)),
            BasicConv2d(out_channel, out_channel, kernel_size=(3, 1), padding=(1, 0)),
            # dilation=3 扩大感受野，padding=3 保持 H/W 不变。
            BasicConv2d(out_channel, out_channel, 3, padding=3, dilation=3)
        )
        self.branch2 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 5), padding=(0, 2)),
            BasicConv2d(out_channel, out_channel, kernel_size=(5, 1), padding=(2, 0)),
            # dilation=5 扩大感受野，padding=5 保持 H/W 不变。
            BasicConv2d(out_channel, out_channel, 3, padding=5, dilation=5)
        )
        self.branch3 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 7), padding=(0, 3)),
            BasicConv2d(out_channel, out_channel, kernel_size=(7, 1), padding=(3, 0)),
            # dilation=7 扩大感受野，padding=7 保持 H/W 不变。
            BasicConv2d(out_channel, out_channel, 3, padding=7, dilation=7)
        )
        self.conv_cat = BasicConv2d(4*out_channel, out_channel, 3, padding=1)
        self.conv_res = BasicConv2d(in_channel, out_channel, 1)

    def forward(self, x):
        # 输入 x: [B, in_channel, H, W]。
        # 4 个分支使用不同卷积核/膨胀率扩大感受野，空间尺寸保持 H/W 不变。
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        # 每个分支: [B, out_channel, H, W]；
        # 拼接后: [B, 4*out_channel, H, W]，再压回 [B, out_channel, H, W]。
        x_cat = self.conv_cat(torch.cat((x0, x1, x2, x3), 1))
        # 残差分支 conv_res: [B, in_channel, H, W] -> [B, out_channel, H, W]。
        x = self.relu(x_cat + self.conv_res(x))
        return x


class SAM2UNet(nn.Module):
    def __init__(self, checkpoint_path=None) -> None:
        super(SAM2UNet, self).__init__()
        # 初始化 SAM2    
        model_cfg = "sam2_hiera_l.yaml"
        if checkpoint_path:
            model = build_sam2(model_cfg, checkpoint_path)
        else:
            model = build_sam2(model_cfg)

        # 这里只保留 SAM2 的图像编码器 trunk
        # 删掉原 SAM2 的 prompt、mask decoder 和 memory 相关模块。
        del model.sam_mask_decoder
        del model.sam_prompt_encoder
        del model.memory_encoder
        del model.memory_attention
        del model.mask_downsample
        del model.obj_ptr_tpos_proj
        del model.obj_ptr_proj
        del model.image_encoder.neck
        # 只要 SAM2 的图像特征提取能力
        self.encoder = model.image_encoder.trunk

        # 冻结 SAM2 预训练编码器主体
        # 只训练后面加入的 Adapter、RFB 和解码器。
        for param in self.encoder.parameters():
            param.requires_grad = False

        # 给每个 Hiera block 外包一层 Adapter：
        # 原 block 权重冻结，Adapter 学习轻量残差提示，让预训练特征适配当前分割任务。
        blocks = []
        for block in self.encoder.blocks:
            blocks.append(
                Adapter(block)
            )
        # 原版：self.encoder.blocks = 原始 SAM2 block 列表
        # 也就是每个原始 block 外面包一层 Adapter
        self.encoder.blocks = nn.Sequential(
            *blocks
        )

        # SAM2 Hiera-L 在输入 [B, 3, 352, 352] 时输出 4 级特征：
        # x1 [B,144,88,88]、x2 [B,288,44,44]、x3 [B,576,22,22]、x4 [B,1152,11,11]。
        # RFB 将每一级通道统一压到 64，方便后续 U-Net 式解码拼接。
        self.rfb1 = RFB_modified(144, 64)
        self.rfb2 = RFB_modified(288, 64)
        self.rfb3 = RFB_modified(576, 64)
        self.rfb4 = RFB_modified(1152, 64)

        # 每个 Up 接收两个 64 通道特征，拼接成 128 通道，再用 DoubleConv 输出 64 通道。
        self.up1 = (Up(128, 64))
        self.up2 = (Up(128, 64))
        self.up3 = (Up(128, 64))
        #up4 定义了，但没有使用
        self.up4 = (Up(128, 64))

        # 1x1 卷积把 64 通道特征映射成 1 通道 mask logits。
        self.side1 = nn.Conv2d(64, 1, kernel_size=1)
        self.side2 = nn.Conv2d(64, 1, kernel_size=1)
        self.head = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x):
        # 输入 x: [B, 3, 352, 352]。
        # SAM2 编码器输出 4 个尺度的特征：
        # x1: [B, 144, 88, 88]，约为原图 1/4；比较浅，空间大，细节多
        # x2: [B, 288, 44, 44]，约为原图 1/8；
        # x3: [B, 576, 22, 22]，约为原图 1/16；
        # x4: [B, 1152, 11, 11]，约为原图 1/32。最深，空间最小，语义最强
        x1, x2, x3, x4 = self.encoder(x)

        # RFB 做多尺度感受野融合，并统一通道数：
        # x1: [B, 64, 88, 88]；x2: [B, 64, 44, 44]；
        # x3: [B, 64, 22, 22]；x4: [B, 64, 11, 11]。
        x1, x2, x3, x4 = self.rfb1(x1), self.rfb2(x2), self.rfb3(x3), self.rfb4(x4)

        # 第 1 次解码：x4 上采样到 22x22，与 x3 拼接。
        # x: [B, 64, 22, 22]。
        x = self.up1(x4, x3)
        # side1: [B, 1, 22, 22] -> 上采样 16 倍 -> out1: [B, 1, 352, 352]。
        # 1x1 卷积把 64 通道特征映射成 1 通道 mask logits。
        out1 = F.interpolate(self.side1(x), scale_factor=16, mode='bilinear')

        # 第 2 次解码：x 上采样到 44x44，与 x2 拼接。
        # x: [B, 64, 44, 44]。
        x = self.up2(x, x2)
        # side2: [B, 1, 44, 44] -> 上采样 8 倍 -> out2: [B, 1, 352, 352]。
        out2 = F.interpolate(self.side2(x), scale_factor=8, mode='bilinear')

        # 第 3 次解码：x 上采样到 88x88，与 x1 拼接。
        # x: [B, 64, 88, 88]。
        x = self.up3(x, x1)
        # head: [B, 1, 88, 88] -> 上采样 4 倍 -> out: [B, 1, 352, 352]。
        out = F.interpolate(self.head(x), scale_factor=4, mode='bilinear')

        # 返回 3 个同尺寸 logits，训练时分别和 target [B, 1, 352, 352] 计算损失。
        return out, out1, out2


if __name__ == "__main__":
    with torch.no_grad():
        model = SAM2UNet().cuda()
        x = torch.randn(1, 3, 352, 352).cuda()
        out, out1, out2 = model(x)
        print(out.shape, out1.shape, out2.shape)
