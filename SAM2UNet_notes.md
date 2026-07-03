# SAM2UNet.py 详细说明

这份文档解释 `SAM2UNet.py` 在项目中的作用，以及输入图像在模型内部的形状变化。

## 一句话总结

`SAM2UNet.py` 定义了一个分割模型：**用 SAM2 的 Hiera 图像编码器做特征提取，再接一个类似 U-Net 的解码器输出 mask**。

模型输入：

```text
x: [B, 3, 352, 352]
```

模型输出：

```text
out:  [B, 1, 352, 352]
out1: [B, 1, 352, 352]
out2: [B, 1, 352, 352]
```

其中：

```text
B: batch size
3: RGB 三通道
1: 单通道分割 mask logits
352 x 352: 输入图像尺寸
```

这 3 个输出都是 mask 预测图，只是来自解码器的不同阶段。训练时 `train.py` 会对三个输出分别算 loss，然后相加。

## 整体结构

这个文件里主要有 6 个类：

```text
DoubleConv      两次卷积，用在解码器中
Up              U-Net 风格上采样 + skip connection 拼接
Adapter         给 SAM2 encoder block 加轻量可训练适配器
BasicConv2d     基础卷积模块
RFB_modified    多分支感受野融合模块
SAM2UNet        主模型
```

整体可以理解成：

```text
输入图片
  ↓
SAM2 Hiera Encoder 提取 4 个尺度的特征
  ↓
RFB 把每个尺度的通道数统一变成 64
  ↓
U-Net 式逐级上采样
  ↓
输出 3 个分割预测图
```

## 先理解什么是 Encoder 和 Decoder

分割模型通常可以分成两部分：

```text
Encoder: 编码器，负责提取特征
Decoder: 解码器，负责恢复空间分辨率并输出 mask
```

### Encoder 做什么

输入图片是：

```text
[B, 3, 352, 352]
```

Encoder 会逐渐降低空间尺寸，同时增加通道数。

可以理解为：

```text
图片越来越小，但是每个位置存的信息越来越丰富
```

例如：

```text
[B, 3, 352, 352]
-> [B, 144, 88, 88]
-> [B, 288, 44, 44]
-> [B, 576, 22, 22]
-> [B, 1152, 11, 11]
```

空间尺寸从 `352` 变小到 `11`，但通道数从 `3` 变大到 `1152`。

### Decoder 做什么

Decoder 正好反过来。

它把小尺寸的深层特征逐步放大：

```text
[B, 64, 11, 11]
-> [B, 64, 22, 22]
-> [B, 64, 44, 44]
-> [B, 64, 88, 88]
-> [B, 1, 352, 352]
```

最后输出一张和原图一样大的单通道 mask 图。

## DoubleConv

代码位置：

```python
class DoubleConv(nn.Module):
```

它的作用是连续做两次：

```text
Conv2d -> BatchNorm2d -> ReLU
```

代码核心：

```python
self.double_conv = nn.Sequential(
    nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
    nn.BatchNorm2d(mid_channels),
    nn.ReLU(inplace=True),
    nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
    nn.BatchNorm2d(out_channels),
    nn.ReLU(inplace=True)
)
```

### 形状变化

因为卷积核是 `3x3`，并且 `padding=1`，所以空间尺寸不变。

输入：

```text
[B, in_channels, H, W]
```

输出：

```text
[B, out_channels, H, W]
```

只改变通道数，不改变高和宽。

例如：

```text
[B, 128, 22, 22]
-> [B, 64, 22, 22]
```

## Up

代码位置：

```python
class Up(nn.Module):
```

这是 U-Net 风格的上采样模块。

它做三件事：

```text
1. 把深层特征放大 2 倍
2. 和浅层特征在通道维拼接
3. 用 DoubleConv 融合
```

代码核心：

```python
self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
```

### forward 中的两个输入

```python
def forward(self, x1, x2):
```

其中：

```text
x1: 更深层的特征，空间尺寸更小
x2: 浅层 skip 特征，空间尺寸更大
```

例如第一次解码时：

```text
x1 = x4: [B, 64, 11, 11]
x2 = x3: [B, 64, 22, 22]
```

### 第一步：上采样

```python
x1 = self.up(x1)
```

形状变化：

```text
[B, 64, 11, 11]
-> [B, 64, 22, 22]
```

### 第二步：对齐尺寸

```python
diffY = x2.size()[2] - x1.size()[2]
diffX = x2.size()[3] - x1.size()[3]

x1 = F.pad(x1, [...])
```

这一步是为了处理某些情况下上采样后和 skip 特征差 1 个像素的问题。

例如理论上应该都是：

```text
[B, 64, 22, 22]
```

但有时因为除法取整，可能出现：

```text
x1: [B, 64, 21, 21]
x2: [B, 64, 22, 22]
```

这时就用 `pad` 补齐。

### 第三步：拼接

```python
x = torch.cat([x2, x1], dim=1)
```

`dim=1` 表示在通道维拼接。

如果：

```text
x2: [B, 64, 22, 22]
x1: [B, 64, 22, 22]
```

拼接后：

```text
x: [B, 128, 22, 22]
```

注意：不是高和宽变大，而是通道数相加。

### 第四步：DoubleConv 融合

```python
return self.conv(x)
```

形状变化：

```text
[B, 128, 22, 22]
-> [B, 64, 22, 22]
```

所以一次 `Up` 的整体变化可以写成：

```text
深层 x1: [B, 64, H, W]
浅层 x2: [B, 64, 2H, 2W]

x1 上采样:
[B, 64, 2H, 2W]

拼接:
[B, 128, 2H, 2W]

DoubleConv:
[B, 64, 2H, 2W]
```

## Adapter

代码位置：

```python
class Adapter(nn.Module):
```

这个模块是为了适配 SAM2 的预训练 encoder。

在 `SAM2UNet` 里，SAM2 的 encoder 主体被冻结了：

```python
for param in self.encoder.parameters():
    param.requires_grad = False
```

被冻结意味着原来的 SAM2 参数训练时不更新。

但是完全冻结可能不够适合当前数据集，所以代码给每个 SAM2 block 外面包了一层 `Adapter`。

### Adapter 做什么

代码核心：

```python
dim = blk.attn.qkv.in_features
self.prompt_learn = nn.Sequential(
    nn.Linear(dim, 32),
    nn.GELU(),
    nn.Linear(32, dim),
    nn.GELU()
)
```

它学习一个很小的残差提示：

```python
prompt = self.prompt_learn(x)
promped = x + prompt
net = self.block(promped)
```

可以理解成：

```text
原始特征 x
  ↓
Adapter 学一个小调整 prompt
  ↓
x + prompt
  ↓
送进原来的 SAM2 block
```

Adapter 的目标是：**不大规模改动预训练模型，只学习一点点适配当前任务的变化**。

### 形状变化

Adapter 不改变形状。

输入：

```text
x: 某个 SAM2 block 内部特征
```

输出：

```text
形状和原来 block 的输出一致
```

## BasicConv2d

代码位置：

```python
class BasicConv2d(nn.Module):
```

它是一个基础卷积模块：

```text
Conv2d -> BatchNorm2d
```

代码里虽然定义了：

```python
self.relu = nn.ReLU(inplace=True)
```

但是在 `forward` 里没有用到：

```python
def forward(self, x):
    x = self.conv(x)
    x = self.bn(x)
    return x
```

所以当前实际执行的是：

```text
卷积 -> BN
```

没有 ReLU。

## RFB_modified

代码位置：

```python
class RFB_modified(nn.Module):
```

RFB 可以理解成一个多尺度特征融合模块。

它有 4 个分支：

```text
branch0: 1x1 卷积
branch1: 1x3 + 3x1 + dilation=3
branch2: 1x5 + 5x1 + dilation=5
branch3: 1x7 + 7x1 + dilation=7
```

不同分支看不同范围的信息。

可以粗略理解为：

```text
branch0 看局部
branch1 看稍大范围
branch2 看更大范围
branch3 看最大范围
```

### 为什么需要 RFB

SAM2 encoder 输出的四级特征通道数分别是：

```text
x1: 144
x2: 288
x3: 576
x4: 1152
```

如果直接送进 U-Net decoder，每一级通道数差别很大。

所以用 RFB 做两件事：

```text
1. 多尺度感受野融合
2. 把通道数统一变成 64
```

### RFB 形状变化

例如：

```python
self.rfb1 = RFB_modified(144, 64)
```

输入：

```text
[B, 144, 88, 88]
```

输出：

```text
[B, 64, 88, 88]
```

空间尺寸不变，通道数变成 64。

四个 RFB 的变化：

```text
rfb1: [B, 144, 88, 88]   -> [B, 64, 88, 88]
rfb2: [B, 288, 44, 44]   -> [B, 64, 44, 44]
rfb3: [B, 576, 22, 22]   -> [B, 64, 22, 22]
rfb4: [B, 1152, 11, 11]  -> [B, 64, 11, 11]
```

## SAM2UNet 主模型

代码位置：

```python
class SAM2UNet(nn.Module):
```

这是整个文件的核心。

## 初始化 SAM2

代码：

```python
model_cfg = "sam2_hiera_l.yaml"
if checkpoint_path:
    model = build_sam2(model_cfg, checkpoint_path)
else:
    model = build_sam2(model_cfg)
```

这里构建了一个 SAM2 模型。

如果传入 `checkpoint_path`，就加载 SAM2 预训练权重。

在 `train.py` 中：

```python
model = SAM2UNet(args.hiera_path)
```

所以训练时会通过 `--hiera_path` 指定 SAM2 预训练权重路径。

## 删除 SAM2 不需要的模块

代码：

```python
del model.sam_mask_decoder
del model.sam_prompt_encoder
del model.memory_encoder
del model.memory_attention
del model.mask_downsample
del model.obj_ptr_tpos_proj
del model.obj_ptr_proj
del model.image_encoder.neck
self.encoder = model.image_encoder.trunk
```

原始 SAM2 是一个很复杂的分割模型，里面有：

```text
prompt encoder
mask decoder
memory 相关模块
image encoder
```

这个项目不是直接使用原始 SAM2 的完整分割流程。

它只想要 SAM2 的图像特征提取能力，所以删掉其他模块，只保留：

```text
model.image_encoder.trunk
```

也就是 SAM2 的 Hiera 图像编码器主干。

## 冻结 encoder

代码：

```python
for param in self.encoder.parameters():
    param.requires_grad = False
```

这表示 SAM2 encoder 的原始参数不参与训练。

训练时主要更新：

```text
Adapter
RFB
Up decoder
side/head 输出层
```

这么做的好处：

```text
1. 减少训练参数
2. 保留 SAM2 预训练知识
3. 降低小数据集过拟合风险
```

## 替换 encoder blocks

代码：

```python
blocks = []
for block in self.encoder.blocks:
    blocks.append(Adapter(block))

self.encoder.blocks = nn.Sequential(*blocks)
```

原来：

```text
self.encoder.blocks = 原始 SAM2 block 列表
```

现在变成：

```text
self.encoder.blocks = Adapter(block1), Adapter(block2), ...
```

也就是每个原始 block 外面包一层 Adapter。

这样原 block 可以保留预训练能力，Adapter 负责学习当前任务的轻量调整。

## RFB 和 decoder 定义

代码：

```python
self.rfb1 = RFB_modified(144, 64)
self.rfb2 = RFB_modified(288, 64)
self.rfb3 = RFB_modified(576, 64)
self.rfb4 = RFB_modified(1152, 64)
```

这四个 RFB 分别处理 encoder 输出的四个尺度。

然后定义上采样模块：

```python
self.up1 = Up(128, 64)
self.up2 = Up(128, 64)
self.up3 = Up(128, 64)
self.up4 = Up(128, 64)
```

注意：当前 `forward()` 里只用了：

```text
up1
up2
up3
```

`up4` 定义了，但没有使用。

输出层：

```python
self.side1 = nn.Conv2d(64, 1, kernel_size=1)
self.side2 = nn.Conv2d(64, 1, kernel_size=1)
self.head = nn.Conv2d(64, 1, kernel_size=1)
```

这些 `1x1` 卷积把 64 通道特征变成 1 通道 mask logits。

## forward 完整形状流

代码：

```python
def forward(self, x):
```

输入：

```text
x: [B, 3, 352, 352]
```

### 第一步：SAM2 encoder

代码：

```python
x1, x2, x3, x4 = self.encoder(x)
```

输出四级特征：

```text
x1: [B, 144, 88, 88]
x2: [B, 288, 44, 44]
x3: [B, 576, 22, 22]
x4: [B, 1152, 11, 11]
```

你可以理解成：

```text
x1: 比较浅，空间大，细节多
x2: 中等尺度
x3: 更深，语义更强
x4: 最深，空间最小，语义最强
```

### 第二步：RFB 统一通道

代码：

```python
x1, x2, x3, x4 = self.rfb1(x1), self.rfb2(x2), self.rfb3(x3), self.rfb4(x4)
```

形状变化：

```text
x1: [B, 144, 88, 88]   -> [B, 64, 88, 88]
x2: [B, 288, 44, 44]   -> [B, 64, 44, 44]
x3: [B, 576, 22, 22]   -> [B, 64, 22, 22]
x4: [B, 1152, 11, 11]  -> [B, 64, 11, 11]
```

### 第三步：第一次上采样

代码：

```python
x = self.up1(x4, x3)
```

过程：

```text
x4: [B, 64, 11, 11]
上采样 2 倍 -> [B, 64, 22, 22]

x3: [B, 64, 22, 22]

拼接:
[B, 64, 22, 22] + [B, 64, 22, 22]
-> [B, 128, 22, 22]

DoubleConv:
[B, 128, 22, 22]
-> [B, 64, 22, 22]
```

所以：

```text
x: [B, 64, 22, 22]
```

然后得到第一个侧输出：

```python
out1 = F.interpolate(self.side1(x), scale_factor=16, mode='bilinear')
```

形状变化：

```text
self.side1(x):
[B, 64, 22, 22] -> [B, 1, 22, 22]

上采样 16 倍:
[B, 1, 22, 22] -> [B, 1, 352, 352]
```

所以：

```text
out1: [B, 1, 352, 352]
```

### 第四步：第二次上采样

代码：

```python
x = self.up2(x, x2)
```

过程：

```text
x:  [B, 64, 22, 22]
上采样 2 倍 -> [B, 64, 44, 44]

x2: [B, 64, 44, 44]

拼接:
[B, 64, 44, 44] + [B, 64, 44, 44]
-> [B, 128, 44, 44]

DoubleConv:
[B, 128, 44, 44]
-> [B, 64, 44, 44]
```

所以：

```text
x: [B, 64, 44, 44]
```

第二个侧输出：

```python
out2 = F.interpolate(self.side2(x), scale_factor=8, mode='bilinear')
```

形状变化：

```text
self.side2(x):
[B, 64, 44, 44] -> [B, 1, 44, 44]

上采样 8 倍:
[B, 1, 44, 44] -> [B, 1, 352, 352]
```

所以：

```text
out2: [B, 1, 352, 352]
```

### 第五步：第三次上采样

代码：

```python
x = self.up3(x, x1)
```

过程：

```text
x:  [B, 64, 44, 44]
上采样 2 倍 -> [B, 64, 88, 88]

x1: [B, 64, 88, 88]

拼接:
[B, 64, 88, 88] + [B, 64, 88, 88]
-> [B, 128, 88, 88]

DoubleConv:
[B, 128, 88, 88]
-> [B, 64, 88, 88]
```

所以：

```text
x: [B, 64, 88, 88]
```

最终输出：

```python
out = F.interpolate(self.head(x), scale_factor=4, mode='bilinear')
```

形状变化：

```text
self.head(x):
[B, 64, 88, 88] -> [B, 1, 88, 88]

上采样 4 倍:
[B, 1, 88, 88] -> [B, 1, 352, 352]
```

所以：

```text
out: [B, 1, 352, 352]
```

### 返回

代码：

```python
return out, out1, out2
```

返回：

```text
out:  [B, 1, 352, 352]
out1: [B, 1, 352, 352]
out2: [B, 1, 352, 352]
```

## 为什么返回三个输出

这是为了深监督。

普通模型可能只输出最后一张 mask：

```text
out
```

但这里中间层也输出 mask：

```text
out1
out2
```

训练时：

```python
loss0 = structure_loss(pred0, target)
loss1 = structure_loss(pred1, target)
loss2 = structure_loss(pred2, target)
loss = loss0 + loss1 + loss2
```

也就是：

```text
最终输出要学好
中间输出也要学好
```

这样可以帮助 decoder 的中间层更直接地收到监督信号。

## 和普通 U-Net 的相同点

相同点：

```text
1. 都有 encoder-decoder 结构。
2. 都会逐级下采样提取特征。
3. 都会逐级上采样恢复空间尺寸。
4. 都有 skip connection，把浅层细节特征传给 decoder。
5. decoder 中都有拼接和卷积融合。
```

这里的 `Up` 模块就非常像 U-Net：

```text
上采样深层特征
拼接浅层特征
卷积融合
```

## 和普通 U-Net 的不同点

不同点：

```text
1. 普通 U-Net 的 encoder 通常是普通 CNN，从零训练或用常见 backbone。
2. SAM2UNet 的 encoder 是 SAM2 的 Hiera 预训练图像编码器。
3. SAM2 原本的 prompt encoder、mask decoder、memory 模块被删掉了。
4. SAM2 encoder 主体被冻结，只训练 Adapter 和后面的 decoder。
5. 每一级 encoder 特征先经过 RFB，再进入 decoder。
6. 模型返回 3 个输出，用于深监督。
```

## 完整形状总表

输入：

```text
x: [B, 3, 352, 352]
```

SAM2 encoder：

```text
x1: [B, 144, 88, 88]
x2: [B, 288, 44, 44]
x3: [B, 576, 22, 22]
x4: [B, 1152, 11, 11]
```

RFB 后：

```text
x1: [B, 64, 88, 88]
x2: [B, 64, 44, 44]
x3: [B, 64, 22, 22]
x4: [B, 64, 11, 11]
```

Decoder：

```text
up1(x4, x3): [B, 64, 22, 22]
out1:        [B, 1, 352, 352]

up2(x, x2):  [B, 64, 44, 44]
out2:        [B, 1, 352, 352]

up3(x, x1):  [B, 64, 88, 88]
out:         [B, 1, 352, 352]
```

最终返回：

```text
return out, out1, out2
```

## 常见疑问

### 1. `[B, 64, 22, 22]` 里的 64 是什么意思？

`64` 是通道数。

可以理解成有 64 张 `22 x 22` 的特征图叠在一起。

和 RGB 图的 3 通道类似，只不过这里不是红绿蓝，而是模型自己学出来的 64 种特征。

### 2. 为什么空间尺寸越来越小，通道数越来越大？

encoder 会压缩空间尺寸，让模型看到更大范围的信息。

同时增加通道数，用更多特征图保存更丰富的语义信息。

可以理解为：

```text
浅层: 图大，细节多
深层: 图小，语义强
```

### 3. 什么是 skip connection？

skip connection 就是把 encoder 的浅层特征直接传给 decoder。

例如：

```text
x4 上采样后和 x3 拼接
x 再上采样后和 x2 拼接
x 再上采样后和 x1 拼接
```

这样 decoder 不仅有深层语义，也能拿到浅层细节。

对分割任务很重要，因为 mask 边界需要细节信息。

### 4. 为什么要用 `torch.cat(..., dim=1)`？

`dim=1` 是通道维。

两个特征：

```text
[B, 64, 22, 22]
[B, 64, 22, 22]
```

在通道维拼接后：

```text
[B, 128, 22, 22]
```

高和宽不变，通道数相加。

### 5. 为什么 `side1` 要上采样 16 倍？

`side1` 来自：

```text
[B, 64, 22, 22]
```

先用 `1x1` 卷积变成：

```text
[B, 1, 22, 22]
```

目标训练 mask 是：

```text
[B, 1, 352, 352]
```

因为：

```text
22 x 16 = 352
```

所以要上采样 16 倍。

### 6. 为什么 `out2` 上采样 8 倍？

`out2` 来自：

```text
[B, 1, 44, 44]
```

因为：

```text
44 x 8 = 352
```

所以要上采样 8 倍。

### 7. 为什么最终 `out` 上采样 4 倍？

最终 decoder 特征是：

```text
[B, 64, 88, 88]
```

`head` 后：

```text
[B, 1, 88, 88]
```

因为：

```text
88 x 4 = 352
```

所以要上采样 4 倍。

### 8. 输出的 `out/out1/out2` 是概率图吗？

不是。

它们是 logits，也就是还没有经过 sigmoid 的原始分数。

在 `train.py` 的 `structure_loss` 里会使用：

```python
F.binary_cross_entropy_with_logits(pred, mask, reduce='none')
```

这个函数内部会处理 logits。

后面计算 IoU 时又显式做了：

```python
pred = torch.sigmoid(pred)
```

### 9. `up4` 为什么定义了但没用？

当前代码里：

```python
self.up4 = Up(128, 64)
```

但是 `forward()` 中没有调用 `self.up4`。

所以它目前是冗余定义。

可能是作者从 U-Net 模板改过来时保留下来的，也可能原本计划继续上采样到 `176 x 176`，后来没用。

### 10. `BasicConv2d` 里定义了 ReLU，为什么没用？

代码里有：

```python
self.relu = nn.ReLU(inplace=True)
```

但 `forward()` 里只写了：

```python
x = self.conv(x)
x = self.bn(x)
return x
```

所以这个 ReLU 当前没有被调用。

真正的非线性主要出现在 `RFB_modified` 最后：

```python
x = self.relu(x_cat + self.conv_res(x))
```

以及 `DoubleConv` 里。

### 11. 为什么只保留 SAM2 encoder？

因为这个项目想把 SAM2 当成一个强大的特征提取器。

原始 SAM2 的完整交互式分割流程比较复杂，需要 prompt encoder、mask decoder、memory 等模块。

这个项目做的是普通监督分割训练，所以自己接了一个 U-Net 风格 decoder。

### 12. 这份模型可以理解成什么？

可以理解成：

```text
SAM2 encoder + Adapter + RFB + U-Net decoder
```

更白话一点：

```text
用 SAM2 负责看懂图片
用 RFB 整理不同尺度的特征
用 U-Net decoder 把特征还原成分割 mask
```

