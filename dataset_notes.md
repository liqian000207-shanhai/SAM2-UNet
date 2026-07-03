# dataset.py 详细说明

这份文档用于解释 `dataset.py` 在项目中的作用，尤其是训练数据从硬盘图片变成模型输入 tensor 的完整过程。

## 一句话总结

`dataset.py` 负责：

1. 从文件夹读取图片和 mask。
2. 把图片统一转成 RGB。
3. 把 mask 统一转成单通道灰度图。
4. 训练时 resize 到固定尺寸，例如 `352 x 352`。
5. 做随机翻转增强。
6. 转成 PyTorch tensor。
7. 对图片做归一化。
8. 返回给 `train.py` 使用。

训练时最终送进模型的数据形状是：

```text
x      = batch['image'] -> [B, 3, 352, 352]
target = batch['label'] -> [B, 1, 352, 352]
```

其中：

```text
B: batch size
3: RGB 三通道
1: mask 单通道
352 x 352: 训练时统一后的图像尺寸
```

## 和 train.py 的关系

`train.py` 中有这一句：

```python
dataset = FullDataset(args.train_image_path, args.train_mask_path, 352, mode='train')
```

这表示训练阶段使用 `dataset.py` 中的 `FullDataset`。

然后又有：

```python
dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=8)
```

`FullDataset` 每次返回一张图和一张 mask：

```text
image: [3, 352, 352]
label: [1, 352, 352]
```

`DataLoader` 会把多张样本堆成一个 batch：

```text
image: [B, 3, 352, 352]
label: [B, 1, 352, 352]
```

这就是 `train.py` 中：

```python
x = batch['image']
target = batch['label']
```

拿到的数据。

## 文件结构

`dataset.py` 主要分成三部分：

1. 数据增强和预处理工具类：
   - `Resize`
   - `RandomHorizontalFlip`
   - `RandomVerticalFlip`
   - `ToTensor`
   - `Normalize`

2. 训练/验证数据集：
   - `FullDataset`

3. 测试数据集：
   - `TestDataset`

## ToTensor

`ToTensor` 的作用是把 PIL 图片转换成 PyTorch tensor。

在理解 `ToTensor` 之前，先把图片想成一张表。

一张普通灰度图可以想成一个二维表：

```text
[
  [0,   0,   255],
  [0,   255, 255],
  [255, 0,   0]
]
```

这个例子里图片高是 `3`，宽是 `3`，所以可以说它的形状是：

```text
[H, W] = [3, 3]
```

每个位置只有一个数字，表示这个像素有多亮：

```text
0   -> 黑色
255 -> 白色
128 -> 灰色
```

mask 就常常是这种单通道灰度图。

彩色 RGB 图片不是一个二维表，而是三张二维表叠在一起：

```text
R 红色通道:
[
  [120, 10],
  [30,  80]
]

G 绿色通道:
[
  [60,  20],
  [200, 40]
]

B 蓝色通道:
[
  [30,  255],
  [90,  10]
]
```

这三张表叠起来，才组成一张彩色图。

所以一张 `2 x 2` 的 RGB 图片可以理解成：

```text
高度 H = 2
宽度 W = 2
颜色通道 C = 3
```

普通图片软件或 PIL 里更容易理解成：

```text
[H, W, C] = [2, 2, 3]
```

意思是：

```text
2 行
每行 2 个像素
每个像素有 3 个颜色值，也就是 R/G/B
```

比如第 1 行第 1 列这个像素可能是：

```text
[120, 60, 30]
```

这一个像素里的三个数分别表示：

```text
R = 120
G = 60
B = 30
```

但是 PyTorch 卷积网络习惯的格式不是 `[H, W, C]`，而是：

```text
[C, H, W]
```

也就是把通道数放到最前面。

所以同一张 `2 x 2` RGB 图片：

```text
普通理解: [2, 2, 3]
PyTorch:  [3, 2, 2]
```

这里的 `[3, 2, 2]` 不是三列，而是：

```text
3 个通道
每个通道是一张 2 x 2 的小图
```

放回项目里的训练尺寸就是：

```text
普通理解: [352, 352, 3]
PyTorch:  [3, 352, 352]
```

mask 是灰度图，只有一个通道：

```text
普通理解: [352, 352]
PyTorch:  [1, 352, 352]
```

这里的 `1` 表示只有一个 mask 通道。

代码：

```python
class ToTensor(object):

    def __call__(self, data):
        image, label = data['image'], data['label']
        return {'image': F.to_tensor(image), 'label': F.to_tensor(label)}
```

输入是 PIL 图片：

```text
image: RGB 图片，可以理解成 [H, W, 3]
label: 灰度 mask，可以理解成 [H, W]
```

输出是 tensor：

```text
image: [3, H, W]
label: [1, H, W]
```

注意 PyTorch 图像张量的格式通常是：

```text
[C, H, W]
```

其中：

```text
C: channel，通道数
H: height，高度
W: width，宽度
```

`F.to_tensor` 还会把像素值从 `0~255` 缩放到 `0~1`。

例如：

```text
原像素值 255 -> tensor 中变成 1.0
原像素值 0   -> tensor 中变成 0.0
```

## Resize

`Resize` 的作用是把 image 和 label 统一缩放到指定尺寸。

代码：

```python
class Resize(object):

    def __init__(self, size):
        self.size = size

    def __call__(self, data):
        image, label = data['image'], data['label']

        return {
            'image': F.resize(image, self.size),
            'label': F.resize(label, self.size, interpolation=InterpolationMode.BICUBIC)
        }
```

训练时传入的是：

```python
Resize((size, size))
```

在 `train.py` 里 `size` 是 `352`，所以会变成：

```text
image: PIL RGB [352, 352]
label: PIL L   [352, 352]
```

这一步之后，数据仍然是 PIL 图片，还没有变成 tensor。

完整变化：

```text
原始 image: PIL RGB [H, W]
原始 label: PIL L   [H, W]

Resize 后:
image: PIL RGB [352, 352]
label: PIL L   [352, 352]
```

## RandomHorizontalFlip

`RandomHorizontalFlip` 是随机水平翻转。

代码：

```python
RandomHorizontalFlip(p=0.5)
```

意思是：有 50% 的概率做左右翻转。

例如：

```text
原图: 左边是目标，右边是背景
翻转后: 右边是目标，左边是背景
```

重点是：image 和 label 必须一起翻转。

如果只翻转 image，不翻转 label，图片和标注就错位了，训练会出错。

形状变化：

```text
翻转前:
image: [352, 352]
label: [352, 352]

翻转后:
image: [352, 352]
label: [352, 352]
```

形状不变，只是内容左右交换。

## RandomVerticalFlip

`RandomVerticalFlip` 是随机垂直翻转。

代码：

```python
RandomVerticalFlip(p=0.5)
```

意思是：有 50% 的概率做上下翻转。

形状变化：

```text
翻转前:
image: [352, 352]
label: [352, 352]

翻转后:
image: [352, 352]
label: [352, 352]
```

同样，image 和 label 必须一起翻转。

## Normalize

`Normalize` 的作用是对 RGB 图片做归一化。

代码：

```python
class Normalize(object):
    def __init__(self, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
        self.mean = mean
        self.std = std

    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        image = F.normalize(image, self.mean, self.std)
        return {'image': image, 'label': label}
```

它只处理 `image`，不处理 `label`。

输入：

```text
image: [3, H, W]
label: [1, H, W]
```

输出：

```text
image: [3, H, W]
label: [1, H, W]
```

形状不变。

这里使用的是 ImageNet 的均值和方差：

```python
mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]
```

这样做的原因是 SAM2 的图像编码器是预训练模型，它通常更适应这种归一化后的输入。

## FullDataset

`FullDataset` 是训练时最重要的类。

它继承自 PyTorch 的 `Dataset`：

```python
class FullDataset(Dataset):
```

它主要负责三件事：

1. 找到所有图片和 mask 的路径。
2. 根据 `idx` 读取指定图片和 mask。
3. 对图片和 mask 做 transform，然后返回。

## FullDataset.__init__

代码：

```python
self.images = [image_root + f for f in os.listdir(image_root) if f.endswith('.jpg') or f.endswith('.png')]
self.gts = [gt_root + f for f in os.listdir(gt_root) if f.endswith('.png')]
self.images = sorted(self.images)
self.gts = sorted(self.gts)
```

这几行会从两个文件夹中收集文件：

```text
image_root: 训练图片文件夹
gt_root: mask 文件夹
```

图片支持：

```text
.jpg
.png
```

mask 只支持：

```text
.png
```

然后排序：

```python
sorted(...)
```

排序的目的是保证图片和 mask 一一对应。

例如：

```text
images:
1.jpg
2.jpg
3.jpg

masks:
1.png
2.png
3.png
```

排序后：

```text
images[0] 对应 masks[0]
images[1] 对应 masks[1]
images[2] 对应 masks[2]
```

注意：当前代码用的是：

```python
image_root + f
gt_root + f
```

所以传入的 `image_root` 和 `gt_root` 最好以路径分隔符结尾。

例如 Windows 下：

```text
F:\data\images\
F:\data\masks\
```

如果没有最后的 `\`，路径可能会拼错。

## mode == 'train'

训练模式下：

```python
self.transform = transforms.Compose([
    Resize((size, size)),
    RandomHorizontalFlip(p=0.5),
    RandomVerticalFlip(p=0.5),
    ToTensor(),
    Normalize()
])
```

完整数据流：

```text
1. 读取图片和 mask
image: PIL RGB [H, W]
label: PIL L   [H, W]

2. Resize
image: PIL RGB [352, 352]
label: PIL L   [352, 352]

3. RandomHorizontalFlip
image: PIL RGB [352, 352]
label: PIL L   [352, 352]

4. RandomVerticalFlip
image: PIL RGB [352, 352]
label: PIL L   [352, 352]

5. ToTensor
image: tensor [3, 352, 352]
label: tensor [1, 352, 352]

6. Normalize
image: tensor [3, 352, 352]
label: tensor [1, 352, 352]
```

最后 `FullDataset` 返回：

```python
{
    'image': image,
    'label': label
}
```

## 非 train 模式

如果 `mode` 不是 `'train'`：

```python
self.transform = transforms.Compose([
    Resize((size, size)),
    ToTensor(),
    Normalize()
])
```

区别是没有随机翻转。

完整数据流：

```text
1. 读取图片和 mask
2. Resize
3. ToTensor
4. Normalize
```

最终输出：

```text
image: [3, size, size]
label: [1, size, size]
```

## FullDataset.__getitem__

代码：

```python
def __getitem__(self, idx):
    image = self.rgb_loader(self.images[idx])
    label = self.binary_loader(self.gts[idx])
    data = {'image': image, 'label': label}
    data = self.transform(data)
    return data
```

当你写：

```python
dataset[0]
```

PyTorch 实际调用的就是：

```python
dataset.__getitem__(0)
```

它会做：

```text
1. 读取第 0 张图片。
2. 读取第 0 张 mask。
3. 打包成 {'image': image, 'label': label}。
4. 做 transform。
5. 返回处理后的数据。
```

返回结果：

```python
{
    'image': tensor,  # [3, 352, 352]
    'label': tensor   # [1, 352, 352]
}
```

## FullDataset.__len__

代码：

```python
def __len__(self):
    return len(self.images)
```

作用是告诉 PyTorch 数据集里有多少张图片。

例如训练图片文件夹有 1000 张图片：

```python
len(dataset)
```

结果就是：

```text
1000
```

`DataLoader` 需要通过它知道一轮 epoch 要取多少样本。

## rgb_loader

代码：

```python
def rgb_loader(self, path):
    with open(path, 'rb') as f:
        img = Image.open(f)
        return img.convert('RGB')
```

它的作用是读取图像，并强制转成 RGB。

这样可以保证输出一定是 3 通道：

```text
image: RGB -> tensor 后 [3, H, W]
```

如果不这么做，有些图片可能是灰度图或带 alpha 通道，通道数就不稳定。

## binary_loader

代码：

```python
def binary_loader(self, path):
    with open(path, 'rb') as f:
        img = Image.open(f)
        return img.convert('L')
```

它的作用是读取 mask，并强制转成单通道灰度图。

这样可以保证输出一定是 1 通道：

```text
label: L -> tensor 后 [1, H, W]
```

## TestDataset

`TestDataset` 是测试时使用的数据读取类。

它和 `FullDataset` 不一样：

```text
FullDataset: 训练时配合 DataLoader 使用
TestDataset: 测试时自己维护 index，一张一张读取
```

测试时通常会这样用：

```python
image, gt, name = test_dataset.load_data()
```

## TestDataset.__init__

它也会收集 image 和 gt 路径：

```python
self.images = sorted(self.images)
self.gts = sorted(self.gts)
```

然后定义测试图像 transform：

```python
self.transform = transforms.Compose([
    transforms.Resize((size, size)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])
```

测试图像变化：

```text
PIL RGB [H, W]
-> resize [size, size]
-> tensor [3, size, size]
-> normalize [3, size, size]
```

## TestDataset.load_data

代码：

```python
def load_data(self):
    image = self.rgb_loader(self.images[self.index])
    image = self.transform(image).unsqueeze(0)

    gt = self.binary_loader(self.gts[self.index])
    gt = np.array(gt)

    name = self.images[self.index].split('/')[-1]

    self.index += 1
    return image, gt, name
```

返回三个东西：

```text
image: [1, 3, size, size]
gt:    [H, W]
name:  当前图片文件名
```

其中 `image` 多了一个 batch 维度：

```python
unsqueeze(0)
```

形状变化：

```text
[3, size, size] -> [1, 3, size, size]
```

为什么测试时 `gt` 不 resize？

因为测试评估时通常会把预测图 resize 回原图大小，再和原始尺寸的 gt 比较。

所以测试时：

```text
image: resize 后送进模型
gt: 保留原始大小，用于评估
```

## 训练集和测试集的区别

| 项目 | FullDataset | TestDataset |
| --- | --- | --- |
| 用途 | 训练/验证 | 测试 |
| 是否继承 Dataset | 是 | 否 |
| 是否配合 DataLoader | 是 | 一般不是 |
| image 输出 | `[3, size, size]`，DataLoader 后 `[B, 3, size, size]` | `[1, 3, size, size]` |
| mask/gt 输出 | `[1, size, size]` | `[H, W]` 原始尺寸 |
| 是否随机翻转 | train 模式下会 | 不会 |
| 是否归一化 image | 会 | 会 |

## 常见疑问

### 1. 为什么 image 是 3 通道，label 是 1 通道？

image 是彩色图片，使用 RGB 三通道：

```text
R, G, B -> 3 通道
```

label 是分割 mask，只需要表示每个像素是不是目标，所以用单通道：

```text
背景/目标 -> 1 通道
```

### 2. 为什么 tensor 形状是 `[3, 352, 352]`，不是 `[352, 352, 3]`？

PIL 或 OpenCV 常见图像格式可以理解成：

```text
[H, W, C]
```

PyTorch 的卷积网络默认使用：

```text
[C, H, W]
```

所以 `ToTensor` 会把通道维挪到最前面。

### 3. 为什么 batch 后多了一个 B？

单张图片：

```text
[3, 352, 352]
```

一个 batch 有多张图片，DataLoader 会在最前面加 batch 维：

```text
[B, 3, 352, 352]
```

比如 `batch_size=12`：

```text
[12, 3, 352, 352]
```

### 4. 为什么 mask 也要 resize？

模型输出是固定尺寸：

```text
pred: [B, 1, 352, 352]
```

训练时要和 label 逐像素计算 loss，所以 label 必须也是：

```text
label: [B, 1, 352, 352]
```

如果 mask 不 resize，loss 就无法计算。

### 5. 为什么 mask 不做 Normalize？

mask 是标签，不是自然图像。

它表示每个像素属于背景还是目标：

```text
0: 背景
1: 目标
```

如果对 mask 做 ImageNet normalize，会破坏标签含义。

所以只 normalize image，不 normalize label。

### 6. 为什么训练时要随机翻转？

随机翻转是一种数据增强。

它可以让模型看到更多变化，提高泛化能力。

例如同一个目标出现在左边、右边、上边、下边，模型都能学习到。

### 7. 为什么 image 和 label 要一起翻转？

因为 label 是 image 的像素级标注。

如果只翻转 image，不翻转 label：

```text
图像中的目标位置变了
mask 中的目标位置没变
```

这样训练信号就是错的。

### 8. 为什么 TestDataset 的 gt 保留原始尺寸？

测试时常见流程是：

```text
1. image resize 到模型输入尺寸
2. 模型输出预测 mask
3. 把预测 mask resize 回原图尺寸
4. 和原始 gt 比较或保存
```

所以 gt 保留原图尺寸更方便做最终评估。

### 9. `gt_transform` 为什么定义了但没用？

`TestDataset` 中有：

```python
self.gt_transform = transforms.ToTensor()
```

但 `load_data` 中实际没有使用它。

当前代码是直接：

```python
gt = np.array(gt)
```

所以 `gt_transform` 暂时是冗余的，删掉通常也不影响当前测试流程。

### 10. `image_root + f` 有什么风险？

当前代码用字符串直接拼路径：

```python
image_root + f
```

这要求 `image_root` 末尾必须有路径分隔符。

正确示例：

```text
F:\data\images\
```

风险示例：

```text
F:\data\images
```

如果没有最后的 `\`，拼出来可能变成：

```text
F:\data\images1.jpg
```

更稳妥的写法是：

```python
os.path.join(image_root, f)
```

不过当前文档只解释代码，没有修改这部分逻辑。

### 11. mask 用 BICUBIC resize 会不会有问题？

当前代码：

```python
F.resize(label, self.size, interpolation=InterpolationMode.BICUBIC)
```

对 mask 使用 `BICUBIC` 插值，可能会把原本只有 `0/255` 的 mask 插值出中间灰度值。

例如：

```text
0, 255 -> resize 后可能出现 37, 128, 220 等
```

转成 tensor 后就可能变成：

```text
0.145, 0.502, 0.863
```

对于某些分割任务这不一定致命，因为 loss 可以接受软标签；但如果你希望 mask 保持严格二值，通常会使用：

```python
InterpolationMode.NEAREST
```

这属于潜在改进点。

### 12. 训练阶段完整形状流

```text
原始文件:
image: RGB 图片
mask:  灰度图片

读取后:
image: PIL RGB [H, W]
label: PIL L   [H, W]

Resize:
image: PIL RGB [352, 352]
label: PIL L   [352, 352]

随机翻转:
image: PIL RGB [352, 352]
label: PIL L   [352, 352]

ToTensor:
image: tensor [3, 352, 352]
label: tensor [1, 352, 352]

Normalize:
image: tensor [3, 352, 352]
label: tensor [1, 352, 352]

DataLoader:
image: tensor [B, 3, 352, 352]
label: tensor [B, 1, 352, 352]

送入模型:
x:      [B, 3, 352, 352]
target: [B, 1, 352, 352]
```
