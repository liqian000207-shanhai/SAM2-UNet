import torchvision.transforms.functional as F
import numpy as np
import random
import os
from PIL import Image
from torchvision.transforms import InterpolationMode
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

class ToTensor(object):

    def __call__(self, data):
        # 输入 image/label 都是 PIL Image：
        # image: RGB，尺寸 [H, W]；label: L 单通道，尺寸 [H, W]。
        image, label = data['image'], data['label']

        # F.to_tensor 会把 PIL 转成 float tensor，并把数值缩放到 [0, 1]：
        # image: [3, H, W]；label: [1, H, W]。
        return {'image': F.to_tensor(image), 'label': F.to_tensor(label)}

#把图片和 mask 都缩放到统一大小
class Resize(object):

    def __init__(self, size):
        self.size = size

    def __call__(self, data):
        # 输入 image/label 是 PIL Image，空间尺寸可能不是训练尺寸。
        image, label = data['image'], data['label']

        # 输出仍是 PIL Image，统一 resize 到 self.size，例如 (352, 352)。
        # image: RGB [352, 352]；
        # label: L [352, 352]。
        return {'image': F.resize(image, self.size), 'label': F.resize(label, self.size, interpolation=InterpolationMode.BICUBIC)}


class RandomHorizontalFlip(object):
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, data):
        # 水平翻转只改变左右位置，不改变尺寸和通道。
        image, label = data['image'], data['label']

        if random.random() < self.p:
            return {'image': F.hflip(image), 'label': F.hflip(label)}

        return {'image': image, 'label': label}


class RandomVerticalFlip(object):
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, data):
        # 垂直翻转只改变上下位置，不改变尺寸和通道。
        image, label = data['image'], data['label']

        if random.random() < self.p:
            return {'image': F.vflip(image), 'label': F.vflip(label)}

        return {'image': image, 'label': label}

# Normalize 类用于对图像进行归一化处理
# 使用 ImageNet 的均值和标准差。
# 它不会改变标签的值，只对图像进行处理。
# 为什么要这么做？
# 因为 SAM2 的图像编码器是预训练模型，它更习惯这种归一化后的输入
class Normalize(object):
    def __init__(self, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
        self.mean = mean
        self.std = std

    def __call__(self, sample):
        # 输入 image: [3, H, W]，label: [1, H, W]。
        image, label = sample['image'], sample['label']
        # 只对 RGB 图像按 ImageNet 均值/方差归一化，label 保持 0~1 不变。
        # 输出 image/label 形状不变。
        image = F.normalize(image, self.mean, self.std)
        return {'image': image, 'label': label}
    

class FullDataset(Dataset):
    def __init__(self, image_root, gt_root, size, mode):
        # 收集图像和 mask 路径，并排序保证一一对应。
        # 注意：这里直接用 image_root + f 拼路径，
        # image_root/gt_root 需要以路径分隔符结尾。
        self.images = [image_root + f for f in os.listdir(image_root) if f.endswith('.jpg') or f.endswith('.png')]
        self.gts = [gt_root + f for f in os.listdir(gt_root) if f.endswith('.png')]
        #排序是为了让图片和 mask 对上。
        self.images = sorted(self.images)
        self.gts = sorted(self.gts)
        if mode == 'train':
            # 训练阶段：
            # PIL RGB/L -> resize 到 [size, size] -> 随机翻转 -> tensor -> normalize。
            # 单样本最终输出 image [3, size, size]，label [1, size, size]。
            self.transform = transforms.Compose([
                Resize((size, size)),
                # 医学图像分割、显著性目标分割里，翻转图像可以增加训练数据多样性
                # 随机水平翻转，p=0.5。
                RandomHorizontalFlip(p=0.5),
                # 随机垂直翻转，p=0.5。
                RandomVerticalFlip(p=0.5),
                ToTensor(),
                Normalize()
            ])
        else:
            # 非训练阶段不做随机增强，只 resize、转 tensor、归一化。
            # 单样本最终输出形状同样是 image [3, size, size]，label [1, size, size]。
            self.transform = transforms.Compose([
                Resize((size, size)),
                ToTensor(),
                Normalize()
            ])

    def __getitem__(self, idx):
        # 读取原始文件：
        # image 是 PIL RGB，原始尺寸 [H, W]；label 是 PIL L，原始尺寸 [H, W]。
        image = self.rgb_loader(self.images[idx])
        label = self.binary_loader(self.gts[idx])
        data = {'image': image, 'label': label}

        # transform 后：
        # image: [3, size, size]；
        # label: [1, size, size]。
        # 在 train.py 的 DataLoader 中会再堆叠成 [B, 3, size, size] 和 [B, 1, size, size]。
        data = self.transform(data)
        return data

    def __len__(self):
        return len(self.images)

    def rgb_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            # 统一转成 RGB，保证后续 tensor 通道数为 3。
            return img.convert('RGB')

    def binary_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            # 统一转成灰度图 L，保证后续 mask tensor 通道数为 1。
            return img.convert('L')
        

class TestDataset:
    def __init__(self, image_root, gt_root, size):
        # 测试集按路径排序，让 image 和 gt 按文件名顺序对应。
        self.images = [image_root + f for f in os.listdir(image_root) if f.endswith('.jpg') or f.endswith('.png')]
        self.gts = [gt_root + f for f in os.listdir(gt_root) if f.endswith('.png')]
        self.images = sorted(self.images)
        self.gts = sorted(self.gts)
        # 测试图像 transform：
        # PIL RGB [H, W] -> resize [size, size] -> tensor [3, size, size] -> normalize。
        self.transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])
        # 这里定义了 gt_transform，但 load_data 中实际没有使用；gt 会保留原始尺寸并转为 numpy。
        self.gt_transform = transforms.ToTensor()
        self.size = len(self.images)
        self.index = 0

    def load_data(self):
        # image: PIL RGB 原始尺寸 [H, W]。
        image = self.rgb_loader(self.images[self.index])
        # transform 后 image: [3, size, size]；unsqueeze(0) 后变成 [1, 3, size, size]。
        image = self.transform(image).unsqueeze(0)

        # gt 保留原始尺寸，用于和预测结果按原图大小评估：
        # PIL L [H, W] -> numpy [H, W]。
        gt = self.binary_loader(self.gts[self.index])
        gt = np.array(gt)

        # 当前样本文件名，用于保存预测图或打印结果。
        name = self.images[self.index].split('/')[-1]

        self.index += 1
        return image, gt, name

    def rgb_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            # 统一转成 RGB，保证测试图像 tensor 为 3 通道。
            return img.convert('RGB')

    def binary_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            # 统一转成灰度图 L，测试时保留原始 H/W。
            return img.convert('L')
