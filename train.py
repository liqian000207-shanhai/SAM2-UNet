import os
import argparse
import random
import numpy as np
import torch
import torch.optim as opt
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from dataset import FullDataset
from SAM2UNet import SAM2UNet


parser = argparse.ArgumentParser("SAM2-UNet")
parser.add_argument("--hiera_path", type=str, required=True, 
                    help="path to the sam2 pretrained hiera")
parser.add_argument("--train_image_path", type=str, required=True, 
                    help="path to the image that used to train the model")
parser.add_argument("--train_mask_path", type=str, required=True,
                    help="path to the mask file for training")
parser.add_argument('--save_path', type=str, required=True,
                    help="path to store the checkpoint")
parser.add_argument("--epoch", type=int, default=20, 
                    help="training epochs")
parser.add_argument("--lr", type=float, default=0.001, help="learning rate")
parser.add_argument("--batch_size", default=12, type=int)
parser.add_argument("--weight_decay", default=5e-4, type=float)
args = parser.parse_args()


def structure_loss(pred, mask):
    # pred/mask: [B, 1, 352, 352]，pred 是模型输出的 logits，mask 是 0~1 的二值标签。
    # avg_pool2d(mask): [B, 1, 352, 352]，用局部平均和原 mask 的差值突出边界区域。
    # weit: [B, 1, 352, 352]，边界附近权重大，背景/内部区域权重小。
    weit = 1 + 5*torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)

    # wbce: [B, 1, 352, 352]，逐像素 BCE；加权并在 H/W 维求和后变为 [B, 1]。
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduce='none')
    wbce = (weit*wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    # pred: [B, 1, 352, 352]，sigmoid 后变为 0~1 的概率图。
    pred = torch.sigmoid(pred)

    # inter/union: [B, 1]，在空间维度上统计加权交集和并集，用于计算加权 IoU。
    inter = ((pred * mask)*weit).sum(dim=(2, 3))
    union = ((pred + mask)*weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1)/(union - inter+1)

    # wbce/wiou: [B, 1]，mean 后得到一个标量 loss。
    return (wbce + wiou).mean()


def main(args):    
    # FullDataset 单样本输出：
    # image: [3, 352, 352]，RGB 图像；
    # label: [1, 352, 352]，单通道 mask。
    dataset = FullDataset(args.train_image_path, args.train_mask_path, 352, mode='train')

    # DataLoader 组 batch 后：
    # batch['image']: [B, 3, 352, 352]；batch['label']: [B, 1, 352, 352]。
    # B 通常等于 args.batch_size，最后一个 batch 可能小于 args.batch_size。
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=8)
    device = torch.device("cuda")
    model = SAM2UNet(args.hiera_path)
    model.to(device)
    optim = opt.AdamW([{"params":model.parameters(), "initia_lr": args.lr}], lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optim, args.epoch, eta_min=1.0e-7)
    os.makedirs(args.save_path, exist_ok=True)
    for epoch in range(args.epoch):
        for i, batch in enumerate(dataloader):
            # 从 batch 字典中取数据，仍在 CPU：
            # x: [B, 3, 352, 352]；target: [B, 1, 352, 352]。
            x = batch['image']
            target = batch['label']

            # 拷贝到 GPU，形状不变：
            # x: [B, 3, 352, 352]；target: [B, 1, 352, 352]。
            x = x.to(device)
            target = target.to(device)
            optim.zero_grad()

            # SAM2UNet 内部形状变化（输入 352x352 时）：
            # 编码器特征约为 x1 [B,144,88,88]、x2 [B,288,44,44]、
            # x3 [B,576,22,22]、x4 [B,1152,11,11]；
            # RFB 后统一为 64 通道，再逐级上采样并和浅层特征拼接。
            # 返回 3 个全分辨率 logit 图用于深监督：
            # pred0/pred1/pred2: [B, 1, 352, 352]。
            pred0, pred1, pred2 = model(x)

            # 每个预测图都和 target [B, 1, 352, 352] 对齐，分别计算标量 loss。
            loss0 = structure_loss(pred0, target)
            loss1 = structure_loss(pred1, target)
            loss2 = structure_loss(pred2, target)

            # 三个标量 loss 相加，得到最终用于反向传播的标量 loss。
            loss = loss0 + loss1 + loss2
            loss.backward()
            optim.step()
            if i % 50 == 0:
                print("epoch:{}-{}: loss:{}".format(epoch + 1, i + 1, loss.item()))
                
        scheduler.step()
        if (epoch+1) % 5 == 0 or (epoch+1) == args.epoch:
            torch.save(model.state_dict(), os.path.join(args.save_path, 'SAM2-UNet-%d.pth' % (epoch + 1)))
            print('[Saving Snapshot:]', os.path.join(args.save_path, 'SAM2-UNet-%d.pth'% (epoch + 1)))


# def seed_torch(seed=1024):
# 	random.seed(seed)
# 	os.environ['PYTHONHASHSEED'] = str(seed)
# 	np.random.seed(seed)
# 	torch.manual_seed(seed)
# 	torch.cuda.manual_seed(seed)
# 	torch.cuda.manual_seed_all(seed)
# 	torch.backends.cudnn.benchmark = False
# 	torch.backends.cudnn.deterministic = True


if __name__ == "__main__":
    # seed_torch(1024)
    main(args)
