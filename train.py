import os
import random

from PIL import Image

# import wandb

import torch
import torch.nn as nn
import numpy as np
# from matplotlib import pyplot as plt
from tqdm import tqdm
from torch.utils.data import DataLoader

import time
from dataset import seg_dataset, RandomGenerator
import torch.backends.cudnn as cudnn
from metric import get_metrics
from metric_utils.dice_cofficient_loss import dice_coeff, dice_coeff_mask
from metric_utils.cldice import soft_dice_cldice, soft_cldice, soft_cldice_dice, soft_dice

from networks.freeze2 import UNet
from skimage.morphology import skeletonize
import kornia.morphology as morph


class BCELoss(nn.Module):
    def __init__(self, reduction="mean", pos_weight=1.0):
        pos_weight = torch.tensor(pos_weight).cuda(0)
        super(BCELoss, self).__init__()
        self.bce_loss = nn.BCEWithLogitsLoss(
            reduction=reduction, pos_weight=pos_weight
        )

    def forward(self, predictions, targets):
        return self.bce_loss(predictions, targets)


def seed_torch(seed):
    # 随机种子
    cudnn.benchmark = False
    cudnn.deterministic = True
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


def evaluate(model, test_dataloader, loss_ce, image_size):
    model.eval()
    test_loss = 0.0
    dice_scores = []
    cldice_scores = []
    f1_list = []
    sen_list = []
    sp_list = []
    iou_list = []
    mcc_list = []
    pr_list = []
    acc_list = []
    # cl_dice = soft_dice_cldice()
    cl_dice = soft_cldice()

    with torch.no_grad():
        for batch in tqdm(test_dataloader, desc='Evaluating', ncols=160):
            img = batch['img'].cuda(0)
            label = batch['label'].cuda(0).unsqueeze(1)

            # img = batch[0].cuda(0)
            # label = batch[1].cuda(0)

            ske, seg, pre = model(img)
            # loss = 0.0
            # loss = loss_ce(pred, label)
            # test_loss += loss.item()

            output_seg = torch.sigmoid(pre)
            output_seg[output_seg >= 0.5] = 1
            output_seg[output_seg < 0.5] = 0
            output_seg = output_seg.cpu()
            label = label.cpu()

            # Calculate Dice and CLDice scores
            dice_seg = dice_coeff(output_seg, label)
            # cldice_seg = cl_dice(output_seg, label.float())
            cldice_seg = 1. - cl_dice(label.float(), output_seg)
            # dice_ske = dice_coeff(output_ske, label_ske)
            # cldice_ske = 1. - cl_dice(output_ske, label_ske.float())

            dice_scores.append(dice_seg.item())
            cldice_scores.append(cldice_seg)
            # dice_scores.append(dice_ske.item())
            # cldice_scores.append(cldice_ske)

            pred = pre[0, 0]
            label = label[0, 0]
            metric = get_metrics(pre, label)

            f1_list.append(metric["F1"])
            sen_list.append(metric["Sen"])
            sp_list.append(metric["Sp"])
            iou_list.append(metric["IOU"])
            mcc_list.append(metric["MCC"])
            pr_list.append(metric["Pre"])
            acc_list.append(metric["ACC"])


    avg_test_loss = test_loss / len(test_dataloader)
    avg_dice = np.mean(dice_scores)
    avg_cldice = np.mean(cldice_scores)
    avg_f1 = np.mean(f1_list)
    avg_sen = np.mean(sen_list)
    avg_sp = np.mean(sp_list)
    avg_iou = np.mean(iou_list)
    avg_mcc = np.mean(mcc_list)
    avg_pr = np.mean(pr_list)
    avg_acc = np.mean(acc_list)
    print(f"Test Loss: {avg_test_loss:.4f}, Avg Dice: {avg_f1:.4f}, Avg CLDice: {avg_cldice:.4f}")
    return avg_test_loss, avg_dice, avg_cldice, avg_f1, avg_sen, avg_sp, avg_iou, avg_mcc, avg_pr, avg_acc

def train(
        seed,
        base_path,
        dataset_name,
        image_size,
        batch_size,
        lr,
        weight_decay,
        epochs,
        ckpt
):

    train_dataset = seg_dataset(base_path=base_path, name=dataset_name, mode='train', transform=RandomGenerator(), image_size=image_size)

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=6, pin_memory=False)
    test_dataset = seg_dataset(base_path=base_path, name=dataset_name, mode='test', transform=None, image_size=image_size)

    test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    model = UNet().cuda(0)
    # model = Segmodel(in_channels=1, num_classes=1, img_size=image_size, device = 'cuda:0').cuda(0)
    # model = FRNet(1,1).cuda(0)
    # model = Model(1, 1).cuda(0)

    loss_ce = BCELoss()

    optimizer = torch.optim.SGD(model.parameters(),  lr=lr, momentum=0.9, weight_decay=weight_decay)
    # optimizer = torch.optim.SGD(filter(lambda p: p.requires_grad, model.parameters()),
    #                             lr=lr, momentum=0.9, weight_decay=weight_decay)

    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda epoch: (1 - epoch / epochs) ** 0.9)
    # lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

    loss_list = []
    # best_dice = 0.0
    best_f1 = 0.0
    early_step = 0
    dice_scores = []
    cldice_scores = []
    ske_loss = soft_cldice()
    # seg_loss = soft_dice()


    for epoch in range(epochs):
        model.train()
        loop = tqdm(enumerate(train_dataloader), total=len(train_dataloader), ncols=160)
        for step, batch in loop:
            # img = batch['img'].cuda(0).squeeze()
            img = batch['img'].cuda(0)
            label = batch['label'].cuda(0).unsqueeze(1)
            # img = batch[0].cuda(0)
            # label = batch[1].cuda(0)

            ske, seg_f, pre_seg= model(img)
            # print(ske.requires_grad)

            # 分割损失计算
            loss_seg = loss_ce(seg_f, label)
            loss_pre = loss_ce(pre_seg, label)
            # seg_f = torch.sigmoid(seg_f)
            # loss_seg = soft_dice(label, seg_f)

            # 计算骨架损失
            # ske_prob = torch.sigmoid(ske)
            cldice_loss = loss_ce(ske, label)

            # 总损失
            # loss = 0.5 * loss_seg + 0.5 * cldice_loss
            loss = loss_seg + cldice_loss + loss_pre
            # loss = cldice_loss
            optimizer.zero_grad()
            loss.backward()

            optimizer.step()
            loss_list.append(loss.item())

            loop.set_description(
                'TRAIN ({}) | Loss: {:.4f} |'.format(
                    epoch + 1, np.mean(loss_list)))

        avg_loss = np.mean(loss_list)
        lr_scheduler.step()
        avg_test_loss, avg_dice, avg_cldice, avg_f1, avg_sen, avg_sp, avg_iou, avg_mcc, avg_pr, avg_acc = evaluate(model, test_dataloader, loss_ce, image_size)
        dice_scores.append(avg_dice)
        cldice_scores.append(avg_cldice)

        # Save checkpoint if it's the best model so far
        if avg_f1 > best_f1:
            best_f1 = avg_f1
            early_step = 0
            path = os.path.join(ckpt, f'best_SPEG_seed{seed}.pth')
            torch.save(model.state_dict(), path)
            print(f"New best model saved at epoch {epoch + 1} with Dice: {avg_f1:.4f}")

            results_dir = './XCAD_RESULT/free_2_lr0.02_500_2024_2'
            if not os.path.exists(results_dir):  # 如果目录不存在，创建目录
                os.makedirs(results_dir)
            results_file = os.path.join(results_dir, f'{seed}.txt')
            if not os.path.exists(results_file):
                with open(results_file, 'w') as file:
                    file.write('')  # 创建一个空文件

            with (open(results_file, "a") as f):
                train_info = f"epoch: {epoch}\n" \
                             f"sensitivity: {avg_sen:.4f}\n" \
                             f"F1-score: {avg_f1:.4f}\n" \
                             f"IoU: {avg_iou:.4f}\n" \
                             f"MCC: {avg_mcc:.4f}\n" \
                             f"specificity:{avg_sp:.4f}\n" \
                             f"precision: {avg_pr:.4F}\n" \
                             f"accuracy: {avg_acc:.4f}\n" \
                             f"dice: {avg_dice:.4f}\n" \
                             f"dice_topo: {avg_cldice:.4f}\n"
                f.write(train_info + "\n")
        else:
            early_step += 1
        if early_step >= 100:
            print(f"Early stopping at epoch {epoch} because validation Dice has not improved for 100 epochs.")
            break


if __name__ == '__main__':
    seed_list = [3407, 42, 924]

    seed = 2024
    seed_torch(seed)
    # base_path = './dataset'
    base_path = '/home/lts/lab/cm/ves/dataset'
    dataset_name = 'XCAD'  # ['DCA1', 'XCAD', 'CHUAC', 'DP-A']
    image_size = 512 # 'DCA1': 300, else: 512
    batch_size = 2
    # batch_size = 490
    lr = 0.02  # 'DCA1': 0.005, 'XCAD': 0.06, 'CAXF': 0.08, 'CADSA': 0.03
    weight_decay = 1e-6    #1e-4, 6
    epochs = 500  # 'DCA1': 600, 'XCAD': 700, 'CAXF': 800, 'CADSA': 200

    print(dataset_name)

    print('*' * 20)
    print(seed)
    ckpt = './checkpoint/XCAD/free_2_lr0.02_500_2024_2'
    if not os.path.exists(ckpt):  # 如果目录不存在，创建目录
        os.makedirs(ckpt)
    torch.autograd.set_detect_anomaly(True)
    train(seed, base_path, dataset_name, image_size, batch_size, lr, weight_decay, epochs, ckpt)
    torch.autograd.set_detect_anomaly(False)
