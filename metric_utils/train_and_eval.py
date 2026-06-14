import torch.distributed as dist
import torch.nn.functional as F

import torch
import os
import numpy as np
import cv2
import wandb
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch import nn
from tqdm import tqdm

import train_utils.disturtd_utils as utils
from train_utils.dice_cofficient_loss import dice_coeff, dice_coeff_mask
from train_utils.cldice import soft_dice_cldice
from train_utils.focal_loss import FocalLoss
from train_utils.cldice_metric import clDice_m


def reduce_value(value, average=True):
    if dist.is_available() and dist.is_initialized():
        world_size = dist.get_world_size()
    else:
        world_size = 1
    if world_size < 2:  # 单GPU的情况
        return value

    with torch.no_grad():
        dist.all_reduce(value)
        if average:
            value /= world_size

        return value


def criterion(inputs, target, args):
    loss1 = 0

    # 为BCE设置权重
    weight = (torch.ones_like(target).float() * 0.7).cuda()
    weight[target == 0] = 0.3
    cldice = soft_dice_cldice()

    if type(inputs) is list:
        if args.sigmoid:
            loss1 = sum([nn.BCELoss(weight=weight)(i, target) for i in inputs])
        else:
            loss1 = sum([nn.BCEWithLogitsLoss(weight=weight)(i, target) for i in inputs])
    else:
        if args.sigmoid:
            loss1 = nn.BCELoss(weight=weight)(inputs, target)
        else:
            loss1 = nn.BCEWithLogitsLoss(weight=weight)(inputs, target)

    if args.cldice:
        if type(inputs) is list:
            if not args.sigmoid:
                inputs = [torch.nn.Sigmoid()(i) for i in inputs]
            loss2 = sum([1 - cldice(i, target) for i in inputs])
        else:
            if not args.sigmoid:
                inputs = torch.nn.Sigmoid()(inputs)
            loss2 = 1 - cldice(inputs, target)

    if args.dice:
        if type(inputs) is list:
            if not args.sigmoid:
                inputs = [torch.nn.Sigmoid()(i) for i in inputs]
            loss2 = sum([1 - dice_coeff_mask(i, target) for i in inputs])
        else:
            if not args.sigmoid:
                inputs = torch.nn.Sigmoid()(inputs)
            loss2 = 1 - dice_coeff_mask(inputs, target)

    return 0.7*loss1 + 0.3*loss2


def criterion_focal(inputs, target, args):
    # loss_f = FocalLoss(alpha=[1, args.weight])
    # loss_f = FocalLoss(alpha=0.75)
    if type(inputs) is list:
        inputs = [torch.nn.Softmax(dim=1)(i) for i in inputs]
        loss2 = sum([FocalLoss(i, target, alpha=0.75) for i in inputs])
    else:
        inputs = torch.nn.Softmax(dim=1)(inputs)
        loss2 = FocalLoss(inputs, target, alpha=0.75)

    return loss2


def double_threshold_iteration(index, img, h_thresh, l_thresh, args, save=True):

    b, c, h, w = img.shape
    img = img[0, 0, :, :]
    img = np.array(torch.sigmoid(img).cpu().detach()*255, dtype=np.uint8)
    bin = np.where(img >= h_thresh*255, 255, 0).astype(np.uint8)
    gbin = bin.copy()
    gbin_pre = gbin-1
    while(gbin_pre.all() != gbin.all()):
        gbin_pre = gbin
        for i in range(h):
            for j in range(w):
                if gbin[i][j] == 0 and img[i][j] < h_thresh*255 and img[i][j] >= l_thresh*255:
                    if gbin[i-1][j-1] or gbin[i-1][j] or gbin[i-1][j+1] or gbin[i][j-1] or gbin[i][j+1] or gbin[i+1][j-1] or gbin[i+1][j] or gbin[i+1][j+1]:
                        gbin[i][j] = 255

    if save:
        cv2.imwrite(f"save_picture/bin{index}.png", bin)
        cv2.imwrite(f"save_picture/gbin{index}.png", gbin)

    gbin = gbin / 255
    expanded_array = np.expand_dims(gbin, axis=0)  # 变成 (1, height, width)
    expanded_array = np.expand_dims(expanded_array, axis=0)  # 变成 (1, 1, height, width)

    # 通过复制扩展到指定的 batch_size
    expanded_array = np.tile(expanded_array, (b, c, 1, 1))
    expanded_array = torch.from_numpy(expanded_array).float()
    expanded_array.requires_grad_(True)
    return expanded_array


def evaluate(model, data_loader, num_classes, epoch, args):
    model.eval()
    confmat = utils.ConfusionMatrix(num_classes)
    data_loader = tqdm(data_loader)
    mask = None
    predict = None
    dice_c = 0
    dice_t = 0
    cldice = soft_dice_cldice()

    with torch.no_grad():
        for i, (image, target, img_name) in enumerate(data_loader):
            image, target = image.cuda(), target.cuda()
            # (B,1,H,W)
            output = model(image)
            # output = double_threshold_iteration(i, output, 0.5, 0.3, args, True)
            # output = output.cuda()
            if type(output) is list:
                output = output[0]
            # if not args.sigmoid and not args.use_focal:
            #     output = torch.sigmoid(output)
            # if args.use_focal:
            #     output = nn.Softmax(dim=1)(output)
            #     output = output[:, 1:, :, :]
            output = torch.sigmoid(output)

            truth = output.clone()
            output[output >= 0.5] = 1
            output[output < 0.5] = 0
            confmat.update(target.flatten(), output.long().flatten())
            target = target.unsqueeze(1).float()

            dice_c += dice_coeff(output, target)
            dice_t += cldice(output, target)
            target = target.to(torch.int64)
            # mask = mask.to(torch.int64)
            mask = target.flatten() if mask is None else torch.cat((mask, target.flatten()))
            # 它是概率集合，不能是0，1集合
            predict = truth.flatten() if predict is None else torch.cat((predict, truth.flatten()))

            for i in img_name:  # 遍历 batch 中的每个样本
                # 处理图像和GT，将其转换为numpy格式，假设你希望显示的是图像的像素
                image_np = image.cpu().numpy()[0, 0, :, :]  # 假设是单通道图像
                target_np = target.cpu().numpy()[0, 0, :, :]
                output_np = output.cpu().detach().numpy()[0, 0, :, :]

                # 将图片归一化到 [0, 255]
                image_np = (image_np * 255).astype(np.uint8)
                target_np = (target_np * 255).astype(np.uint8)
                output_np = (output_np * 255).astype(np.uint8)

                # 拼接图像（假设左右拼接：GT | Output | Input）
                combined_image = np.concatenate((target_np, output_np, image_np), axis=1)

                # 使用 WandB 显示拼接图像
                wandb.log({
                    "img_{}".format(i): wandb.Image(combined_image, caption="Epoch {}".format(epoch))
                }, step=epoch)

    mask = mask.cpu().numpy()
    predict = predict.cpu().numpy()
    assert mask.shape == predict.shape, f"维度不对"
    AUC_ROC = roc_auc_score(mask, predict)

    return confmat.compute()[0], confmat.compute()[1], confmat.compute()[2], confmat.compute()[3], confmat.compute()[
        4], confmat.compute()[5], AUC_ROC, dice_c / len(data_loader), dice_t / len(data_loader)


def evaluate_test(model, data_loader, num_classes, args):
    model.eval()
    confmat = utils.ConfusionMatrix(num_classes)
    data_loader = tqdm(data_loader)
    mask = None
    predict = None
    dice_c = 0
    dice_t = 0
    cldice = soft_dice_cldice()
    with torch.no_grad():
        for i, (image, target, img_name) in enumerate(data_loader):
            image, target = image.cuda(), target.cuda()
            # (B,1,H,W)
            output = model(image)
            # output = double_threshold_iteration(i, output, 0.5, 0.3, args, True)
            # output = output.cuda()
            if type(output) is list:
                output = output[0]
            # if not args.sigmoid and not args.use_focal:
            #     output = torch.sigmoid(output)
            # if args.use_focal:
            #     output = nn.Softmax(dim=1)(output)
            #     output = output[:, 1:, :, :]
            output = torch.sigmoid(output)

            truth = output.clone()
            output[output >= 0.5] = 1
            output[output < 0.5] = 0
            confmat.update(target.flatten(), output.long().flatten())
            target = target.unsqueeze(1).float()
            dice_c += dice_coeff(output, target)
            dice_t += cldice(output, target)
            target = target.to(torch.int64)
            # mask = mask.to(torch.int64)
            mask = target.flatten() if mask is None else torch.cat((mask, target.flatten()))
            # 它是概率集合，不能是0，1集合
            predict = truth.flatten() if predict is None else torch.cat((predict, truth.flatten()))

    mask = mask.cpu().numpy()
    predict = predict.cpu().numpy()
    assert mask.shape == predict.shape, f"维度不对"
    AUC_ROC = roc_auc_score(mask, predict)

    return confmat.compute()[0], confmat.compute()[1], confmat.compute()[2], confmat.compute()[3], confmat.compute()[
        4], confmat.compute()[5], AUC_ROC, dice_c / len(data_loader), dice_t / len(data_loader)


def train_one_epoch(model, optimizer, data_loader, epoch, scheduler, args, scaler
                    ):
    model.train()
    total_loss = 0
    data_loader = tqdm(data_loader)
    for image, target, img_name in data_loader:
        image, target = image.cuda(), target.cuda()
        # 适用于BCE损失函数的标签形状 B 1 H W
        target = target.unsqueeze(1).float()
        with torch.cuda.amp.autocast(enabled=scaler is not None):
            output = model(image)
            # output = double_threshold_iteration(1, output, 0.5, 0.3, args, False)
            # output = output.cuda()
            output1 = torch.sigmoid(output)
            output1[output1 >= 0.5] = 1
            output1[output1 < 0.5] = 0
            if not args.use_focal:
                loss = criterion(output, target, args)
            else:
                loss = criterion_focal(output, target, args)
        optimizer.zero_grad()

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()

        data_loader.set_description(
            f"Epoch:{epoch}/{args.epochs}  train_loss:{loss.item()}")

        scheduler.step()



    return total_loss / len(data_loader)


def per_train_one_epoch(model, optimizer, data_loader, epoch, scheduler, args, scaler
                    ):
    model.train()
    total_loss = 0
    data_loader = tqdm(data_loader)
    for image, target in data_loader:
        image, target = image.cuda(), target.cuda()
        # 适用于BCE损失函数的标签形状 B 1 H W
        target = target.unsqueeze(1).float()
        b, c, h, w = target.size()
        target1 = F.interpolate(target, size=h // 2, mode='nearest')
        target2 = F.interpolate(target, size=h // 4, mode='nearest')
        target3 = F.interpolate(target, size=h // 8, mode='nearest')
        target4 = F.interpolate(target, size=h // 16, mode='nearest')
        with torch.cuda.amp.autocast(enabled=scaler is not None):
            dec1, dec2, dec3, dec4, output = model(image)
            if not args.use_focal:
                loss = criterion(output, target, args)
            else:
                loss1 = criterion_focal(dec1, target1, args)
                loss2 = criterion_focal(dec2, target2, args)
                loss3 = criterion_focal(dec3, target3, args)
                loss4 = criterion_focal(dec4, target4, args)
                loss5 = criterion_focal(output, target, args)
                loss = loss1 + loss2 + loss3 + loss4 + loss5
        optimizer.zero_grad()

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()

        data_loader.set_description(
            f"Epoch:{epoch}/{args.epochs}  train_loss:{loss.item()}")

        scheduler.step()
    return total_loss / len(data_loader)

def create_lr_scheduler(optimizer,
                        num_step: int,  # 一个epoch可以计算多少次batch
                        epochs: int,
                        warmup=True,
                        warmup_epochs=1,
                        warmup_factor=1e-4):
    assert num_step > 0 and epochs > 0
    if warmup is False:
        warmup_epochs = 0

    def f(x):
        """
        这里的相当于step
        根据step数返回一个学习率倍率因子，
        注意在训练开始之前，pytorch会提前调用一次lr_scheduler.step()方法
        """
        if warmup is True and x <= (warmup_epochs * num_step):
            alpha = float(x) / (warmup_epochs * num_step)
            # warmup过程中lr倍率因子从warmup_factor -> 1
            return warmup_factor * (1 - alpha) + alpha
        else:
            # warmup后lr倍率因子从1 -> 0
            # 参考deeplab_v2: Learning rate policy
            return (1 - (x - warmup_epochs * num_step) / ((epochs - warmup_epochs) * num_step)) ** 0.9

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=f)
