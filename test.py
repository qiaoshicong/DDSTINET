import os
import torch
import numpy as np
import cv2
from tqdm import tqdm
from PIL import Image
import matplotlib.pyplot as plt
import torchvision.transforms as transforms

from networks.without_gcn import UNet
# from GT.GT.models.Trans_model import U_Net
# from VesselSegmentation.model.CTGNetv3 import CTGNet
# from model.unetedgewt1 import UNet
# from model.cfa import Model

from dataset import seg_dataset
from torch.utils.data import DataLoader
from metric import get_metrics
from metric_utils.dice_cofficient_loss import dice_coeff, dice_coeff_mask
from metric_utils.cldice import soft_cldice


def Mytest(
        base_path,
        name,
        image_size,
        ckpt,
        seed,
        save_vis
):
    test_dataset = seg_dataset(base_path=base_path, name=name, mode='test', transform=None, image_size=image_size)
    test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    model = UNet().cuda(0)
    # model = CTGNet()
    # model = U_Net(1, 1).cuda(0)
    # model = Model(1, 1).cuda(0)
    # print("Model state dict keys:", model.state_dict().keys())

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    path = f'best_SPEG_seed2024.pth'
    # path = f'model_best.pth'
    print(path)
    model.load_state_dict(torch.load(os.path.join(ckpt, path)))
    model.to(device)
    loaded_state_dict = torch.load(os.path.join(ckpt, path))

    # 删除形状不匹配的键
    if 'gcn4.para' in loaded_state_dict and loaded_state_dict['gcn4.para'].shape != model.gcn4.para.shape:
        del loaded_state_dict['gcn4.para']

    # 加载权重
    model.load_state_dict(loaded_state_dict, strict=False)
    model.load_state_dict(torch.load(os.path.join(ckpt, path)), strict=False)
    print("Loaded state dict keys:", loaded_state_dict.keys())

    f1_list = []
    sen_list = []
    sp_list = []
    iou_list = []
    mcc_list = []
    pr_list = []
    acc_list = []
    dice_c = []
    dice_t = []
    cl_dice = soft_cldice()

    loop = tqdm(enumerate(test_dataloader), total=len(test_dataloader), ncols=160)
    model.eval()
    for step, batch in loop:
        img = batch['img'].cuda(0)
        label = batch['label'].cuda(0)
        # img = torch.squeeze(img, 1)
        _, _, p0 = model(img)
        # p0 = model(img)
        with torch.no_grad():
            label = torch.unsqueeze(label, 0)
            output = torch.sigmoid(p0)
            output[output >= 0.5] = 1
            output[output < 0.5] = 0
            output = output.cpu()
            label = label.cpu()
            dice = dice_coeff(output, label)
            dice_c.append(dice)
            dice_topo = 1. - cl_dice(output, label.float())
            dice_t.append(dice_topo)

            pred = p0[0, 0]
            label = label[0, 0]
            metric = get_metrics(pred, label)

            f1_list.append(metric["F1"])
            sen_list.append(metric["Sen"])
            sp_list.append(metric["Sp"])
            iou_list.append(metric["IOU"])
            mcc_list.append(metric["MCC"])
            pr_list.append(metric["Pre"])
            acc_list.append(metric["ACC"])

            if save_vis:
                # === 处理 pred ===
                pred = torch.sigmoid(pred).cpu().detach().numpy()  # (1, 512, 512) 或 (512, 512)
                pred = np.squeeze(pred)  # 确保是 (512, 512)
                pred_bin = np.where(pred >= 0.5, 1, 0) * 255
                pred_bin = pred_bin.astype(np.uint8)  # (512, 512)

                # === 生成heatmap图 ===
                # 1. 归一化 pred 到 [0, 1]（如果尚未归一化）
                pred_normalized = (pred - pred.min()) / (pred.max() - pred.min())
                # 2. 应用颜色映射（使用 OpenCV 的 applyColorMap）
                heatmap = cv2.applyColorMap((pred_normalized * 255).astype(np.uint8), cv2.COLORMAP_JET)
                # 3. 叠加到原图（如果需要）
                # img_for_heatmap = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)  # 如果 img 是 RGB

                # === 保存 heatmap ===
                heatmap_file = os.path.join('output/XCAD/without_gcn_heatmap', str(seed))
                os.makedirs(heatmap_file, exist_ok=True)
                cv2.imwrite(f"{heatmap_file}/{step}_heatmap.png", heatmap)



    print("Sen:%.4f" % np.mean(sen_list))
    print("Sp:%.4f" % np.mean(sp_list))
    print("F1:%.4f" % np.mean(f1_list))
    print("IOU:%.4f" % np.mean(iou_list))
    print("MCC:%.4f" % np.mean(mcc_list))
    print("pr:%.4f" % np.mean(pr_list))
    print("ACC:%.4f" % np.mean(acc_list))
    print("dice:%.4f" % np.mean(dice_c))
    print("dice_topo:%.4f" % np.mean(dice_t))

    results_dir = './output/XCAD/FREE'
    if not os.path.exists(results_dir):  # 如果目录不存在，创建目录
        os.makedirs(results_dir)
    results_file = os.path.join(results_dir, f'{seed}.txt')
    if not os.path.exists(results_file):
        with open(results_file, 'w') as file:
            file.write('')  # 创建一个空文件

    with open(results_file, "a") as f:
        train_info = f"sensitivity: {np.mean(sen_list):.4f}\n" \
                     f"F1-score: {np.mean(f1_list):.4f}\n" \
                     f"IoU: {np.mean(iou_list):.4f}\n" \
                     f"MCC: {np.mean(mcc_list):.4f}\n" \
                     f"specificity:{np.mean(sp_list):.4f}\n" \
                     f"precision: {np.mean(pr_list):.4F}\n" \
                     f"accuracy: {np.mean(acc_list):.4f}\n" \
                     f"dice: {np.mean(dice_c):.4f}\n" \
                     f"dice_topo: {np.mean(dice_t):.4f}\n"
        f.write(train_info + "\n")


if __name__ == '__main__':
    seed = 2024
    base_path = './dataset'
    dataset_name = 'XCAD'  # ['DCA1', 'XCAD', 'CHUAC', 'DP-A']
    image_size = 512  # 'DCA1': 300, else: 512
    save_vis = True

    print('*' * 20)
    print(seed)
    ckpt = f'./checkpoint/XCAD/FREE2_gcn_lr0.04_400_2024'
    # ckpt = f'./1/dca1/GT_lr0.003_200'
    Mytest(base_path, dataset_name, image_size, ckpt=ckpt, seed=seed, save_vis=save_vis)