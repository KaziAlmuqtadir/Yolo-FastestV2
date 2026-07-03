import os
import math
import argparse

import torch
from torch import optim
from tqdm import tqdm

from torchsummary import summary

import utils.loss
import utils.utils
import utils.datasets
import model.detector
import constants
import prepare_data
import pytorch2onnx
import export_xanylabeling


def resolve(rel_path):
    """Resolve a constants.py path relative to this file's directory."""
    return os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), rel_path))


if __name__ == '__main__':
    # 指定训练配置文件
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default=None,
                        help='Path to an existing *.data file. If omitted, one is generated '
                             'automatically from data/data.yaml + data/{train,valid,test} and '
                             'the settings in constants.py.')
    opt = parser.parse_args()

    if opt.data:
        cfg = utils.utils.load_datafile(opt.data)
        class_names = None
        anchors_flat = cfg["anchors"]
    else:
        result = prepare_data.prepare(constants)
        cfg = utils.utils.load_datafile(result.coco_data_path)
        class_names = result.classes
        anchors_flat = result.anchors

    print("训练配置:")
    print(cfg)

    # 数据集加载
    train_dataset = utils.datasets.TensorDataset(cfg["train"], cfg["width"], cfg["height"], imgaug = True)
    val_dataset = utils.datasets.TensorDataset(cfg["val"], cfg["width"], cfg["height"], imgaug = False)

    batch_size = int(cfg["batch_size"] / cfg["subdivisions"])
    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])
    # 训练集
    train_dataloader = torch.utils.data.DataLoader(train_dataset,
                                                   batch_size=batch_size,
                                                   shuffle=True,
                                                   collate_fn=utils.datasets.collate_fn,
                                                   num_workers=nw,
                                                   pin_memory=True,
                                                   drop_last=True,
                                                   persistent_workers=True
                                                   )
    #验证集
    val_dataloader = torch.utils.data.DataLoader(val_dataset,
                                                 batch_size=batch_size,
                                                 shuffle=False,
                                                 collate_fn=utils.datasets.collate_fn,
                                                 num_workers=nw,
                                                 pin_memory=True,
                                                 drop_last=False,
                                                 persistent_workers=True
                                                 )

    if len(train_dataloader) == 0:
        raise RuntimeError(
            f"train_dataloader has 0 batches ({len(train_dataset)} training images, "
            f"batch_size={batch_size}, drop_last=True). Lower BATCH_SIZE in constants.py "
            "so it's <= the number of training images."
        )

    # 指定后端设备CUDA&MPS&CPU
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # 判断是否加载预训练模型
    load_param = False
    premodel_path = cfg["pre_weights"]
    if premodel_path != None and os.path.exists(premodel_path):
        load_param = True

    # 初始化模型结构
    net = model.detector.Detector(cfg["classes"], cfg["anchor_num"], load_param).to(device)
    if device.type in ("cpu", "cuda"):
        summary(net, input_size=(3, cfg["height"], cfg["width"]), device=device.type)
    else:
        num_params = sum(p.numel() for p in net.parameters())
        print(f"Model parameters: {num_params:,} "
              f"(torchsummary doesn't support the '{device.type}' backend, skipping detailed summary)")

    # 加载预训练模型参数
    if load_param == True:
        net.load_state_dict(torch.load(premodel_path, map_location=device), strict = False)
        print("Load finefune model param: %s" % premodel_path)
    else:
        print("Initialize weights: model/backbone/backbone.pth")

    # 构建SGD优化器
    optimizer = optim.SGD(params=net.parameters(),
                          lr=cfg["learning_rate"],
                          momentum=0.949,
                          weight_decay=0.0005,
                          )

    # 学习率衰减策略
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer,
                                               milestones=cfg["steps"],
                                               gamma=0.1)

    print('Starting training for %g epochs...' % cfg["epochs"])

    weights_dir = resolve(constants.WEIGHTS_DIR)
    os.makedirs(weights_dir, exist_ok=True)
    last_ckpt_path = os.path.join(weights_dir, "%s-last.pth" % cfg["model_name"])
    best_ckpt_path = os.path.join(weights_dir, "%s-best.pth" % cfg["model_name"])
    best_ap = -1.0

    batch_num = 0
    for epoch in range(cfg["epochs"]):
        net.train()
        pbar = tqdm(train_dataloader)

        for imgs, targets in pbar:
            # 数据预处理
            imgs = imgs.to(device).float() / 255.0
            targets = targets.to(device)

            # 模型推理
            preds = net(imgs)
            # loss计算
            iou_loss, obj_loss, cls_loss, total_loss = utils.loss.compute_loss(preds, targets, cfg, device)

            # 反向传播求解梯度
            total_loss.backward()

            #学习率预热
            for g in optimizer.param_groups:
                warmup_num =  5 * len(train_dataloader)
                if batch_num <= warmup_num:
                    scale = math.pow(batch_num/warmup_num, 4)
                    g['lr'] = cfg["learning_rate"] * scale

                lr = g["lr"]

            # 更新模型参数
            if batch_num % cfg["subdivisions"] == 0:
                optimizer.step()
                optimizer.zero_grad()

            # 打印相关信息
            info = "Epoch:%d LR:%f CIou:%f Obj:%f Cls:%f Total:%f" % (
                    epoch, lr, iou_loss, obj_loss, cls_loss, total_loss)
            pbar.set_description(info)

            batch_num += 1

        # 模型保存: run every EVAL_INTERVAL epochs, and always on the final epoch so a
        # checkpoint is guaranteed to exist for the auto ONNX export below.
        is_last_epoch = epoch == cfg["epochs"] - 1
        if (epoch % constants.EVAL_INTERVAL == 0 and epoch > 0) or is_last_epoch:
            net.eval()
            #模型评估
            print("computer mAP...")
            ap_metrics = utils.utils.evaluation(val_dataloader, cfg, net, device)
            AP = ap_metrics[2] if ap_metrics is not None else 0.0

            print("computer PR...")
            pr_metrics = utils.utils.evaluation(val_dataloader, cfg, net, device, 0.3)
            if pr_metrics is not None:
                precision, recall, _, f1 = pr_metrics
                print("Precision:%f Recall:%f AP:%f F1:%f" % (precision, recall, AP, f1))
            else:
                print("No detections over validation set yet (AP:%f)" % AP)

            torch.save(net.state_dict(), last_ckpt_path)
            print("Saved checkpoint: %s" % last_ckpt_path)
            if AP > best_ap:
                best_ap = AP
                torch.save(net.state_dict(), best_ckpt_path)
                print("New best AP %f -> %s" % (best_ap, best_ckpt_path))

        # 学习率调整
        scheduler.step()

    # ---- Auto export: pth -> onnx -> X-AnyLabeling custom model config ----
    final_ckpt = best_ckpt_path if os.path.isfile(best_ckpt_path) else last_ckpt_path
    print("Training done. Exporting %s for X-AnyLabeling..." % final_ckpt)

    onnx_path = resolve(constants.ONNX_OUTPUT_PATH)
    os.makedirs(os.path.dirname(onnx_path), exist_ok=True)
    pytorch2onnx.export_to_onnx(cfg, final_ckpt, onnx_path, device=torch.device("cpu"))
    print("ONNX exported to %s" % onnx_path)

    if class_names is None:
        class_names = [line.strip() for line in open(cfg["names"], encoding="utf-8") if line.strip()]

    xanylabeling_path = resolve(constants.XANYLABELING_CONFIG_PATH)
    os.makedirs(os.path.dirname(xanylabeling_path), exist_ok=True)
    export_xanylabeling.write_xanylabeling_config(
        xanylabeling_path,
        classes=class_names,
        anchors=anchors_flat,
        anchor_num=cfg["anchor_num"],
        model_path=onnx_path,
        conf_threshold=constants.CONF_THRESHOLD,
        iou_threshold=constants.IOU_THRESHOLD,
    )
    print("X-AnyLabeling config written to %s" % xanylabeling_path)
