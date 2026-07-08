import argparse
import math
import os
import time

import torch
from torch import optim
from torchsummary import summary
from tqdm import tqdm

import auto_config
import constants
import export_xanylabeling
import model.detector
import prepare_data
import pytorch2onnx
import utils.datasets
import utils.loss
import utils.utils


def resolve(rel_path):
    """Resolve a constants.py path relative to this file's directory."""
    return os.path.abspath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), rel_path)
    )


if __name__ == "__main__":
    # Specify the training configuration file
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to an existing *.data file. If omitted, one is generated "
        "automatically from data/data.yaml + data/{train,valid,test} and "
        "the settings recommended by the configuration wizard.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Auto-accept every recommended value without prompting (non-interactive runs).",
    )
    opt = parser.parse_args()

    if opt.data:
        cfg = utils.utils.load_datafile(opt.data)
        class_names = None
        anchors_flat = cfg["anchors"]
    else:
        overrides = auto_config.run_wizard(constants, auto_yes=opt.yes)
        for key, value in overrides.items():
            setattr(constants, key, value)
        auto_config.sync_constants_file(constants.__file__, overrides)
        result = prepare_data.prepare(constants)
        cfg = utils.utils.load_datafile(result.coco_data_path)
        class_names = result.classes
        anchors_flat = result.anchors

    print("Training configuration:")
    print(cfg)

    # Load the dataset
    train_dataset = utils.datasets.TensorDataset(
        cfg["train"], cfg["width"], cfg["height"], imgaug=True
    )
    val_dataset = utils.datasets.TensorDataset(
        cfg["val"], cfg["width"], cfg["height"], imgaug=False
    )

    batch_size = int(cfg["batch_size"] / cfg["subdivisions"])
    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])
    # Training set
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=utils.datasets.collate_fn,
        num_workers=nw,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
    )
    # Validation set
    val_dataloader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=utils.datasets.collate_fn,
        num_workers=nw,
        pin_memory=True,
        drop_last=False,
        persistent_workers=True,
    )

    if len(train_dataloader) == 0:
        raise RuntimeError(
            f"train_dataloader has 0 batches ({len(train_dataset)} training images, "
            f"batch_size={batch_size}, drop_last=True). Lower BATCH_SIZE in constants.py "
            "so it's <= the number of training images."
        )

    # Select the backend device (CUDA, MPS, or CPU)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Determine whether to load a pretrained model
    load_param = False
    premodel_path = cfg["pre_weights"]
    if premodel_path != None and os.path.exists(premodel_path):
        load_param = True

    # Initialize the model architecture
    net = model.detector.Detector(cfg["classes"], cfg["anchor_num"], load_param).to(
        device
    )
    num_params = sum(p.numel() for p in net.parameters())
    if device.type in ("cpu", "cuda"):
        summary(net, input_size=(3, cfg["height"], cfg["width"]), device=device.type)
    else:
        print(
            f"Model parameters: {num_params:,} "
            f"(torchsummary doesn't support the '{device.type}' backend, skipping detailed summary)"
        )

    # Load pretrained model parameters
    if load_param == True:
        net.load_state_dict(
            torch.load(premodel_path, map_location=device), strict=False
        )
        print("Load finefune model param: %s" % premodel_path)
    else:
        print("Initialize weights: model/backbone/backbone.pth")

    # Build the SGD optimizer
    optimizer = optim.SGD(
        params=net.parameters(),
        lr=cfg["learning_rate"],
        momentum=0.949,
        weight_decay=0.0005,
    )

    # Learning rate decay strategy
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=cfg["steps"], gamma=0.1
    )

    print("Starting training for %g epochs..." % cfg["epochs"])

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
            # Preprocess the data
            imgs = imgs.to(device).float() / 255.0
            targets = targets.to(device)

            # Run model inference
            preds = net(imgs)
            # Compute the loss
            iou_loss, obj_loss, cls_loss, total_loss = utils.loss.compute_loss(
                preds, targets, cfg, device
            )

            # Backpropagate to compute gradients
            total_loss.backward()

            # Learning rate warmup
            for g in optimizer.param_groups:
                warmup_num = 5 * len(train_dataloader)
                if batch_num <= warmup_num:
                    scale = math.pow(batch_num / warmup_num, 4)
                    g["lr"] = cfg["learning_rate"] * scale

                lr = g["lr"]

            # Update the model parameters
            if batch_num % cfg["subdivisions"] == 0:
                optimizer.step()
                optimizer.zero_grad()

            # Print training information
            info = "Epoch:%d LR:%f CIou:%f Obj:%f Cls:%f Total:%f" % (
                epoch,
                lr,
                iou_loss,
                obj_loss,
                cls_loss,
                total_loss,
            )
            pbar.set_description(info)

            batch_num += 1

        # Save the model: run every EVAL_INTERVAL epochs, and always on the final epoch so a
        # checkpoint is guaranteed to exist for the auto ONNX export below.
        is_last_epoch = epoch == cfg["epochs"] - 1
        if (epoch % constants.EVAL_INTERVAL == 0 and epoch > 0) or is_last_epoch:
            net.eval()
            # Evaluate the model
            print("Computing mAP...")
            ap_metrics = utils.utils.evaluation(val_dataloader, cfg, net, device)
            AP = ap_metrics[2] if ap_metrics is not None else 0.0

            print("Computing precision and recall...")
            pr_metrics = utils.utils.evaluation(val_dataloader, cfg, net, device, 0.3)
            if pr_metrics is not None:
                precision, recall, _, f1 = pr_metrics
                print(
                    "Precision:%f Recall:%f AP:%f F1:%f" % (precision, recall, AP, f1)
                )
            else:
                print("No detections over validation set yet (AP:%f)" % AP)

            torch.save(net.state_dict(), last_ckpt_path)
            print("Saved checkpoint: %s" % last_ckpt_path)
            if AP > best_ap:
                best_ap = AP
                torch.save(net.state_dict(), best_ckpt_path)
                print("New best AP %f -> %s" % (best_ap, best_ckpt_path))

        # Adjust the learning rate
        scheduler.step()

    # ---- Auto export: pth -> onnx -> X-AnyLabeling custom model config ----
    final_ckpt = best_ckpt_path if os.path.isfile(best_ckpt_path) else last_ckpt_path
    print("Training done. Exporting %s for X-AnyLabeling..." % final_ckpt)

    # Reload the checkpoint being exported (may differ from the in-memory
    # last-epoch weights) so the threshold sweep matches what's actually exported.
    net.load_state_dict(torch.load(final_ckpt, map_location=device))
    net.eval()
    tuned_conf, tuned_iou, val_metrics = auto_config.tune_thresholds(
        val_dataloader, cfg, net, device, auto_yes=opt.yes,
        initial_conf=constants.CONF_THRESHOLD, initial_iou=constants.IOU_THRESHOLD,
    )
    conf_threshold = tuned_conf if tuned_conf is not None else constants.CONF_THRESHOLD
    iou_threshold = tuned_iou if tuned_iou is not None else constants.IOU_THRESHOLD
    auto_config.sync_constants_file(
        constants.__file__,
        {"CONF_THRESHOLD": conf_threshold, "IOU_THRESHOLD": iou_threshold},
    )

    if not opt.data:
        # Persist the tuned thresholds into coco.data so test.py picks them up automatically.
        prepare_data.write_coco_data(
            result.coco_data_path,
            model_name=cfg["model_name"],
            epochs=cfg["epochs"],
            steps=cfg["steps"],
            batch_size=cfg["batch_size"],
            subdivisions=cfg["subdivisions"],
            learning_rate=cfg["learning_rate"],
            pre_weights=cfg["pre_weights"],
            classes=cfg["classes"],
            width=cfg["width"],
            height=cfg["height"],
            anchor_num=cfg["anchor_num"],
            anchors=cfg["anchors"],
            train_list_path=cfg["train"],
            val_list_path=cfg["val"],
            names_path=cfg["names"],
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )
        print("Updated %s with tuned CONF_THRESHOLD/IOU_THRESHOLD" % result.coco_data_path)

    onnx_path = resolve(constants.ONNX_OUTPUT_PATH)
    os.makedirs(os.path.dirname(onnx_path), exist_ok=True)
    pytorch2onnx.export_to_onnx(cfg, final_ckpt, onnx_path, device=torch.device("cpu"))
    print("ONNX exported to %s" % onnx_path)

    if class_names is None:
        class_names = [
            line.strip()
            for line in open(cfg["names"], encoding="utf-8")
            if line.strip()
        ]

    xanylabeling_path = resolve(constants.XANYLABELING_CONFIG_PATH)
    os.makedirs(os.path.dirname(xanylabeling_path), exist_ok=True)
    export_xanylabeling.write_xanylabeling_config(
        xanylabeling_path,
        classes=class_names,
        anchors=anchors_flat,
        anchor_num=cfg["anchor_num"],
        model_path=onnx_path,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
    )
    print("X-AnyLabeling config written to %s" % xanylabeling_path)

    # ---- Final evaluation on the held-out test set, for a clear picture of the trained model ----
    test_list_path = resolve(constants.TEST_LIST_PATH)
    test_metrics = None
    num_test_images = 0
    eval_dataloader_for_speed = val_dataloader
    if os.path.isfile(test_list_path) and os.path.getsize(test_list_path) > 0:
        test_dataset = utils.datasets.TensorDataset(
            test_list_path, cfg["width"], cfg["height"], imgaug=False
        )
        num_test_images = len(test_dataset)
        test_dataloader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=utils.datasets.collate_fn,
            num_workers=nw,
            pin_memory=True,
            drop_last=False,
        )
        print("\nEvaluating on the held-out test set (%d images)..." % num_test_images)
        test_metrics = utils.utils.evaluation(
            test_dataloader, cfg, net, device, conf_thres=conf_threshold, nms_thresh=iou_threshold
        )
        eval_dataloader_for_speed = test_dataloader
    else:
        print("\nNo test set found at %s -- skipping final test evaluation." % test_list_path)

    # Rough inference speed: average forward-pass time per image over a handful of batches.
    speed_ms = None
    times = []
    with torch.no_grad():
        for imgs, _ in eval_dataloader_for_speed:
            imgs = imgs.to(device).float() / 255.0
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            net(imgs)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - start) / imgs.shape[0])
            if len(times) >= 10:
                break
    if times:
        speed_ms = (sum(times) / len(times)) * 1000.0

    print("\n" + "=" * 60)
    print("FINAL MODEL REPORT")
    print("=" * 60)
    print(f"Model:              {cfg['model_name']}")
    print(f"Classes ({cfg['classes']}):        {', '.join(class_names)}")
    print(f"Input size:         {cfg['width']}x{cfg['height']}")
    print(f"Parameters:         {num_params:,}")
    print(f"Epochs trained:     {cfg['epochs']}")
    print(f"Checkpoint used:    {final_ckpt}")
    print(f"Thresholds:         conf={conf_threshold}  iou={iou_threshold}")
    if speed_ms is not None:
        print(f"Inference speed:    {speed_ms:.2f} ms/image ({device.type})")
    if val_metrics is not None:
        vp, vr, vap, vf1 = val_metrics
        print(f"Validation set:     P={vp:.3f} R={vr:.3f} AP={vap:.3f} F1={vf1:.3f}")
    if test_metrics is not None:
        tp, tr, tap, tf1 = test_metrics
        print(f"Test set ({num_test_images} imgs):  P={tp:.3f} R={tr:.3f} AP={tap:.3f} F1={tf1:.3f}")
    else:
        print("Test set:           not evaluated (no data/test found, or no detections)")
    print(f"ONNX exported:      {onnx_path}")
    print(f"X-AnyLabeling cfg:  {xanylabeling_path}")
    print("=" * 60)
