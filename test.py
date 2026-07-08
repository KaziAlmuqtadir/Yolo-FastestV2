import argparse
import os
import time

import cv2
import torch

import constants
import model.detector
import utils.utils

if __name__ == "__main__":
    ROOT = os.path.dirname(os.path.abspath(__file__))
    DEFAULT_DATA = os.path.join(ROOT, "data", "coco.data")
    PRETRAINED_WEIGHTS = os.path.join(ROOT, "modelzoo", "coco2017-0.241078ap-model.pth")
    DEFAULT_IMAGE = os.path.join(ROOT, "img", "FPR-4260007_patch_c1_r4_x384_y1491.png")

    def resolve_path(path, default_path):
        if path and os.path.isabs(path):
            return path
        if path and os.path.exists(os.path.join(ROOT, path)):
            return os.path.join(ROOT, path)
        return default_path

    def latest_trained_weights(model_name):
        """Prefer the checkpoint train.py just produced for this model over the
        stock pretrained weights, so test.py always exercises the freshly
        trained model without the caller having to pass --weights."""
        weights_dir = os.path.join(ROOT, constants.WEIGHTS_DIR)
        best = os.path.join(weights_dir, "%s-best.pth" % model_name)
        last = os.path.join(weights_dir, "%s-last.pth" % model_name)
        if os.path.exists(best):
            return best
        if os.path.exists(last):
            return last
        return PRETRAINED_WEIGHTS

    # Specify the training configuration file
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=str,
        default=DEFAULT_DATA,
        help="Specify training profile *.data",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="The path of the .pth model to be transformed. Defaults to the "
        "most recently trained checkpoint (weights/<model_name>-best.pth, "
        "falling back to -last.pth), or the stock pretrained model if "
        "neither exists.",
    )
    parser.add_argument(
        "--img",
        type=str,
        default=DEFAULT_IMAGE,
        help="The path of test image",
    )

    opt = parser.parse_args()
    opt.data = resolve_path(opt.data, DEFAULT_DATA)
    opt.img = resolve_path(opt.img, DEFAULT_IMAGE)

    cfg = utils.utils.load_datafile(opt.data)

    if opt.weights:
        opt.weights = resolve_path(opt.weights, PRETRAINED_WEIGHTS)
    else:
        opt.weights = latest_trained_weights(cfg["model_name"])

    assert os.path.exists(opt.weights), "Please provide a valid model path"
    assert os.path.exists(opt.img), "Please provide a valid test image path"
    print("Using weights: %s" % opt.weights)

    # Load the model
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    model = model.detector.Detector(cfg["classes"], cfg["anchor_num"], True).to(device)
    model.load_state_dict(torch.load(opt.weights, map_location=device))

    # sets the module in eval node
    model.eval()

    # Preprocess the data
    ori_img = cv2.imread(opt.img)
    res_img = cv2.resize(
        ori_img, (cfg["width"], cfg["height"]), interpolation=cv2.INTER_LINEAR
    )
    img = res_img.reshape(1, cfg["height"], cfg["width"], 3)
    img = torch.from_numpy(img.transpose(0, 3, 1, 2))
    img = img.to(device).float() / 255.0

    # Run model inference
    start = time.perf_counter()
    preds = model(img)
    end = time.perf_counter()
    time = (end - start) * 1000.0
    print("forward time:%fms" % time)

    # Post-process the feature maps. Prefer the thresholds tuned by train.py's
    # post-training sweep (stored in coco.data); fall back to constants.py
    # for older *.data files that predate that sweep.
    conf_thres = cfg["conf_threshold"] if cfg["conf_threshold"] is not None else constants.CONF_THRESHOLD
    iou_thres = cfg["iou_threshold"] if cfg["iou_threshold"] is not None else constants.IOU_THRESHOLD
    output = utils.utils.handel_preds(preds, cfg, device)
    output_boxes = utils.utils.non_max_suppression(
        output, conf_thres=conf_thres, iou_thres=iou_thres
    )

    # Load the label names
    LABEL_NAMES = []
    with open(cfg["names"], "r") as f:
        for line in f.readlines():
            LABEL_NAMES.append(line.strip())

    h, w, _ = ori_img.shape
    scale_h, scale_w = h / cfg["height"], w / cfg["width"]

    # Draw the predicted boxes
    for box in output_boxes[0]:
        box = box.tolist()

        obj_score = box[4]
        category = LABEL_NAMES[int(box[5])]

        x1, y1 = int(box[0] * scale_w), int(box[1] * scale_h)
        x2, y2 = int(box[2] * scale_w), int(box[3] * scale_h)

        cv2.rectangle(ori_img, (x1, y1), (x2, y2), (255, 255, 0), 2)
        cv2.putText(ori_img, "%.2f" % obj_score, (x1, y1 - 5), 0, 0.7, (0, 255, 0), 2)
        cv2.putText(ori_img, category, (x1, y1 - 25), 0, 0.7, (0, 255, 0), 2)

    cv2.imwrite("test_result.png", ori_img)
