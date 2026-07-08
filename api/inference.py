"""
Model loading + tiled inference shared by api/app.py.

Loads directly from coco.data + weights/<model_name>-best.pth (same source
test.py uses), not the exported ONNX -- an ONNX export can go stale (e.g. a
leftover file from a run at a different input resolution) if it isn't
regenerated on every train.py run, whereas the checkpoint + coco.data pair
always reflects the last real training run.
"""

import os

import cv2
import torch
import torchvision

import constants
import model.detector
import utils.utils

from .clip_to_512 import slice_image_array

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Physical area covered by one tile at the resolution the training patches
# were cut at (512x512 -> 29243.74 sq micrometers, from the microscope's
# pixel/micrometer calibration). Scaled proportionally if the model is ever
# retrained at a different input resolution.
REFERENCE_TILE_PX = 512 * 512
REFERENCE_TILE_AREA_SQ_UM = 29243.74


def _resolve(rel_path):
    return os.path.abspath(os.path.join(ROOT, rel_path))


def _latest_weights(model_name):
    weights_dir = _resolve(constants.WEIGHTS_DIR)
    best = os.path.join(weights_dir, "%s-best.pth" % model_name)
    last = os.path.join(weights_dir, "%s-last.pth" % model_name)
    if os.path.exists(best):
        return best
    if os.path.exists(last):
        return last
    raise FileNotFoundError(
        f"No trained weights found in {weights_dir} "
        f"(expected {model_name}-best.pth or {model_name}-last.pth)"
    )


class LoadedModel:
    def __init__(self, cfg, net, device, class_names, weights_path, tile_area_sq_um):
        self.cfg = cfg
        self.net = net
        self.device = device
        self.class_names = class_names
        self.weights_path = weights_path
        self.tile_area_sq_um = tile_area_sq_um


def load_model(data_path=None, weights_path=None):
    data_path = _resolve(data_path or constants.COCO_DATA_PATH)
    cfg = utils.utils.load_datafile(data_path)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    weights_path = weights_path or _latest_weights(cfg["model_name"])
    net = model.detector.Detector(cfg["classes"], cfg["anchor_num"], True).to(device)
    net.load_state_dict(torch.load(weights_path, map_location=device))
    net.eval()

    with open(cfg["names"], "r", encoding="utf-8") as f:
        class_names = [line.strip() for line in f if line.strip()]

    tile_px = cfg["width"] * cfg["height"]
    tile_area_sq_um = REFERENCE_TILE_AREA_SQ_UM * (tile_px / REFERENCE_TILE_PX)

    return LoadedModel(cfg, net, device, class_names, weights_path, tile_area_sq_um)


def predict_tile(loaded, tile_bgr, conf_thres=None, iou_thres=None):
    """Run the detector on a single tile already sized to cfg width/height.

    Returns a list of detections in the tile's own local pixel coordinates:
    {class_id, class_name, confidence, box: [x1, y1, x2, y2]}.
    """
    cfg, net, device = loaded.cfg, loaded.net, loaded.device
    conf_thres = cfg["conf_threshold"] if conf_thres is None else conf_thres
    iou_thres = cfg["iou_threshold"] if iou_thres is None else iou_thres

    img = (
        torch.from_numpy(
            tile_bgr.reshape(1, cfg["height"], cfg["width"], 3).transpose(0, 3, 1, 2)
        )
        .to(device)
        .float()
        / 255.0
    )

    with torch.no_grad():
        preds = net(img)

    output = utils.utils.handel_preds(preds, cfg, device)
    output_boxes = utils.utils.non_max_suppression(
        output, conf_thres=conf_thres, iou_thres=iou_thres
    )[0]

    detections = []
    for box in output_boxes.tolist():
        x1, y1, x2, y2, conf, cls_id = box
        cls_id = int(cls_id)
        detections.append(
            {
                "class_id": cls_id,
                "class_name": loaded.class_names[cls_id],
                "confidence": round(float(conf), 4),
                "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            }
        )
    return detections


def _translate_to_global(chunks, scale=(1.0, 1.0)):
    """Translate every chunk's local detections into original-image coordinates."""
    sx, sy = scale
    out = []
    for chunk in chunks:
        ox, oy = chunk["offset"]["x"], chunk["offset"]["y"]
        for det in chunk["detections"]:
            x1, y1, x2, y2 = det["box"]
            out.append(
                {
                    **det,
                    "box": [
                        round((x1 + ox) * sx, 1),
                        round((y1 + oy) * sy, 1),
                        round((x2 + ox) * sx, 1),
                        round((y2 + oy) * sy, 1),
                    ],
                }
            )
    return out


def _deduplicate_across_tiles(global_detections, iou_thres):
    """Per-class NMS across every tile's detections, now in shared image
    coordinates, so an object sitting in the overlap band between two
    adjacent tiles -- and therefore detected independently by both -- is
    only counted once."""
    if len(global_detections) <= 1:
        return global_detections

    max_wh = 4096.0
    boxes = torch.tensor([d["box"] for d in global_detections], dtype=torch.float32)
    scores = torch.tensor([d["confidence"] for d in global_detections], dtype=torch.float32)
    classes = torch.tensor([d["class_id"] for d in global_detections], dtype=torch.float32)

    offset_boxes = boxes + classes.unsqueeze(1) * max_wh
    keep = torchvision.ops.nms(offset_boxes, scores, iou_thres).tolist()
    return [global_detections[i] for i in keep]


def run_inference(loaded, image_bgr, overlap=102, conf_thres=None, iou_thres=None, tile=True):
    """Run detection on `image_bgr` and return a per-chunk + aggregate report.

    tile=True (default): split the image into cfg-sized chunks (with ~20%%
    overlap, matching how the training patches were cut) and score each
    independently. An object sitting in the overlap band between two
    adjacent tiles would otherwise be detected -- and counted -- twice, so
    all tiles' detections are translated into shared image coordinates and
    passed through a global per-class NMS pass before the totals below are
    computed; class_totals/average_per_chunk therefore reflect unique
    objects, not raw per-tile detection counts.

    tile=False: skip chunking entirely and resize the whole upload down (or
    up) to the model's input size for a single inference pass -- no
    averaging, `num_chunks` is always 1. Use this when the upload is already
    a single patch-sized image rather than a large scan.
    """
    cfg = loaded.cfg
    tile_w, tile_h = cfg["width"], cfg["height"]
    orig_h, orig_w = image_bgr.shape[:2]

    if tile:
        tiles, pad_bottom, pad_right = slice_image_array(
            image_bgr, tile_width=tile_w, tile_height=tile_h, overlap=overlap
        )
        padded = bool(pad_bottom or pad_right)
        scale = (1.0, 1.0)
    else:
        resized = cv2.resize(image_bgr, (tile_w, tile_h), interpolation=cv2.INTER_LINEAR)
        tiles = [(0, 0, resized)]
        padded = False
        scale = (orig_w / tile_w, orig_h / tile_h)

    chunks = []
    for x, y, tile_bgr in tiles:
        detections = predict_tile(loaded, tile_bgr, conf_thres=conf_thres, iou_thres=iou_thres)
        counts = {name: 0 for name in loaded.class_names}
        for det in detections:
            counts[det["class_name"]] += 1
        chunks.append({"offset": {"x": x, "y": y}, "counts": counts, "detections": detections})

    iou_for_dedup = cfg["iou_threshold"] if iou_thres is None else iou_thres
    global_detections = _translate_to_global(chunks, scale=scale)
    if tile and len(chunks) > 1:
        global_detections = _deduplicate_across_tiles(global_detections, iou_for_dedup)

    class_totals = {name: 0 for name in loaded.class_names}
    for det in global_detections:
        class_totals[det["class_name"]] += 1

    num_chunks = len(chunks)
    average_per_chunk = {
        name: round(total / num_chunks, 3) for name, total in class_totals.items()
    }
    density_per_sq_um = {
        name: round(avg / loaded.tile_area_sq_um, 6) for name, avg in average_per_chunk.items()
    }

    if tile:
        note = (
            "Tiled mode: overlapping tiles are deduplicated via a global per-class "
            "NMS pass, so class_totals/average_per_chunk reflect unique objects "
            "across the whole image, not raw per-tile detection counts."
        )
    else:
        note = (
            "Whole-image mode: the upload was resized to the model's input size "
            "and scored in a single pass -- no chunking, no averaging."
        )

    return {
        "mode": "tiled" if tile else "whole_image",
        "image_size": {"width": int(orig_w), "height": int(orig_h)},
        "padded": padded,
        "tile_size": {"width": tile_w, "height": tile_h},
        "tile_area_sq_um": round(loaded.tile_area_sq_um, 2),
        "num_chunks": num_chunks,
        "thresholds": {
            "conf": cfg["conf_threshold"] if conf_thres is None else conf_thres,
            "iou": cfg["iou_threshold"] if iou_thres is None else iou_thres,
        },
        "class_totals": class_totals,
        "average_per_chunk": average_per_chunk,
        "density_per_sq_um": density_per_sq_um,
        "note": note,
        "chunks": chunks,
        "global_detections": global_detections,
    }


def draw_detections(image_bgr, detections, offset=(0, 0)):
    """Draw boxes/labels for one tile's detections onto `image_bgr` in place, offset by (x, y)."""
    ox, oy = offset
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        x1, y1, x2, y2 = int(x1 + ox), int(y1 + oy), int(x2 + ox), int(y2 + oy)
        cv2.rectangle(image_bgr, (x1, y1), (x2, y2), (255, 255, 0), 2)
        label = f"{det['class_name']} {det['confidence']:.2f}"
        cv2.putText(image_bgr, label, (x1, max(0, y1 - 5)), 0, 0.5, (0, 255, 0), 1)
    return image_bgr


def visualize(image_bgr, report):
    """Draw a run_inference() report's deduplicated global_detections onto a
    copy of the original uploaded image (already in its coordinate space --
    see _translate_to_global/_deduplicate_across_tiles in run_inference)."""
    canvas = image_bgr.copy()
    draw_detections(canvas, report["global_detections"], offset=(0, 0))
    return canvas
