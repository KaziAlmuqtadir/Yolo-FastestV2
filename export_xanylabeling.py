"""Writes the X-AnyLabeling custom-model config for a trained Yolo-FastestV2 ONNX export."""

import yaml


def write_xanylabeling_config(
    path,
    *,
    classes,
    anchors,
    anchor_num,
    model_path,
    conf_threshold,
    iou_threshold,
    name="yolo_fastestv2_custom",
    display_name="Yolo-FastestV2 (custom)",
):
    config = {
        "type": "yolo_fastestv2",
        "name": name,
        "display_name": display_name,
        "model_path": model_path,
        "classes": list(classes),
        "anchors": [round(float(v), 2) for v in anchors],
        "anchor_num": anchor_num,
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold,
    }
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)
    return path
