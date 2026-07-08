"""
Turns data/data.yaml + data/{train,valid,test} into everything train.py needs:
coco.names, train/valid/test image lists, computed anchors, and coco.data.

Re-run automatically by train.py on every invocation -- see constants.py for
the knobs that aren't derived from the dataset.
"""

import os

import yaml

import genanchors

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


class PrepareError(RuntimeError):
    pass


def load_class_names(data_yaml_path):
    with open(data_yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    names = data.get("names") if data else None
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda k: int(k))]
    if not names:
        raise PrepareError(f"No 'names' entry found in {data_yaml_path}")
    return list(names)


def write_names_file(classes, names_path):
    with open(names_path, "w", encoding="utf-8") as f:
        for c in classes:
            f.write(f"{c}\n")


def _label_path_for(image_path):
    return os.path.splitext(image_path)[0] + ".txt"


def build_split_list(split_dir):
    """Scan a flat images+labels folder, keep only images with a matching label file."""
    if not os.path.isdir(split_dir):
        return []
    image_paths = []
    skipped = 0
    for entry in sorted(os.listdir(split_dir)):
        ext = os.path.splitext(entry)[1].lower()
        if ext not in IMAGE_EXTS:
            continue
        image_path = os.path.join(split_dir, entry)
        if not os.path.isfile(_label_path_for(image_path)):
            skipped += 1
            continue
        image_paths.append(os.path.abspath(image_path))
    if skipped:
        print(f"[prepare_data] {split_dir}: skipped {skipped} image(s) with no matching .txt label")
    return image_paths


def write_list_file(paths, list_path):
    with open(list_path, "w", encoding="utf-8") as f:
        for p in paths:
            f.write(f"{p}\n")


def write_coco_data(
    coco_data_path,
    *,
    model_name,
    epochs,
    steps,
    batch_size,
    subdivisions,
    learning_rate,
    pre_weights,
    classes,
    width,
    height,
    anchor_num,
    anchors,
    train_list_path,
    val_list_path,
    names_path,
    conf_threshold,
    iou_threshold,
):
    anchors_str = ", ".join(f"{v:.2f}" for v in anchors)
    steps_str = ",".join(str(s) for s in steps)
    content = (
        "[name]\n"
        f"model_name={model_name}\n"
        "\n"
        "[train-configure]\n"
        f"epochs={epochs}\n"
        f"steps={steps_str}\n"
        f"batch_size={batch_size}\n"
        f"subdivisions={subdivisions}\n"
        f"learning_rate={learning_rate}\n"
        "\n"
        "[model-configure]\n"
        f"pre_weights={pre_weights if pre_weights else 'None'}\n"
        f"classes={classes}\n"
        f"width={width}\n"
        f"height={height}\n"
        f"anchor_num={anchor_num}\n"
        f"anchors={anchors_str}\n"
        f"conf_threshold={conf_threshold}\n"
        f"iou_threshold={iou_threshold}\n"
        "\n"
        "[data-configure]\n"
        f"train={train_list_path}\n"
        f"val={val_list_path}\n"
        f"names={names_path}\n"
    )
    with open(coco_data_path, "w", encoding="utf-8") as f:
        f.write(content)


class PrepareResult:
    def __init__(self, coco_data_path, classes, anchors):
        self.coco_data_path = coco_data_path
        self.classes = classes
        self.anchors = anchors


def prepare(constants):
    """Run the full auto-prep pipeline. Returns a PrepareResult."""
    root = os.path.dirname(os.path.abspath(constants.__file__))

    def p(rel):
        return os.path.abspath(os.path.join(root, rel))

    data_yaml_path = p(constants.DATA_YAML)
    if not os.path.isfile(data_yaml_path):
        raise PrepareError(f"Dataset config not found: {data_yaml_path}")

    classes = load_class_names(data_yaml_path)
    names_path = p(constants.COCO_NAMES_PATH)
    write_names_file(classes, names_path)
    print(f"[prepare_data] {len(classes)} class(es): {classes} -> {names_path}")

    train_dir = p(constants.TRAIN_DIR)
    valid_dir = p(constants.VALID_DIR)
    test_dir = p(constants.TEST_DIR)

    train_paths = build_split_list(train_dir)
    valid_paths = build_split_list(valid_dir)
    test_paths = build_split_list(test_dir)

    if not train_paths:
        raise PrepareError(f"No labeled images found in {train_dir}")
    if not valid_paths:
        raise PrepareError(f"No labeled images found in {valid_dir}")

    train_list_path = p(constants.TRAIN_LIST_PATH)
    valid_list_path = p(constants.VALID_LIST_PATH)
    test_list_path = p(constants.TEST_LIST_PATH)

    write_list_file(train_paths, train_list_path)
    write_list_file(valid_paths, valid_list_path)
    print(f"[prepare_data] train: {len(train_paths)} image(s) -> {train_list_path}")
    print(f"[prepare_data] valid: {len(valid_paths)} image(s) -> {valid_list_path}")
    if test_paths:
        write_list_file(test_paths, test_list_path)
        print(f"[prepare_data] test:  {len(test_paths)} image(s) -> {test_list_path}")

    num_clusters = 2 * constants.ANCHOR_NUM
    print(f"[prepare_data] computing {num_clusters} anchors via k-means on training boxes...")
    anchors = genanchors.compute_anchors(
        train_list_path,
        num_clusters,
        constants.INPUT_WIDTH,
        constants.INPUT_HEIGHT,
        seed=0,
    )
    print(f"[prepare_data] anchors: {anchors}")

    coco_data_path = p(constants.COCO_DATA_PATH)
    write_coco_data(
        coco_data_path,
        model_name=constants.MODEL_NAME,
        epochs=constants.EPOCHS,
        steps=constants.STEPS,
        batch_size=constants.BATCH_SIZE,
        subdivisions=constants.SUBDIVISIONS,
        learning_rate=constants.LEARNING_RATE,
        pre_weights=constants.PRE_WEIGHTS,
        classes=len(classes),
        width=constants.INPUT_WIDTH,
        height=constants.INPUT_HEIGHT,
        anchor_num=constants.ANCHOR_NUM,
        anchors=anchors,
        train_list_path=train_list_path,
        val_list_path=valid_list_path,
        names_path=names_path,
        conf_threshold=constants.CONF_THRESHOLD,
        iou_threshold=constants.IOU_THRESHOLD,
    )
    print(f"[prepare_data] wrote {coco_data_path}")

    return PrepareResult(coco_data_path=coco_data_path, classes=classes, anchors=anchors)
