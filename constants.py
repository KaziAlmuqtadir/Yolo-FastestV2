"""
User-editable settings for the automated train -> export pipeline.

Everything the pipeline *cannot* derive from the dataset itself (data/data.yaml
plus data/train, data/valid, data/test) lives here. Edit this file, then just
run `python train.py` -- coco.data, coco.names, the train/valid/test image
lists, the anchors, the ONNX export and the X-AnyLabeling model config are all
regenerated automatically on every run.
"""

# ---- Dataset layout (relative to this file) ----
DATA_YAML = "data/data.yaml"
TRAIN_DIR = "data/train"
VALID_DIR = "data/valid"
TEST_DIR = "data/test"  # optional; only used to write data/test.txt for evaluation

# ---- Files the pipeline generates on every run (do not hand-edit) ----
COCO_DATA_PATH = "data/coco.data"
COCO_NAMES_PATH = "data/coco.names"
TRAIN_LIST_PATH = "data/train.txt"
VALID_LIST_PATH = "data/valid.txt"
TEST_LIST_PATH = "data/test.txt"

# ---- Model architecture ----
ANCHOR_NUM = 3
INPUT_WIDTH = 352
INPUT_HEIGHT = 352

# ---- Training hyperparameters ----
MODEL_NAME = "yolo_fastestv2"
EPOCHS = 100
STEPS = [50, 83]  # LR decay milestones (epoch numbers)
BATCH_SIZE = 8  # must be <= number of training images (drop_last=True); raise once your dataset grows
SUBDIVISIONS = 1
LEARNING_RATE = 0.001
PRE_WEIGHTS = None  # path to a .pth to fine-tune from, or None to train from scratch
EVAL_INTERVAL = 10  # run mAP eval + checkpoint save every N epochs (always also runs on the final epoch)

# ---- Weights / export outputs (relative to this file) ----
WEIGHTS_DIR = "weights"
ONNX_OUTPUT_PATH = "../custom_model/yolo-fastestv2.onnx"
XANYLABELING_CONFIG_PATH = "../custom_model/yolo_fastestv2.yaml"
CONF_THRESHOLD = 0.3
IOU_THRESHOLD = 0.45
