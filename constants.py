"""
User-editable settings for the automated train -> export pipeline.

The only manual touch points before running `python train.py` are
data/data.yaml (nc + names) and populating data/train, data/valid, data/test
with images + labels. Everything below this point -- ANCHOR_NUM,
INPUT_WIDTH/HEIGHT, BATCH_SIZE, SUBDIVISIONS, LEARNING_RATE, STEPS,
EVAL_INTERVAL, CONF_THRESHOLD, IOU_THRESHOLD -- is probed from the dataset
and hardware and recommended interactively by auto_config.py's wizard on
every run (each recommendation auto-accepts after a 60s countdown if you
don't respond). Run `python train.py --yes` to accept every recommendation
immediately, non-interactively.

After you confirm (or type a manual value), the wizard writes it straight
back into this file -- so the values below aren't defaults you maintain by
hand, they're a log of what the last training run actually used. coco.data,
coco.names, the train/valid/test image lists, the anchors, the ONNX export
and the X-AnyLabeling model config are all regenerated automatically too.
"""

# ---- Dataset layout (relative to this file) ----
DATA_YAML = "data/data.yaml"
TRAIN_DIR = "data/train"
VALID_DIR = "data/valid"
TEST_DIR = "data/test"  # also evaluated automatically after training finishes

# ---- Files the pipeline generates on every run (do not hand-edit) ----
COCO_DATA_PATH = "data/coco.data"
COCO_NAMES_PATH = "data/coco.names"
TRAIN_LIST_PATH = "data/train.txt"
VALID_LIST_PATH = "data/valid.txt"
TEST_LIST_PATH = "data/test.txt"

# ---- Model architecture (last confirmed value; wizard re-recommends each run) ----
ANCHOR_NUM = 3
INPUT_WIDTH = 512
INPUT_HEIGHT = 512

# ---- Training hyperparameters ----
MODEL_NAME = "yolo_fastestv2"
EPOCHS = 300  # always a direct manual entry (no recommendation, no countdown); this is just next run's suggested default
STEPS = [180, 255]  # last confirmed value; wizard re-recommends each run
BATCH_SIZE = 16  # last confirmed value; wizard re-recommends each run
SUBDIVISIONS = 1  # last confirmed value; wizard re-recommends each run
LEARNING_RATE = 0.002  # last confirmed value; wizard re-recommends each run
PRE_WEIGHTS = None  # path to a .pth to fine-tune from, or None to train from scratch
EVAL_INTERVAL = 30  # last confirmed value; wizard re-recommends each run

# ---- Weights / export outputs (relative to this file) ----
WEIGHTS_DIR = "weights"
ONNX_OUTPUT_PATH = "../custom_model/yolo-fastestv2.onnx"
XANYLABELING_CONFIG_PATH = "../custom_model/yolo_fastestv2.yaml"
CONF_THRESHOLD = 0.4  # tuned after training via a validation-set sweep; fallback if the sweep finds no detections
IOU_THRESHOLD = 0.35  # same as above
