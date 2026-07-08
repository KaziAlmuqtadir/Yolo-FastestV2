"""
User-editable settings for the automated train -> export pipeline.

The only manual touch points before running `python train.py` are
data/data.yaml (nc + names) and populating data/train, data/valid, data/test
with images + labels. Everything below this point -- ANCHOR_NUM,
INPUT_WIDTH/HEIGHT, BATCH_SIZE, SUBDIVISIONS, LEARNING_RATE, STEPS,
EVAL_INTERVAL, CONF_THRESHOLD, IOU_THRESHOLD -- is probed from the dataset
and hardware and recommended interactively by auto_config.py's wizard on
every run; the values here are unused fallbacks (see EPOCHS note below) and
don't need hand-editing per dataset. Run `python train.py --yes` to accept
every recommendation non-interactively. coco.data, coco.names, the
train/valid/test image lists, the anchors, the ONNX export and the
X-AnyLabeling model config are all regenerated automatically on every run.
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

# ---- Model architecture (recommended by the wizard; values below unused) ----
ANCHOR_NUM = 3
INPUT_WIDTH = 512
INPUT_HEIGHT = 512

# ---- Training hyperparameters ----
MODEL_NAME = "yolo_fastestv2"
EPOCHS = 10  # the one value the wizard always asks for directly (no recommendation); this is just the suggested default shown in the prompt
STEPS = [50, 83]  # recommended by the wizard from EPOCHS; value below unused
BATCH_SIZE = (
    8  # recommended by the wizard from device + dataset size; value below unused
)
SUBDIVISIONS = 1  # recommended by the wizard; value below unused
LEARNING_RATE = 0.001  # recommended by the wizard from BATCH_SIZE; value below unused
PRE_WEIGHTS = None  # path to a .pth to fine-tune from, or None to train from scratch
EVAL_INTERVAL = 10  # recommended by the wizard from EPOCHS; value below unused

# ---- Weights / export outputs (relative to this file) ----
WEIGHTS_DIR = "weights"
ONNX_OUTPUT_PATH = "../custom_model/yolo-fastestv2.onnx"
XANYLABELING_CONFIG_PATH = "../custom_model/yolo_fastestv2.yaml"
CONF_THRESHOLD = 0.3  # tuned automatically after training by sweeping the validation set; value below is only the fallback if the sweep finds no detections
IOU_THRESHOLD = 0.45  # same as above
