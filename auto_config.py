"""
Interactive wizard that turns dataset probing + hardware detection into
recommended training hyperparameters, so the only manual touch points before
running `python train.py` are `data/data.yaml` and the train/valid/test
folders themselves.

Each recommended value is shown with its rationale and can be accepted with
Enter/'y', or declined ('n') to type a value manually. Left alone, a
recommendation auto-accepts itself after a countdown (default 60s) so an
unattended run never hangs. EPOCHS has no recommendation -- it's always a
direct manual entry, with no countdown. CONF_THRESHOLD / IOU_THRESHOLD
aren't decided in the wizard at all: they're inference-time knobs tuned by
`tune_thresholds()` after training finishes, by sweeping the validation set.

Every confirmed value (recommended or manually entered) is written back into
constants.py via `sync_constants_file()`, so the file always reflects the
configuration actually used for the last training run.
"""

import os
import random
import re
import select
import sys
from collections import Counter

import cv2
import torch

import prepare_data
import utils.utils

STRIDE = 32
CONFIRM_TIMEOUT = 60


def round_to_multiple(value, multiple=STRIDE):
    return max(multiple, round(value / multiple) * multiple)


def probe_image_size(image_paths, sample_size=50, seed=0):
    """Sample images and return (width, height, mismatched, size_counts) for the most common size."""
    rng = random.Random(seed)
    sample = image_paths if len(image_paths) <= sample_size else rng.sample(image_paths, sample_size)
    sizes = Counter()
    for path in sample:
        img = cv2.imread(path)
        if img is None:
            continue
        h, w = img.shape[:2]
        sizes[(w, h)] += 1
    if not sizes:
        raise RuntimeError("Could not read any of the sampled training images")
    (w, h), _ = sizes.most_common(1)[0]
    return w, h, len(sizes) > 1, sizes


def detect_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _system_ram_gb():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError, AttributeError):
        return None


def recommend_batch_size(device, num_train_images):
    """Safe heuristic table keyed on device type + total memory, capped by dataset size."""
    if device.type == "cuda":
        total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        if total_gb >= 16:
            batch = 32
        elif total_gb >= 8:
            batch = 16
        elif total_gb >= 4:
            batch = 8
        else:
            batch = 4
    elif device.type == "mps":
        ram_gb = _system_ram_gb()
        if ram_gb is None:
            batch = 8
        elif ram_gb >= 32:
            batch = 16
        elif ram_gb >= 16:
            batch = 8
        else:
            batch = 4
    else:
        batch = 4

    batch = max(1, min(batch, num_train_images))
    return batch, 1  # subdivisions stay at 1 with this conservative sizing


def recommend_learning_rate(batch_size, base_batch=8, base_lr=0.001):
    return round(base_lr * batch_size / base_batch, 6)


def recommend_steps(epochs):
    s1 = max(1, round(epochs * 0.6))
    s2 = max(s1 + 1, round(epochs * 0.85))
    if epochs > 1:
        s2 = min(s2, epochs - 1)
    return sorted(set([s1, s2]))


def recommend_eval_interval(epochs):
    return max(1, epochs // 10)


def _parse_int(s):
    return int(s.strip())


def _parse_float(s):
    return float(s.strip())


def _parse_int_list(s):
    return sorted(int(x.strip()) for x in s.split(",") if x.strip())


def input_with_timeout(prompt, timeout=CONFIRM_TIMEOUT):
    """Show a live countdown and return the entered line, or None if `timeout`
    seconds pass with no input (caller decides what None means).

    Relies on the stdin tty staying in canonical (line-buffered) mode, so
    select() only reports readiness once a full line + Enter is available --
    that's what lets the per-second countdown tick accurately while the user
    is mid-keystroke.
    """
    if not sys.stdin.isatty():
        return input(prompt).strip()

    remaining = timeout
    while remaining > 0:
        sys.stdout.write(f"\r{prompt} (auto-accept in {remaining:2d}s): ")
        sys.stdout.flush()
        ready, _, _ = select.select([sys.stdin], [], [], 1)
        if ready:
            line = sys.stdin.readline()
            sys.stdout.write("\n")
            return line.strip()
        remaining -= 1
    sys.stdout.write("\n")
    return None


def confirm(label, recommended, parse=str, auto_yes=False, reason=None, timeout=CONFIRM_TIMEOUT):
    suffix = f"  ({reason})" if reason else ""
    print(f"[auto_config] {label}: recommended = {recommended}{suffix}")
    if auto_yes:
        return recommended

    resp = input_with_timeout("  Use recommended value? [Y/n]", timeout=timeout)
    if resp is None:
        print(f"  No response in {timeout}s -- auto-accepting recommended value.")
        return recommended
    if resp.lower() in ("", "y", "yes"):
        return recommended

    while True:
        raw = input(f"  Enter {label} manually: ").strip()
        try:
            return parse(raw)
        except (ValueError, TypeError) as e:
            print(f"  Invalid value ({e}), try again.")


def run_wizard(constants, auto_yes=False):
    """Probe the dataset + hardware and interactively confirm training hyperparameters.

    Returns a dict of {CONSTANT_NAME: value} to override on the `constants` module.
    """
    root = os.path.dirname(os.path.abspath(constants.__file__))
    train_dir = os.path.abspath(os.path.join(root, constants.TRAIN_DIR))

    train_paths = prepare_data.build_split_list(train_dir)
    if not train_paths:
        raise prepare_data.PrepareError(f"No labeled images found in {train_dir}")
    num_train = len(train_paths)
    print(f"\n[auto_config] {num_train} labeled training image(s) found in {train_dir}")

    width, height, mismatched, sizes = probe_image_size(train_paths)
    if mismatched:
        print(f"[auto_config] Warning: mixed image sizes in training set: {dict(sizes)}")
        print("[auto_config] Using the most common size for the recommendation.")
    rec_width, rec_height = round_to_multiple(width), round_to_multiple(height)
    size_reason = f"detected {width}x{height}"
    if (rec_width, rec_height) != (width, height):
        size_reason += f", rounded to nearest multiple of {STRIDE}"

    print("\n=== Training configuration wizard ===")
    input_width = confirm("INPUT_WIDTH", rec_width, parse=_parse_int, auto_yes=auto_yes, reason=size_reason)
    input_height = confirm("INPUT_HEIGHT", rec_height, parse=_parse_int, auto_yes=auto_yes, reason=size_reason)

    anchor_num = confirm(
        "ANCHOR_NUM", 3, parse=_parse_int, auto_yes=auto_yes,
        reason="standard for this architecture's 2-scale FPN",
    )

    device = detect_device()
    rec_batch, rec_subdiv = recommend_batch_size(device, num_train)
    batch_size = confirm(
        "BATCH_SIZE", rec_batch, parse=_parse_int, auto_yes=auto_yes,
        reason=f"device={device.type}, capped at {num_train} training images",
    )
    subdivisions = confirm("SUBDIVISIONS", rec_subdiv, parse=_parse_int, auto_yes=auto_yes)

    rec_lr = recommend_learning_rate(batch_size)
    learning_rate = confirm(
        "LEARNING_RATE", rec_lr, parse=_parse_float, auto_yes=auto_yes,
        reason=f"scaled from base 0.001 @ batch 8",
    )

    print(f"\n[auto_config] EPOCHS has no recommendation -- manual entry only.")
    if auto_yes:
        epochs = constants.EPOCHS
        print(f"[auto_config] EPOCHS: {epochs} (from constants.py, --yes passed)")
    else:
        raw = input(f"  Number of epochs [{constants.EPOCHS}]: ").strip()
        epochs = int(raw) if raw else constants.EPOCHS

    rec_steps = recommend_steps(epochs)
    steps = confirm(
        "STEPS", rec_steps, parse=_parse_int_list, auto_yes=auto_yes,
        reason="LR decay at 60% / 85% of epochs",
    )

    rec_eval_interval = recommend_eval_interval(epochs)
    eval_interval = confirm(
        "EVAL_INTERVAL", rec_eval_interval, parse=_parse_int, auto_yes=auto_yes,
        reason="~10 evaluations over the full run",
    )

    print("=== Configuration confirmed ===\n")

    return {
        "INPUT_WIDTH": input_width,
        "INPUT_HEIGHT": input_height,
        "ANCHOR_NUM": anchor_num,
        "BATCH_SIZE": batch_size,
        "SUBDIVISIONS": subdivisions,
        "LEARNING_RATE": learning_rate,
        "EPOCHS": epochs,
        "STEPS": steps,
        "EVAL_INTERVAL": eval_interval,
    }


def _centered_grid(center, step, radius, lo=0.05, hi=0.95):
    """Build a small grid of candidate values around `center` instead of a fixed
    arbitrary range, so a sweep that already has a good starting point (e.g. a
    previously tuned constants.py value) explores nearby refinements rather than
    re-scanning from scratch."""
    offsets = range(-radius, radius + 1)
    values = (round(center + step * k, 2) for k in offsets)
    return sorted({min(hi, max(lo, v)) for v in values})


def tune_thresholds(
    val_dataloader,
    cfg,
    net,
    device,
    auto_yes=False,
    initial_conf=0.3,
    initial_iou=0.45,
    conf_grid=None,
    iou_grid=None,
):
    """Sweep CONF/IOU thresholds against the validation set and recommend the best by F1 (AP tiebreak).

    By default the grid is centered on `initial_conf`/`initial_iou` (pass in
    constants.CONF_THRESHOLD/IOU_THRESHOLD -- i.e. whatever's already in
    constants.py) rather than a fixed range, so a threshold that's already
    close to optimal converges faster instead of always re-scanning from 0.1.
    Pass explicit conf_grid/iou_grid to override the search entirely.
    """
    if conf_grid is None:
        conf_grid = _centered_grid(initial_conf, step=0.1, radius=2)
    if iou_grid is None:
        iou_grid = _centered_grid(initial_iou, step=0.1, radius=1)

    print(
        f"\n[auto_config] Sweeping CONF_THRESHOLD / IOU_THRESHOLD on the validation set "
        f"(centered on conf={initial_conf}, iou={initial_iou})..."
    )
    best = None
    for c in conf_grid:
        for i in iou_grid:
            metrics = utils.utils.evaluation(val_dataloader, cfg, net, device, conf_thres=c, nms_thresh=i)
            if metrics is None:
                continue
            precision, recall, ap, f1 = metrics
            print(f"  conf={c:.2f} iou={i:.2f} -> P={precision:.3f} R={recall:.3f} AP={ap:.3f} F1={f1:.3f}")
            score = (f1, ap)
            if best is None or score > best[0]:
                best = (score, c, i)

    if best is None:
        print("[auto_config] No detections during sweep; keeping existing CONF/IOU thresholds.")
        return None, None, None

    _, rec_conf, rec_iou = best
    print(f"[auto_config] Best by F1: conf={rec_conf} iou={rec_iou}")
    conf = confirm("CONF_THRESHOLD", rec_conf, parse=_parse_float, auto_yes=auto_yes)
    iou = confirm("IOU_THRESHOLD", rec_iou, parse=_parse_float, auto_yes=auto_yes)

    # Re-evaluate at whatever was actually confirmed (recommended or manual)
    # so the reported metrics always match the thresholds being exported.
    final_metrics = utils.utils.evaluation(val_dataloader, cfg, net, device, conf_thres=conf, nms_thresh=iou)
    return conf, iou, final_metrics


_ASSIGN_RE = re.compile(r"^([A-Z_][A-Z0-9_]*)\s*=\s*(.*)$")


def sync_constants_file(constants_path, updates):
    """Rewrite NAME = value assignments in constants.py in place so the file
    always documents the configuration actually used for the last run.

    Preserves everything else verbatim, including each line's trailing inline
    comment. Handles both `NAME = value  # comment` and the parenthesized
    multi-line form a formatter may wrap a long line into.
    """
    if not updates:
        return

    with open(constants_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    out = []
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        match = _ASSIGN_RE.match(line)
        name = match.group(1) if match else None
        if name not in updates:
            out.append(line)
            i += 1
            continue

        rest = match.group(2)
        paren_depth = rest.count("(") - rest.count(")")
        block = [rest]
        j = i + 1
        while paren_depth > 0 and j < n:
            block.append(lines[j])
            paren_depth += lines[j].count("(") - lines[j].count(")")
            j += 1

        comment = None
        for block_line in block:
            if "#" in block_line:
                comment = block_line.split("#", 1)[1].strip()
                break

        new_line = f"{name} = {updates[name]!r}"
        if comment:
            new_line += f"  # {comment}"
        out.append(new_line + "\n")
        i = j

    with open(constants_path, "w", encoding="utf-8") as f:
        f.writelines(out)
