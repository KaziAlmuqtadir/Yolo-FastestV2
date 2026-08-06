# api/ — backend developer guide

Flask API that wraps the trained Yolo-FastestV2 model. Upload a microscope
image, get back detections/counts (`/predict`) or a boxes-drawn image
(`/visualize`). This doc exists to help you (a) understand what `app.py`
touches outside this folder so you can port it into Django, and (b) hit the
API from Postman.

## Files in this directory

| File | Role |
|---|---|
| `app.py` | Flask app: routes, request parsing, response shaping. Entry point (`python api/app.py`). |
| `inference.py` | Model loading (`load_model`) + the actual inference pipeline (`run_inference`, tiling, dedup NMS, `visualize`). All the "business logic" — this is what a Django view would call. |
| `clip_to_512.py` | Pure image-tiling helper (`slice_image_array`) used by `inference.py` to split large images into overlapping 512x512 tiles and reconstruct coordinates. No Flask/Django dependency — safe to move as-is. |
| `templates/index.html` | Minimal upload-form web UI served at `/`. Not needed if you're only calling the API from Postman/another backend. |
| `__init__.py` | Empty — makes `api` importable as a package (`from api.inference import ...`). |

## What app.py depends on outside `api/`

`inference.py` reaches out of this package into the project root, so **the
whole repo currently has to be on `sys.path`** for the API to import
(`app.py` does this manually: `sys.path.insert(0, <repo root>)`). If you move
just `api/` into a Django project, you need to bring these along too, or
replace them:

- `constants.py` (repo root) — only used for `WEIGHTS_DIR` and
  `COCO_DATA_PATH` path constants.
- `model/` (`model/detector.py`, `model/fpn.py`, `model/backbone/shufflenetv2.py`)
  — the network architecture definition (`model.detector.Detector`). Needed
  to construct the net before loading weights.
- `utils/utils.py` — `load_datafile` (parses `data/coco.data`),
  `handel_preds`, `non_max_suppression`. Needed for pre/post-processing.
- `data/coco.data` — training config: input size, class count, anchors,
  conf/iou thresholds, and points at `data/coco.names`.
- `data/coco.names` — class label list, one per line (currently
  `fpr_426_macro`, `fpr_426_micro`).
- `weights/yolo_fastestv2-best.pth` (falls back to `*-last.pth`) — trained
  weights, loaded once at process start in `app.py` (`load_model()` at
  import time, not per-request).

`utils/datasets.py` and `utils/loss.py` are **not** used at inference time
(training-only) — you don't need them.

### Porting to Django

1. Copy `inference.py` and `clip_to_512.py` into your Django app (e.g.
   `myapp/inference.py`) unchanged — they have zero Flask coupling.
2. Copy `constants.py`, `model/`, `utils/utils.py`, `data/coco.data`,
   `data/coco.names`, and the `weights/` folder into the Django project
   (or point the existing repo paths at them via settings — either works,
   just keep `coco.data`'s `names=` path and `WEIGHTS_DIR` resolvable).
3. Call `load_model()` once at process start (e.g. in `apps.py`'s
   `AppConfig.ready()`, or a module-level singleton) — it's slow (loads a
   torch model), so it must **not** run per-request.
4. Replace the three Flask routes with Django views that do the same three
   steps: decode the uploaded file into a BGR `numpy` array via
   `cv2.imdecode`, call `run_inference(loaded, image_bgr, ...)`, return
   `JsonResponse(report)` (for `/predict`) or an `HttpResponse` with
   `content_type="image/png"` built from `visualize(image_bgr, report)`
   (for `/visualize`).
5. `_read_uploaded_image`, `_optional_float/int/bool` in `app.py` are just
   Flask `request.files` / `request.form` parsing glue — reimplement
   against `request.FILES` / `request.POST` in Django, same field names
   (`image`, `tile`, `conf`, `iou`, `overlap`, `visualize`).
6. Dependencies: see `api/requirements.txt` (a trimmed-down subset of the
   repo-root `requirements.txt` — API-only, no training/export libraries).
   Drop `Flask` from it if Django replaces it as the web layer.

## Running it standalone (Flask, as-is)

```
pip install -r api/requirements.txt   # API-only deps, not the full repo requirements.txt
python api/app.py
```

Loads the model once at startup (prints weights path, classes, input size,
device), then serves on `http://127.0.0.1:9000` (override with `PORT=5001`
if 9000/5000 conflicts with something local, e.g. macOS AirPlay Receiver).

## Calling it from Postman

**GET** `http://127.0.0.1:9000/health` — no body needed. Sanity check that
the model loaded; returns weights path, class names, input size, device.

**POST** `http://127.0.0.1:9000/predict` — returns JSON detections/counts.

**POST** `http://127.0.0.1:9000/visualize` — returns a PNG image with boxes
drawn.

For both POST routes, in Postman:

1. Method: `POST`, Body tab → select **form-data** (not raw/JSON).
2. Add a key `image`, change its type from "Text" to **File** (dropdown on
   the right of the key field), then choose an image file from disk.
3. Optional extra form-data keys (all plain Text fields):
   - `tile` — `true` (default) or `false`. `true` chunks large images into
     overlapping 512x512 tiles; `false` resizes the whole upload to 512x512
     and scores it in one pass.
   - `conf` — float, overrides the configured confidence threshold.
   - `iou` — float, overrides the configured IoU threshold (dedup NMS).
   - `overlap` — int, pixel overlap between tiles when `tile=true` (default
     `102`, i.e. ~20%).
   - `visualize` — `true`/`false` (default `false`), **only for `/predict`**:
     when true, embeds the annotated image as base64 PNG under
     `visualization_png_base64` in the JSON response, so you get stats and
     an image in one call instead of hitting `/visualize` separately.
4. Send. `/predict` responses land in the Body/JSON tab; `/visualize`
   responses are binary — use Postman's "Save Response" / image preview to
   view the PNG.
