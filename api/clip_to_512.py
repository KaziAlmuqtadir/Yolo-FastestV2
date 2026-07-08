import math
import os

import cv2
from PIL import Image


def get_even_coordinates(img_dim, tile_dim, target_overlap):
    """
    Calculates starting coordinates that guarantee 100% image coverage,
    strict tile dimensions, and perfectly uniform flexible overlap across the axis.
    """
    if img_dim <= tile_dim:
        return [0]

    target_step = tile_dim - target_overlap

    # Calculate the exact number of tiles needed to cover the dimension
    num_tiles = math.ceil((img_dim - tile_dim) / target_step) + 1

    # Uniformly space out the starting coordinates from 0 to the exact right/bottom limit
    max_start = img_dim - tile_dim
    coords = [int(round(i * max_start / (num_tiles - 1))) for i in range(num_tiles)]

    return coords


def slice_large_image_precision(
    image_path, output_dir, tile_width=512, tile_height=512, overlap=102
):
    """
    Slices a large image into precisely uniform 512x512 tiles with evenly distributed overlap.

    Parameters:
    - image_path (str): Path to the source image.
    - output_dir (str): Directory where tiles will be saved.
    - tile_width (int): Exact width of every cropped tile (Default: 512).
    - tile_height (int): Exact height of every cropped tile (Default: 512).
    - overlap (int): Target baseline pixel overlap between adjacent tiles (~20%).
    """
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return

    img_stem = os.path.splitext(os.path.basename(image_path))[0]

    img = Image.open(image_path)
    img_width, img_height = img.size
    os.makedirs(output_dir, exist_ok=True)

    if overlap >= tile_width or overlap >= tile_height:
        raise ValueError("Overlap cannot be greater than or equal to tile dimensions.")

    # Generate precision-balanced coordinates for X and Y axes
    x_coords = get_even_coordinates(img_width, tile_width, overlap)
    y_coords = get_even_coordinates(img_height, tile_height, overlap)

    # Calculate the actual uniform overlap achieved across the frame
    actual_step_x = (x_coords[1] - x_coords[0]) if len(x_coords) > 1 else tile_width
    actual_step_y = (y_coords[1] - y_coords[0]) if len(y_coords) > 1 else tile_height
    actual_ovp_x_pct = ((tile_width - actual_step_x) / tile_width) * 100
    actual_ovp_y_pct = ((tile_height - actual_step_y) / tile_height) * 100

    print("--- Precision Slicing Configuration ---")
    print(f"Image Resolution : {img_width} x {img_height} px")
    print(
        f"Grid Layout      : {len(x_coords)} columns x {len(y_coords)} rows ({len(x_coords) * len(y_coords)} total patches)"
    )
    print(
        f"Actual Overlap X : {actual_ovp_x_pct:.2f}% ({tile_width - actual_step_x} px overlap)"
    )
    print(
        f"Actual Overlap Y : {actual_ovp_y_pct:.2f}% ({tile_height - actual_step_y} px overlap)\n"
    )

    count = 0

    # Extract patches using the precision coordinate grid
    for row_idx, y in enumerate(y_coords):
        for col_idx, x in enumerate(x_coords):
            right = x + tile_width
            lower = y + tile_height

            # Strict assertion to guarantee zero distortion or resizing occurs
            assert right <= img_width and lower <= img_height, "Crop exceeds boundary!"

            box = (x, y, right, lower)
            tile = img.crop(box)

            # Save with both grid index and absolute pixel coordinates (vital for bounding box reconstruction)
            # Save with both grid index and absolute pixel coordinates (vital for bounding box reconstruction)
            tile_name = f"{img_stem}_patch_c{col_idx}_r{row_idx}_x{x}_y{y}.png"
            tile.save(os.path.join(output_dir, tile_name))
            count += 1

    print(
        f"Processing complete! Successfully generated {count} uniform 512x512 tiles in '{output_dir}'."
    )


def slice_image_array(image_bgr, tile_width=512, tile_height=512, overlap=102):
    """In-memory counterpart to slice_large_image_precision(), for the Flask API.

    Takes a BGR numpy array (as returned by cv2.imdecode) instead of a file
    path, does no disk I/O, and returns tiles alongside their (x, y) offset in
    the source image -- needed to translate each tile's detections back into
    original-image coordinates and to re-stitch a visualization.

    Images smaller than the tile size in either dimension are reflect-padded
    up to the tile size first (rather than resized) so the real-world
    pixel-to-micrometer scale used for area/density stats is never distorted.
    Returns (tiles, pad_bottom, pad_right) where tiles is a list of
    (x, y, tile_bgr) and the pad_* values are how much padding was added
    (0 if the image was already >= tile size).
    """
    img_height, img_width = image_bgr.shape[:2]

    pad_bottom = max(0, tile_height - img_height)
    pad_right = max(0, tile_width - img_width)
    if pad_bottom or pad_right:
        image_bgr = cv2.copyMakeBorder(
            image_bgr, 0, pad_bottom, 0, pad_right, cv2.BORDER_REFLECT_101
        )
        img_height, img_width = image_bgr.shape[:2]

    x_coords = get_even_coordinates(img_width, tile_width, overlap)
    y_coords = get_even_coordinates(img_height, tile_height, overlap)

    tiles = []
    for y in y_coords:
        for x in x_coords:
            tile = image_bgr[y : y + tile_height, x : x + tile_width]
            tiles.append((x, y, tile))

    return tiles, pad_bottom, pad_right


# --- Usage ---
if __name__ == "__main__":
    slice_large_image_precision(
        image_path=r"H:\Fungi_images\FPR-426\10X\10X\FPR-4260003.png",
        output_dir=r"H:\Fungi_images\Clip",
        tile_width=512,  # Fixed 512 width
        tile_height=512,  # Fixed 512 height
        overlap=102,  # Baseline ~20% overlap (will flex to cover evenly)
    )
