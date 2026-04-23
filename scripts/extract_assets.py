import os

import cv2
import numpy as np

# =========================
# PATHS
# =========================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_DIR = os.path.join(BASE_DIR, "input")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

RAW_DIR = os.path.join(OUTPUT_DIR, "crops_raw")
CLEAN_DIR = os.path.join(OUTPUT_DIR, "crops_clean")
DEBUG_DIR = os.path.join(OUTPUT_DIR, "debug")

for folder in [RAW_DIR, CLEAN_DIR, DEBUG_DIR]:
    os.makedirs(folder, exist_ok=True)

# =========================
# SETTINGS
# =========================
PROCESS_ONLY_LISTED_FILES = True
USE_SHARPEN = False
UPSCALE = 1

CROP_PADDING = 12
EXTRA_PADDING_AFTER_TRIM = 3
BG_DISTANCE_MARGIN = 10.0
ALPHA_BLUR_SIZE = 3
MIN_COMPONENT_AREA = 18

BOXES = {
    "star1and2.png": [
        (104, 158, 593, 417),
        (789, 158, 593, 417),
    ],
    "asset_Level1.png": [
        (28, 33, 406, 322),
        (482, 45, 292, 291),
        (837, 89, 192, 220),
        (54, 417, 195, 356),
        (335, 462, 161, 293),
        (589, 434, 185, 331),
        (845, 417, 192, 351),
    ],
    "asset_level3.png": [
        (338, 30, 420, 495),
        (78, 481, 163, 231),
        (267, 576, 124, 129),
        (431, 586, 110, 86),
        (563, 571, 116, 114),
        (717, 589, 122, 79),
        (863, 582, 128, 97),
        (62, 783, 262, 131),
        (376, 769, 92, 154),
        (513, 772, 92, 151),
        (657, 773, 92, 150),
        (805, 775, 176, 141),
    ],
    "grass.png": [
        (69, 189, 62, 68),
        (180, 182, 70, 76),
        (298, 160, 98, 101),
        (441, 183, 108, 76),
        (597, 159, 84, 100),
        (720, 148, 118, 114),
        (873, 131, 125, 131),
        (67, 324, 78, 88),
        (179, 326, 88, 87),
        (300, 318, 87, 95),
        (423, 311, 105, 103),
        (566, 316, 117, 99),
        (720, 309, 119, 106),
        (874, 296, 126, 119),
        (55, 477, 173, 133),
        (256, 479, 165, 130),
        (448, 482, 153, 128),
        (627, 468, 177, 141),
        (830, 476, 179, 136),
        (60, 696, 51, 67),
        (136, 695, 50, 68),
        (210, 699, 58, 64),
        (302, 679, 246, 88),
        (581, 676, 248, 91),
        (868, 668, 137, 101),
        (51, 831, 147, 121),
        (220, 835, 145, 120),
        (388, 837, 138, 118),
        (550, 832, 148, 123),
        (719, 830, 144, 125),
    ],
    "rich_home.png": [
        (0, 0, 1096, 976),
    ],

}


def ensure_clean_dir(path):
    os.makedirs(path, exist_ok=True)
    for name in os.listdir(path):
        full = os.path.join(path, name)
        if os.path.isfile(full):
            try:
                os.remove(full)
            except OSError:
                pass


def make_output_stem(filename, index, total):
    base_name = os.path.splitext(os.path.basename(filename))[0]
    pad_width = max(2, len(str(total)))
    return f"{base_name}_{index:0{pad_width}d}"


def resolve_input_path(filename):
    exact_path = os.path.join(INPUT_DIR, filename)
    if os.path.isfile(exact_path):
        return exact_path

    filename_lower = filename.lower()
    for name in os.listdir(INPUT_DIR):
        if name.lower() == filename_lower:
            return os.path.join(INPUT_DIR, name)
    return exact_path


def read_image_preserve_alpha(path):
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        return None
    if len(image.shape) == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    return image


def sharpen_image(img_bgr):
    kernel = np.array(
        [
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0],
        ],
        dtype=np.float32,
    )
    return cv2.filter2D(img_bgr, -1, kernel)


def upscale_rgba(rgba, scale=2):
    if scale <= 1:
        return rgba
    h, w = rgba.shape[:2]
    return cv2.resize(rgba, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)


def trim_transparent(rgba):
    alpha = rgba[:, :, 3]
    coords = cv2.findNonZero(alpha)
    if coords is None:
        return rgba
    x, y, w, h = cv2.boundingRect(coords)
    return rgba[y : y + h, x : x + w]


def add_transparent_padding(rgba, pad=2):
    if pad <= 0:
        return rgba
    h, w = rgba.shape[:2]
    out = np.zeros((h + pad * 2, w + pad * 2, 4), dtype=np.uint8)
    out[pad : pad + h, pad : pad + w] = rgba
    return out


def keep_large_components(alpha, min_area):
    mask_u8 = (alpha > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    cleaned = np.zeros_like(alpha)

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            cleaned[labels == i] = alpha[labels == i]

    return cleaned


def is_alpha_broken(alpha):
    nonzero = int((alpha > 0).sum())
    total = alpha.shape[0] * alpha.shape[1]
    return nonzero == 0 or nonzero < max(16, int(total * 0.0005))


def save_debug_with_boxes(image_bgr, boxes, out_path):
    if image_bgr.shape[2] == 4:
        debug = cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2BGR)
    else:
        debug = image_bgr.copy()
    for i, (x, y, w, h) in enumerate(boxes, start=1):
        cv2.rectangle(debug, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(
            debug,
            str(i),
            (x, max(25, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 0, 0),
            2,
            cv2.LINE_AA,
        )
    cv2.imwrite(out_path, debug)


def crop_with_padding(image, box, padding):
    x, y, w, h = box
    img_h, img_w = image.shape[:2]
    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(img_w, x + w + padding)
    y2 = min(img_h, y + h + padding)
    return image[y1:y2, x1:x2]


def has_meaningful_alpha(image_bgra):
    if image_bgra.shape[2] < 4:
        return False
    alpha = image_bgra[:, :, 3]
    return bool(np.any(alpha < 250))


def build_border_mask(height, width, border):
    mask = np.zeros((height, width), dtype=bool)
    mask[:border, :] = True
    mask[-border:, :] = True
    mask[:, :border] = True
    mask[:, -border:] = True
    return mask


def build_alpha_from_background(crop_bgr):
    h, w = crop_bgr.shape[:2]
    border = max(3, min(10, min(h, w) // 8))
    border_mask = build_border_mask(h, w, border)

    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_center = np.median(lab[border_mask], axis=0)
    dist = np.linalg.norm(lab - bg_center, axis=2)

    border_dist = dist[border_mask]
    bg_threshold = float(np.percentile(border_dist, 99) + BG_DISTANCE_MARGIN)
    bg_like = dist <= bg_threshold

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bg_like.astype(np.uint8), connectivity=8)
    remove_bg = np.zeros((h, w), dtype=bool)
    for i in range(1, num_labels):
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w0 = stats[i, cv2.CC_STAT_WIDTH]
        h0 = stats[i, cv2.CC_STAT_HEIGHT]
        touches_border = x == 0 or y == 0 or (x + w0) == w or (y + h0) == h
        if touches_border:
            remove_bg |= labels == i

    alpha = np.where(remove_bg, 0, 255).astype(np.uint8)
    min_area = max(MIN_COMPONENT_AREA, int(h * w * 0.001))
    alpha = keep_large_components(alpha, min_area)

    if ALPHA_BLUR_SIZE >= 3:
        alpha = cv2.GaussianBlur(alpha, (ALPHA_BLUR_SIZE, ALPHA_BLUR_SIZE), 0)

    return alpha


def process_crop(crop):
    if crop.shape[2] == 4 and has_meaningful_alpha(crop):
        rgba = crop.copy()
        rgba[:, :, 3] = keep_large_components(
            rgba[:, :, 3],
            max(MIN_COMPONENT_AREA, int(rgba.shape[0] * rgba.shape[1] * 0.001)),
        )
        if ALPHA_BLUR_SIZE >= 3:
            rgba[:, :, 3] = cv2.GaussianBlur(rgba[:, :, 3], (ALPHA_BLUR_SIZE, ALPHA_BLUR_SIZE), 0)
        if is_alpha_broken(rgba[:, :, 3]):
            rgba = crop.copy()
        rgba = trim_transparent(rgba)
        rgba = add_transparent_padding(rgba, EXTRA_PADDING_AFTER_TRIM)
        if UPSCALE > 1:
            rgba = upscale_rgba(rgba, UPSCALE)
        return rgba

    processed = crop[:, :, :3].copy()
    if USE_SHARPEN:
        processed = sharpen_image(processed)

    alpha = build_alpha_from_background(processed)
    if is_alpha_broken(alpha):
        rgba = cv2.cvtColor(processed, cv2.COLOR_BGR2BGRA)
        rgba[:, :, 3] = np.full(processed.shape[:2], 255, dtype=np.uint8)
        rgba = add_transparent_padding(rgba, EXTRA_PADDING_AFTER_TRIM)
        if UPSCALE > 1:
            rgba = upscale_rgba(rgba, UPSCALE)
        return rgba

    rgba = cv2.cvtColor(processed, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = alpha
    rgba = trim_transparent(rgba)
    rgba = add_transparent_padding(rgba, EXTRA_PADDING_AFTER_TRIM)

    if UPSCALE > 1:
        rgba = upscale_rgba(rgba, UPSCALE)

    return rgba


def process_one_file(filename, boxes):
    input_path = resolve_input_path(filename)
    image = read_image_preserve_alpha(input_path)

    if image is None:
        print(f"Missing input file: {input_path}")
        return

    actual_filename = os.path.basename(input_path)
    name = os.path.splitext(actual_filename)[0]

    raw_dir = os.path.join(RAW_DIR, name)
    clean_dir = os.path.join(CLEAN_DIR, name)
    debug_dir = os.path.join(DEBUG_DIR, name)

    ensure_clean_dir(raw_dir)
    ensure_clean_dir(clean_dir)
    ensure_clean_dir(debug_dir)

    save_debug_with_boxes(image, boxes, os.path.join(debug_dir, "detected_boxes.png"))

    exported = 0
    for i, box in enumerate(boxes, start=1):
        output_stem = make_output_stem(actual_filename, i, len(boxes))
        crop = crop_with_padding(image, box, CROP_PADDING)
        if crop.size == 0:
            print(f"[{actual_filename}] box {i} is empty")
            continue

        raw_path = os.path.join(raw_dir, f"{output_stem}_raw.png")
        cv2.imwrite(raw_path, crop)

        try:
            rgba = process_crop(crop)
        except Exception as exc:
            print(f"[{actual_filename}] box {i} failed: {exc}")
            continue

        clean_path = os.path.join(clean_dir, f"{output_stem}.png")
        mask_path = os.path.join(debug_dir, f"{output_stem}_mask.png")
        cv2.imwrite(clean_path, rgba)
        cv2.imwrite(mask_path, rgba[:, :, 3])
        exported += 1

    print("")
    print(f"Done: {actual_filename}")
    print(f"Exported: {exported}/{len(boxes)}")
    print(f"Raw:   {raw_dir}")
    print(f"Clean: {clean_dir}")
    print(f"Debug: {debug_dir}")


def main():
    if PROCESS_ONLY_LISTED_FILES:
        files = list(BOXES.keys())
    else:
        files = [
            name
            for name in os.listdir(INPUT_DIR)
            if name.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
        ]

    if not files:
        print("No input files found")
        return

    for filename in files:
        if filename not in BOXES:
            print(f"Skipping {filename}: no crop boxes configured")
            continue
        process_one_file(filename, BOXES[filename])


if __name__ == "__main__":
    main()
