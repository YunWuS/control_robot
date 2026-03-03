import os
import glob
import argparse
from pathlib import Path

import numpy as np
import torch

from servo_constraints import SERVO_CONFIG, NUM_SERVOS


# -----------------------------
# Servo normalize (supports min>max)
# -----------------------------
def normalize_servo_np(y_raw: np.ndarray) -> np.ndarray:
    mins = np.array([c["min"] for c in SERVO_CONFIG], dtype=np.float32)
    maxs = np.array([c["max"] for c in SERVO_CONFIG], dtype=np.float32)
    return 2.0 * (y_raw - mins) / (maxs - mins) - 1.0


def clamp_servo_np(y_raw: np.ndarray) -> np.ndarray:
    mins = np.array([c["min"] for c in SERVO_CONFIG], dtype=np.float32)
    maxs = np.array([c["max"] for c in SERVO_CONFIG], dtype=np.float32)
    lo = np.minimum(mins, maxs)
    hi = np.maximum(mins, maxs)
    return np.clip(y_raw, lo, hi)


# -----------------------------
# MediaPipe blendshape extractor (Tasks API)
# -----------------------------
def build_mediapipe_extractor(model_path: str):
    """
    Returns a function f(image_rgb_uint8)-> np.ndarray shape [52] float32
    """
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
    except Exception as e:
        raise RuntimeError(
            "Failed to import official MediaPipe Tasks API.\n"
            "You likely installed a non-official mediapipe package.\n"
            "Fix: pip uninstall mediapipe ; pip install mediapipe\n"
            f"Original import error: {e}"
        )

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"FaceLandmarker model not found: {model_path}\n"
            "Download 'face_landmarker.task' from MediaPipe official releases/assets "
            "and pass via --model_path."
        )

    base_opts = mp_python.BaseOptions(model_asset_path=model_path)
    opts = mp_vision.FaceLandmarkerOptions(
        base_options=base_opts,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=False,
        num_faces=1,
    )
    landmarker = mp_vision.FaceLandmarker.create_from_options(opts)

    def extract(image_rgb_uint8: np.ndarray) -> np.ndarray:
        # image_rgb_uint8: HxWx3 RGB uint8
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb_uint8)
        res = landmarker.detect(mp_image)

        if not res.face_blendshapes or len(res.face_blendshapes) == 0:
            raise ValueError("No face blendshapes detected")

        cats = res.face_blendshapes[0]  # categories list
        # MediaPipe face blendshapes usually 52 categories
        scores = np.array([c.score for c in cats], dtype=np.float32)

        if scores.shape[0] != 52:
            # Still return what we can, but warn via exception so caller can log/skip
            raise ValueError(f"Expected 52 blendshapes, got {scores.shape[0]}")
        return scores

    return extract


# -----------------------------
# IO helpers
# -----------------------------
def read_image_rgb(path: str) -> np.ndarray:
    # Use cv2 if available (fast), else PIL
    try:
        import cv2
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("cv2.imread returned None")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return rgb
    except Exception:
        from PIL import Image
        img = Image.open(path).convert("RGB")
        return np.array(img, dtype=np.uint8)


def read_command_txt(path: str) -> np.ndarray:
    y = np.loadtxt(path, dtype=np.float32)
    y = np.asarray(y).reshape(-1)
    if y.shape[0] != NUM_SERVOS:
        raise ValueError(f"Expected {NUM_SERVOS} values in {path}, got {y.shape[0]}")
    return y


def list_image_files(images_dir: str):
    exts = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]
    files = []
    for e in exts:
        files.extend(glob.glob(str(Path(images_dir) / e)))
    files.sort()
    return files


def split_indices(n: int, test_ratio: float, seed: int):
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_test = int(round(n * test_ratio))
    test_idx = idx[:n_test]
    train_idx = idx[n_test:]
    return train_idx, test_idx


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", type=str, default="dataset", help="Root dataset dir")
    ap.add_argument("--images_subdir", type=str, default="images")
    ap.add_argument("--commands_subdir", type=str, default="commands")
    ap.add_argument("--model_path", type=str, default="models/face_landmarker.task", help="MediaPipe face_landmarker.task")
    ap.add_argument("--out_train", type=str, default="train.pt")
    ap.add_argument("--out_test", type=str, default="test.pt")
    ap.add_argument("--test_ratio", type=float, default=0.1111, help="1000/9000≈0.1111")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--y_format", type=str, default="raw", choices=["raw", "norm"], help="Save Y as raw ticks or normalized [-1,1]")
    ap.add_argument("--cache_blendshape", action="store_true", help="Cache per-image 52d blendshape to .npy")
    ap.add_argument("--cache_dir", type=str, default="blendshape_cache")
    ap.add_argument("--max_samples", type=int, default=-1, help="For quick debug; -1 means all")
    args = ap.parse_args()

    dataset_dir = Path(args.dataset_dir)
    images_dir = dataset_dir / args.images_subdir
    commands_dir = dataset_dir / args.commands_subdir

    if not images_dir.exists():
        raise FileNotFoundError(f"images dir not found: {images_dir}")
    if not commands_dir.exists():
        raise FileNotFoundError(f"commands dir not found: {commands_dir}")

    if args.cache_blendshape:
        cache_dir = dataset_dir / args.cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
    else:
        cache_dir = None

    extract = build_mediapipe_extractor(args.model_path)

    img_files = list_image_files(str(images_dir))
    if args.max_samples > 0:
        img_files = img_files[: args.max_samples]

    # Align by stem
    pairs = []
    missing_cmd = 0
    for img_path in img_files:
        stem = Path(img_path).stem
        cmd_path = commands_dir / f"{stem}.txt"
        if not cmd_path.exists():
            missing_cmd += 1
            continue
        pairs.append((img_path, str(cmd_path)))

    print(f"[Info] images found: {len(img_files)}")
    print(f"[Info] matched image-cmd pairs: {len(pairs)} (missing_cmd={missing_cmd})")

    X_list = []
    Y_list = []

    # progress bar if available
    try:
        from tqdm import tqdm
        it = tqdm(pairs, desc="Extract blendshapes")
    except Exception:
        it = pairs

    failed = 0
    wrong_dim = 0
    for img_path, cmd_path in it:
        try:
            # --- blendshape ---
            stem = Path(img_path).stem
            cache_path = None
            if cache_dir is not None:
                cache_path = cache_dir / f"{stem}.npy"

            if cache_path is not None and cache_path.exists():
                bs = np.load(cache_path).astype(np.float32)
                if bs.shape != (52,):
                    raise ValueError(f"Cached blendshape wrong shape {bs.shape}")
            else:
                rgb = read_image_rgb(img_path)
                bs = extract(rgb)  # (52,)
                if cache_path is not None:
                    np.save(cache_path, bs)

            if bs.shape != (52,):
                wrong_dim += 1
                continue

            # --- command ---
            y_raw = read_command_txt(cmd_path)  # (18,)
            y_raw = clamp_servo_np(y_raw)

            if args.y_format == "norm":
                y = normalize_servo_np(y_raw)
            else:
                y = y_raw.astype(np.float32)

            X_list.append(bs.astype(np.float32))
            Y_list.append(y.astype(np.float32))

        except Exception:
            failed += 1
            continue

    X = np.stack(X_list, axis=0) if len(X_list) else np.zeros((0, 52), dtype=np.float32)
    Y = np.stack(Y_list, axis=0) if len(Y_list) else np.zeros((0, NUM_SERVOS), dtype=np.float32)

    print(f"[Info] usable samples: {X.shape[0]}")
    print(f"[Info] failed samples: {failed}, wrong_dim: {wrong_dim}")

    if X.shape[0] < 10:
        raise RuntimeError("Too few usable samples. Check face detection, image quality, and mediapipe installation.")

    train_idx, test_idx = split_indices(X.shape[0], args.test_ratio, args.seed)

    train = {"X": torch.from_numpy(X[train_idx]), "Y": torch.from_numpy(Y[train_idx])}
    test = {"X": torch.from_numpy(X[test_idx]), "Y": torch.from_numpy(Y[test_idx])}

    torch.save(train, args.out_train)
    torch.save(test, args.out_test)

    print(f"[Done] Saved train: {args.out_train}  (N={len(train_idx)})")
    print(f"[Done] Saved test : {args.out_test}   (N={len(test_idx)})")
    print(f"[Done] y_format={args.y_format} (raw ticks or normalized)")

if __name__ == "__main__":
    main()
