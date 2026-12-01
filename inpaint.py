"""Fungsi bantu: baca gambar/mask, pelebaran mask, dan perbandingan sebelum-sesudah."""
import cv2
import numpy as np


def load_image(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        try:
            from PIL import Image
            pil_img = Image.open(path).convert("RGB")
            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception:
            raise FileNotFoundError(f"Citra tidak dapat dibaca: {path}")
    return img


def load_mask(path, shape=None, dilate=0):
    """Mask dari file: area putih (>127) = objek yang dihapus."""
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        try:
            from PIL import Image
            pil_img = Image.open(path).convert("L")
            m = np.array(pil_img)
        except Exception:
            raise FileNotFoundError(f"Mask tidak dapat dibaca: {path}")
    if shape is not None and m.shape[:2] != shape[:2]:
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    _, m = cv2.threshold(m, 127, 255, cv2.THRESH_BINARY)
    return dilate_mask(m, dilate)


def dilate_mask(mask, px=3):
    """Memperlebar mask supaya tepi/bayangan objek ikut terhapus."""
    if px <= 0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask, k)


def label(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(img, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    return img


def side_by_side(images, titles):
    return np.hstack([label(i, t) for i, t in zip(images, titles)])
