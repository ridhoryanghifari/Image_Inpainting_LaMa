"""
LaMa (Large Mask Inpainting) versi ONNX - jalan di CPU tanpa PyTorch.

Model: lama_fp32.onnx (~208 MB, Apache-2.0), input TETAP 512x512:
  image float32 [1,3,512,512] RGB 0..1 | mask float32 [1,1,512,512] (1 = dihapus)
  output float32 [1,3,512,512] RGB 0..255

Supaya hasil tetap tajam pada foto beresolusi tinggi, gambar TIDAK langsung
diperkecil ke 512. Yang diproses hanya potongan (crop) di sekitar mask beserta
konteksnya, lalu hasilnya ditempel kembali dengan tepi halus (feather).
"""
import os, sys, urllib.request
import cv2
import numpy as np

SIZE = 512
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "lama_fp32.onnx")
MODEL_URLS = [
    "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx",
    "https://huggingface.co/gumka/lama-onnx/resolve/main/lama_fp32.onnx",
]
MIN_BYTES = 150 * 1024 * 1024  # file utuh sekitar 208 MB

_session = None


def model_ready():
    return os.path.isfile(MODEL_PATH) and os.path.getsize(MODEL_PATH) > MIN_BYTES


def download_model():
    """Unduh model sekali saja ke folder models/."""
    if model_ready():
        return MODEL_PATH
    os.makedirs(MODEL_DIR, exist_ok=True)
    tmp = MODEL_PATH + ".part"
    last_err = None
    for url in MODEL_URLS:
        try:
            print(f"Mengunduh model LaMa (~208 MB) dari:\n  {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length", 0))
                done = 0
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if total:
                        sys.stdout.write(f"\r  {done/1e6:6.1f} / {total/1e6:.1f} MB ({done*100//total}%)")
                        sys.stdout.flush()
            print()
            if os.path.getsize(tmp) < MIN_BYTES:
                raise IOError("ukuran file terlalu kecil, unduhan tidak utuh")
            os.replace(tmp, MODEL_PATH)
            print("Model tersimpan di:", MODEL_PATH)
            return MODEL_PATH
        except Exception as e:  # coba mirror berikutnya
            last_err = e
            print(f"\n  Gagal: {e}")
            if os.path.exists(tmp):
                os.remove(tmp)
    raise RuntimeError(
        f"Model tidak bisa diunduh ({last_err}).\n"
        "Unduh manual file 'lama_fp32.onnx' dari\n"
        "  https://huggingface.co/Carve/LaMa-ONNX/tree/main\n"
        f"lalu letakkan di folder: {MODEL_DIR}")


def _get_session():
    global _session
    if _session is None:
        import onnxruntime as ort
        download_model()
        so = ort.SessionOptions()
        so.log_severity_level = 3
        _session = ort.InferenceSession(MODEL_PATH, sess_options=so,
                                        providers=["CPUExecutionProvider"])
    return _session


def _crop_box(mask, margin_ratio=0.6, min_margin=48):
    """Kotak persegi di sekitar mask + konteks. None = pakai seluruh gambar."""
    h, w = mask.shape[:2]
    ys, xs = np.where(mask > 0)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    bw, bh = x1 - x0, y1 - y0
    if max(bw, bh) >= min(h, w):
        return 0, 0, w, h
    margin = max(min_margin, int(margin_ratio * max(bw, bh)))
    side = min(max(bw, bh) + 2 * margin, min(h, w))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    sx = int(np.clip(cx - side // 2, 0, w - side))
    sy = int(np.clip(cy - side // 2, 0, h - side))
    return sx, sy, sx + side, sy + side


def _run_model(img_bgr, mask):
    """Satu kali inferensi pada crop (diubah ke 512x512)."""
    ch, cw = img_bgr.shape[:2]
    interp = cv2.INTER_AREA if max(ch, cw) > SIZE else cv2.INTER_CUBIC
    rgb = cv2.cvtColor(cv2.resize(img_bgr, (SIZE, SIZE), interpolation=interp),
                       cv2.COLOR_BGR2RGB)
    m = cv2.resize(mask, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    inp = rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    msk = (m > 0).astype(np.float32)[None, None]
    out = _get_session().run(None, {"image": inp, "mask": msk})[0][0]
    out = np.clip(out.transpose(1, 2, 0), 0, 255).astype(np.uint8)
    out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    return cv2.resize(out, (cw, ch), interpolation=cv2.INTER_CUBIC)


def inpaint_lama(img_bgr, mask, feather=2.0):
    """Hapus area mask (putih) dengan LaMa. Mengembalikan citra BGR ukuran sama."""
    mask = (mask > 127).astype(np.uint8) * 255 if mask.max() > 1 else (mask > 0).astype(np.uint8) * 255
    if not mask.any():
        return img_bgr.copy()
    x0, y0, x1, y1 = _crop_box(mask)
    crop, cmask = img_bgr[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    fill = _run_model(crop, cmask)

    # tempel kembali: hanya area mask yang berubah, tepi dihaluskan
    alpha = cv2.GaussianBlur(cmask.astype(np.float32) / 255.0, (0, 0), feather)
    alpha[cmask > 0] = 1.0
    alpha = alpha[..., None]
    blended = (fill.astype(np.float32) * alpha + crop.astype(np.float32) * (1 - alpha))
    result = img_bgr.copy()
    result[y0:y1, x0:x1] = np.clip(blended + 0.5, 0, 255).astype(np.uint8)
    return result


if __name__ == "__main__":
    # python lama_onnx.py  -> unduh model dan cek bisa dimuat
    download_model()
    _get_session()
    print("OK: model LaMa siap dipakai.")
