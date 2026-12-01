"""
CLI penghapus objek memakai LaMa.

Contoh:
  python main.py --image foto.jpg --mask mask.png --out hasil.png
  python main.py --image foto.jpg --box 100 50 80 60        # x y lebar tinggi
  python main.py --image foto.jpg --color 0 0 255 --tol 40  # hapus piksel berwarna merah (B G R)
"""
import argparse, os, time
import cv2
import numpy as np
import inpaint as ip
import lama_onnx


def build_mask(args, img):
    if args.mask:
        return ip.load_mask(args.mask, img.shape, args.dilate)
    mask = np.zeros(img.shape[:2], np.uint8)
    if args.box:
        x, y, w, h = args.box
        mask[y:y + h, x:x + w] = 255
    if args.color:
        c = np.array(args.color, np.int16)
        mask |= (np.abs(img.astype(np.int16) - c).max(axis=2) <= args.tol).astype(np.uint8) * 255
    if not mask.any():
        raise SystemExit("Berikan --mask, --box, atau --color untuk menentukan objek yang dihapus.")
    return ip.dilate_mask(mask, args.dilate)


def main():
    p = argparse.ArgumentParser(description="Penghapus objek - LaMa")
    p.add_argument("--image", required=True)
    p.add_argument("--mask", help="file mask (putih = objek dihapus)")
    p.add_argument("--box", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    p.add_argument("--color", type=int, nargs=3, metavar=("B", "G", "R"))
    p.add_argument("--tol", type=int, default=30, help="toleransi warna untuk --color")
    p.add_argument("--dilate", type=int, default=6, help="pelebaran mask dalam piksel (default 6)")
    p.add_argument("--out", default="results/hasil.png")
    a = p.parse_args()

    img = ip.load_image(a.image)
    mask = build_mask(a, img)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    t0 = time.time()
    res = lama_onnx.inpaint_lama(img, mask)
    print(f"LaMa selesai dalam {time.time()-t0:.1f} detik; piksel diperbaiki: {int((mask > 0).sum())}")
    cv2.imwrite(a.out, res)
    base = os.path.splitext(a.out)[0]
    cv2.imwrite(base + "_mask.png", mask)
    cv2.imwrite(base + "_perbandingan.png",
                ip.side_by_side([img, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), res], ["Asli", "Mask", "LaMa"]))
    print("Tersimpan:", a.out, "dan", base + "_perbandingan.png")


if __name__ == "__main__":
    main()
