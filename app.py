"""
Aplikasi penghapus objek (Image Inpainting) memakai model LaMa (deep learning, ONNX, CPU).

Cara menjalankan:
  python app.py                  -> pilih file gambar lewat jendela dialog
  python app.py --image foto.jpg -> langsung buka gambar
  python app.py --camera         -> jepret dari kamera (--cam 1 jika kamera lain)

Kontrol:
  Klik kiri + geser  : menandai objek yang dihapus (mask)
  Klik kanan + geser : menghapus tanda mask
  ENTER / SPASI      : proses hapus objek
  N                  : foto baru dari kamera (mode kamera)
  U                  : undo     R : reset mask     S : simpan     Q / ESC : keluar
Trackbar: Kuas (ukuran kuas), Lebar (pelebaran mask; naikkan jika masih ada sisa tepi/bayangan).
"""
import argparse, os, sys, time
import cv2
import numpy as np
import inpaint as ip

WIN = "Penghapus Objek - LaMa"
MAX_SIDE = 1000


# ---------------------------------------------------------------- kamera
def open_camera(index=0):
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if sys.platform.startswith("win") else [cv2.CAP_ANY]
    for be in backends:
        cap = cv2.VideoCapture(index, be)
        if cap.isOpened():
            return cap
        cap.release()
    return None


def capture_photo(index=0):
    """Preview kamera; SPASI = jepret, Q/ESC = batal. Mengembalikan frame BGR atau None."""
    cap = open_camera(index)
    if cap is None:
        print(f"Kamera {index} tidak bisa dibuka. Coba: python app.py --camera --cam 1")
        return None
    title = "Kamera - SPASI = jepret, Q = batal"
    frame = None
    for _ in range(8):          # buang beberapa frame awal (auto-exposure)
        cap.read()
    while True:
        ok, f = cap.read()
        if not ok:
            break
        view = f.copy()
        cv2.putText(view, "SPASI = jepret | Q = batal", (8, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow(title, view)
        k = cv2.waitKey(1) & 0xFF
        if k == 32:
            frame = f
            break
        if k in (27, ord("q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            break
    cap.release()
    try:
        cv2.destroyWindow(title)
    except cv2.error:
        pass
    return frame


def pick_file():
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
        path = filedialog.askopenfilename(
            title="Pilih gambar",
            filetypes=[("Gambar", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Semua file", "*.*")])
        root.destroy()
        return path
    except Exception:
        return input("Masukkan path gambar: ").strip().strip('"')


# ---------------------------------------------------------------- aplikasi
class App:
    def __init__(self, img, name="foto", camera=None):
        self.camera = camera            # indeks kamera, None = mode file
        self.set_image(img, name)
        self.drawing = None

    def set_image(self, img, name):
        h, w = img.shape[:2]
        s = MAX_SIDE / max(h, w)
        if s < 1:
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        self.name = name
        self.original = img
        self.current = img.copy()
        self.history = []
        self.mask = np.zeros(img.shape[:2], np.uint8)
        self.status = "Tandai objek dengan mouse, lalu tekan ENTER"

    # parameter dari trackbar (dipisah agar mudah diuji)
    def params(self):
        return (max(1, cv2.getTrackbarPos("Kuas", WIN)),
                cv2.getTrackbarPos("Lebar", WIN))

    def mouse(self, event, x, y, flags, _):
        size = self.params()[0]
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = "add"
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.drawing = "erase"
        elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            self.drawing = None
        if self.drawing and event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN, cv2.EVENT_MOUSEMOVE):
            cv2.circle(self.mask, (x, y), size, 255 if self.drawing == "add" else 0, -1)

    def process(self, img, mask, widen):
        import lama_onnx
        return lama_onnx.inpaint_lama(img, ip.dilate_mask(mask, widen))

    def run_inpaint(self, redraw=None):
        if not self.mask.any():
            self.status = "Mask kosong - tandai dulu objek yang mau dihapus"
            return
        import lama_onnx
        _, widen = self.params()
        if not lama_onnx.model_ready():
            self.status = "Mengunduh model LaMa (~208 MB), lihat jendela hitam (konsol)..."
        else:
            self.status = "Memproses dengan LaMa..."
        if redraw: redraw()
        self.history.append(self.current.copy())
        t0 = time.time()
        try:
            self.current = self.process(self.current, self.mask, widen)
        except Exception as e:
            self.current = self.history.pop()
            self.status = f"Gagal: {e}"
            print("ERROR:", e)
            return
        self.status = f"Selesai {time.time()-t0:.1f} dtk (U = undo, S = simpan)"
        self.mask[:] = 0

    def render(self):
        view = self.current.copy()
        overlay = view.copy()
        overlay[self.mask > 0] = (0, 0, 255)
        view = cv2.addWeighted(overlay, 0.5, view, 0.5, 0)
        cv2.rectangle(view, (0, 0), (view.shape[1], 24), (0, 0, 0), -1)
        cv2.putText(view, self.status, (6, 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return view

    def save(self):
        os.makedirs("results", exist_ok=True)
        out = f"results/{self.name}_inpainted.png"
        cv2.imwrite(out, self.current)
        cv2.imwrite(f"results/{self.name}_sebelum_sesudah.png",
                    ip.side_by_side([self.original, self.current], ["Sebelum", "Sesudah"]))
        self.status = f"Disimpan: {out}"

    def new_photo(self):
        frame = capture_photo(self.camera)
        if frame is None:
            self.status = "Foto dibatalkan"
            return
        os.makedirs("images", exist_ok=True)
        name = f"kamera_{int(time.time())}"
        cv2.imwrite(f"images/{name}.png", frame)
        self.set_image(frame, name)

    def redraw(self):
        cv2.imshow(WIN, self.render())
        cv2.waitKey(1)

    def loop(self):
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        cv2.createTrackbar("Kuas", WIN, 10, 60, lambda v: None)
        cv2.createTrackbar("Lebar", WIN, 6, 25, lambda v: None)
        cv2.setMouseCallback(WIN, self.mouse)
        while True:
            cv2.imshow(WIN, self.render())
            k = cv2.waitKey(15) & 0xFF
            if k in (27, ord("q")) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
            elif k in (13, 32):
                self.run_inpaint(self.redraw)
            elif k == ord("n") and self.camera is not None:
                self.new_photo()
            elif k == ord("u") and self.history:
                self.current = self.history.pop(); self.status = "Undo"
            elif k == ord("r"):
                self.mask[:] = 0
            elif k == ord("s"):
                self.save()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Penghapus objek memakai LaMa")
    ap.add_argument("--image", help="path gambar (kosong = pilih lewat dialog)")
    ap.add_argument("--camera", action="store_true", help="ambil foto dari kamera")
    ap.add_argument("--cam", type=int, default=0, help="indeks kamera (default 0)")
    a = ap.parse_args()

    if a.camera:
        frame = capture_photo(a.cam)
        if frame is None:
            raise SystemExit("Tidak ada foto yang diambil.")
        os.makedirs("images", exist_ok=True)
        name = f"kamera_{int(time.time())}"
        cv2.imwrite(f"images/{name}.png", frame)
        App(frame, name, camera=a.cam).loop()
    else:
        path = a.image or pick_file()
        if not path:
            raise SystemExit("Tidak ada gambar dipilih.")
        App(ip.load_image(path), os.path.splitext(os.path.basename(path))[0]).loop()
