# Penghapus Objek pada Gambar dengan Model LaMa

Menghapus objek yang tidak diinginkan dari foto (file gambar atau kamera) memakai **LaMa**
(*Large Mask Inpainting*, deep learning). Jalan di CPU, tanpa GPU dan tanpa PyTorch (format ONNX).

## Cara Cepat (Windows)
1. Pasang Python 3.9+ (centang **Add Python to PATH**).
2. Klik dua kali **install.bat** (memasang library dan mengunduh model ~208 MB, perlu internet, sekali saja).
3. Klik dua kali **run.bat**, lalu pilih gambar dari file atau foto dari kamera.

## Kontrol
- Klik kiri + geser: tandai objek yang dihapus. Klik kanan + geser: hapus tanda.
- **ENTER** / **SPASI**: proses hapus objek.
- **N**: foto baru (mode kamera) | **U**: undo | **R**: reset mask | **S**: simpan ke `results/` | **Q**: keluar.
- Trackbar **Kuas** = ukuran kuas. **Lebar** = pelebaran mask; naikkan jika masih ada sisa tepi atau bayangan.

## Perintah manual
```
python app.py                         # pilih gambar lewat dialog
python app.py --image foto.jpg
python app.py --camera [--cam 1]
python main.py --image foto.jpg --mask mask.png
python lama_onnx.py                   # hanya unduh dan cek model
```

## Tips agar hasil bersih
- Tandai objek sedikit lebih luas dari bentuk aslinya, termasuk bayangannya. Jangan ada celah di dalam coretan.
- Jepret dengan kamera yang diam supaya gambar tajam.
- Latar berpola rapi (tembok, rumput, lantai) memberi hasil paling natural. Jika masih ada sisa, tandai lagi lalu proses ulang.

## Cara kerja singkat
Model LaMa menerima gambar + mask berukuran tetap 512x512. Agar foto beresolusi tinggi tetap tajam, hanya area
di sekitar mask (beserta konteksnya) yang dipotong dan diproses, lalu hasilnya ditempel kembali dengan tepi dihaluskan.
Hasil berupa "tebakan" model, jadi pada objek sangat besar atau latar sangat rumit bisa terlihat kurang sempurna.

Model: Carve/LaMa-ONNX (Apache-2.0), dari LaMa oleh Suvorov dkk., WACV 2022. Jika unduhan gagal, simpan manual
`lama_fp32.onnx` ke folder `models/`.
