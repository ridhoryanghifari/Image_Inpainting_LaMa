@echo off
cd /d "%~dp0"
echo === Pemasangan library ===
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo GAGAL. Pastikan Python terpasang dan opsi "Add Python to PATH" dicentang.
  pause
  exit /b 1
)
echo.
echo === Mengunduh model LaMa (~208 MB, sekali saja) ===
python lama_onnx.py
echo.
echo Selesai. Jalankan run.bat untuk memulai.
pause
