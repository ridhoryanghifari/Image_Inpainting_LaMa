@echo off
cd /d "%~dp0"
:menu
cls
echo ==============================
echo   PENGHAPUS OBJEK (LaMa)
echo ==============================
echo   1. Pilih gambar dari file
echo   2. Ambil foto dari kamera
echo   3. Kamera kedua (jika kamera 1 gagal)
echo   4. Keluar
echo.
set /p p=Pilih (1-4): 
if "%p%"=="1" python app.py
if "%p%"=="2" python app.py --camera
if "%p%"=="3" python app.py --camera --cam 1
if "%p%"=="4" exit /b
echo.
pause
goto menu
