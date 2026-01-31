@echo off
echo Kurulum ve Baslatma...
echo.

echo 1. Gerekli kutuphaneler yukleniyor (daha once yuklendiyse atlanir)...
pip install -r requirements.txt

echo.
echo 2. Uygulama baslatiliyor...
echo Lutfen tarayicinizda http://127.0.0.1:5000 adresine gidin.
echo (Model dosyalari 'models' klasorunde olmalidir!)
echo.
python app.py
pause
