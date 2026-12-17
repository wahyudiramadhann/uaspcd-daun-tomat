# UAS PCD - Deteksi Penyakit Daun Tomat

Aplikasi Streamlit untuk mendeteksi objek/penyakit pada foto daun tomat menggunakan model YOLO.

## Isi folder

- `app.py` — aplikasi deteksi Streamlit.
- `best.pt` — model hasil pelatihan yang disertakan.
- `train.py` — skrip opsional untuk mengunduh dataset Roboflow dan melatih ulang model YOLO11.
- `requirements.txt` — daftar dependensi Python.

## Menjalankan aplikasi di Windows / VS Code

Disarankan menggunakan Python 3.10–3.12.

Buka terminal pada folder proyek, lalu jalankan:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Jika PowerShell memblokir aktivasi environment, jalankan tanpa aktivasi:

```powershell
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

Aplikasi akan terbuka di browser. Unggah foto daun tomat, atur confidence pada sidebar, lalu klik **Mulai Deteksi**.

## Melatih ulang model (opsional)

Skrip `train.py` memakai YOLO11 Nano dan dataset Roboflow versi 4. Atur API key sebagai environment variable terlebih dahulu. Jangan menaruh API key langsung di dalam kode atau membagikannya.

```powershell
$env:ROBOFLOW_API_KEY="API_KEY_MILIK_SENDIRI"
python train.py
```

Hasil bobot terbaik akan disalin sebagai `best.pt` di folder proyek. Dataset harus dapat diakses oleh akun Roboflow yang digunakan.

## Catatan

- `best.pt` harus berada satu folder dengan `app.py`.
- Hasil "tidak ada objek terdeteksi" bukan bukti bahwa daun pasti sehat.
- Akurasi deteksi bergantung pada dataset dan proses pelatihan model.
