"""
TomatoCare - Deteksi Penyakit Daun Tomat (YOLO11) dengan antarmuka Streamlit.

Jalankan:  streamlit run app.py
Berkas yang dibutuhkan di folder yang sama: best.pt
Opsional:
  - assets/<kode_kelas>.jpg  (mis. assets/early_blight.jpg) -> foto referensi pada galeri/panduan
  - runs/...                  (hasil train.py) -> confusion matrix dan grafik tambahan
"""
import base64
import csv
import html
import io
import math
import random
import re
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from ultralytics import YOLO

# --------------------------------------------------------------------------- Konfigurasi
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best.pt"
ASSET_DIR = BASE_DIR / "assets"

APP_NAME = "TomatoCare"
APP_TAG = "TOMATO LEAF AI"
PROJECT_LABEL = "PROYEK UAS PENGOLAHAN CITRA DIGITAL"
PROJECT_TITLE = "Rancang Bangun Sistem Deteksi Penyakit Daun Tomat Berbasis Web Menggunakan Algoritma YOLO11"

MAX_FILES = 10       # jumlah gambar per sekali analisis
MAX_MB = 10          # ukuran maksimum per gambar
MAX_SIDE = 1280      # sisi terpanjang gambar sebelum diproses (px)
LEAF_MIN = 0.12      # minimal porsi piksel "warna tanaman" agar gambar dianggap daun

st.set_page_config(page_title="TomatoCare - Deteksi Penyakit Daun Tomat", page_icon="🍅", layout="wide")


# --------------------------------------------------------------------------- Basis pengetahuan
# Ringkasan disusun dari sumber extension universitas yang tercantum pada tiap kelas.
# Ini bukan keluaran model.
KB = {
    "bacterial_spot": dict(
        nama="Bercak Bakteri", en="Bacterial spot", status="bad",
        ringkasan="Penyakit akibat bakteri Xanthomonas yang membentuk bercak kecil pada daun dan menyebar cepat saat daun basah dan lembap.",
        gejala=[
            "Bercak awal berwarna kuning atau hijau muda, lalu menjadi hitam atau coklat tua.",
            "Bercak tua berwarna hitam, sedikit menonjol, dengan diameter hingga sekitar 7 mm.",
            "Area basah (water-soaked) muncul lebih dulu pada daun tua; bercak besar dapat terbentuk di tepi daun.",
            "Pada bibit, serangan berat dapat merontokkan sebagian besar daun.",
        ],
        penanganan=[
            "Bersihkan sisa tanaman, tomat liar (volunteer), dan gulma inang seperti terung-terungan liar.",
            "Hindari penyiraman dari atas (sprinkler) agar daun tidak basah.",
            "Jauhkan tumpukan tanaman afkir dari area tanam.",
            "Tanyakan ke penyuluh soal bakterisida berbasis tembaga; sifatnya hanya melindungi sebelum infeksi terjadi.",
        ],
        pencegahan=[
            "Gunakan benih dan bibit yang bebas penyakit.",
            "Lakukan rotasi dengan tanaman non-inang.",
            "Kurangi kelembapan dan waktu daun basah.",
        ],
        kondisi="Bakteri bertahan di sisa tanaman, tomat liar, dan gulma; menyebar lewat benih, bibit, serta percikan air hujan atau sprinkler.",
        sumber=[("UC IPM - Bacterial spot, Tomato Pest Management Guidelines", "https://ipm.ucanr.edu/agriculture/tomato/bacterial-spot/")],
    ),
    "early_blight": dict(
        nama="Hawar Daun Dini", en="Early blight", status="bad",
        ringkasan="Penyakit jamur Alternaria solani yang menimbulkan bercak berpola cincin dan biasanya dimulai dari daun tua.",
        gejala=[
            "Bercak kecil hitam atau coklat, diameter sekitar 6-12 mm.",
            "Lesi tampak seperti kulit (leathery) dengan pola cincin konsentris.",
            "Daun tua terserang lebih dulu.",
        ],
        penanganan=[
            "Buang gulma terung-terungan serta tomat atau kentang liar di sekitar tanaman.",
            "Lakukan rotasi agar sisa tanaman terinfeksi sempat terurai.",
            "Pangkas daun bawah yang bergejala dan jauhkan dari lahan.",
            "Jika kondisi mendukung dan gejala pertama muncul, konsultasikan penggunaan fungisida ke penyuluh.",
        ],
        pencegahan=[
            "Sanitasi lahan dan kendalikan gulma inang.",
            "Rotasi tanaman secara teratur.",
            "Kurangi waktu daun basah, karena spora butuh air bebas untuk berkecambah.",
        ],
        kondisi="Berkembang pada cuaca sejuk dan lembap beberapa hari setelah hujan; berhenti saat panas dan kering. Spora menyebar lewat angin dan percikan air.",
        sumber=[("UC IPM - Early blight, Tomato Pest Management Guidelines", "https://ipm.ucanr.edu/agriculture/tomato/early-blight/")],
    ),
    "healthy": dict(
        nama="Daun Sehat", en="Healthy leaf", status="ok",
        ringkasan="Kelas pembanding: daun tomat tanpa tanda penyakit yang dikenali model.",
        gejala=[
            "Warna hijau merata tanpa bercak, belang, atau area menguning.",
            "Permukaan daun tidak berjamur, tidak berjaring halus, dan tidak ada titik-titik kecil.",
            "Bentuk daun normal, tidak menggulung atau mengeriput.",
        ],
        penanganan=[
            "Lanjutkan perawatan rutin dengan penyiraman yang seimbang.",
            "Periksa daun secara berkala, termasuk sisi bawahnya.",
            "Jaga kebersihan lahan dan buang daun tua yang rusak.",
        ],
        pencegahan=[
            "Atur jarak tanam agar sirkulasi udara baik.",
            "Siram di pangkal tanaman, bukan di daun.",
            "Gunakan bibit sehat dan lakukan rotasi tanaman.",
        ],
        kondisi="Hasil 'sehat' hanya berarti model tidak menemukan ciri penyakit pada foto tersebut.",
        sumber=[],
    ),
    "late_blight": dict(
        nama="Hawar Daun Lambat", en="Late blight", status="bad",
        ringkasan="Penyakit Phytophthora infestans yang dapat menghanguskan daun dalam waktu singkat saat cuaca sejuk dan basah.",
        gejala=[
            "Bercak coklat tua besar dengan tepi hijau keabuan yang tidak dibatasi tulang daun.",
            "Infeksi menjalar ke anak daun dan tangkai sehingga daun mengering kecoklatan.",
            "Saat sangat lembap, tumbuh lapisan jamur putih tipis seperti bubuk.",
            "Pada cuaca sejuk dan basah, tanaman tampak layu seperti terkena embun beku.",
        ],
        penanganan=[
            "Pantau rutin dan segera buang daun yang sakit.",
            "Cabut tanaman terinfeksi agar tidak menulari tanaman lain.",
            "Siram pagi hari lewat irigasi tetes dan jaga daun tetap kering.",
            "Beri ajir dan jarak tanam agar udara mengalir; hubungi penyuluh bila dicurigai late blight.",
        ],
        pencegahan=[
            "Rotasi 3-4 tahun dengan tanaman di luar keluarga terung-terungan.",
            "Periksa bibit sebelum ditanam dan kendalikan kentang liar.",
            "Pilih varietas tahan (tetap dapat bergejala saat kondisi sangat mendukung).",
        ],
        kondisi="Sangat cepat pada cuaca sejuk (sekitar 16-21 °C) dan lembap; spora mudah terbawa udara. Hari panas dan kering dapat menghentikan penyebarannya.",
        sumber=[("University of Minnesota Extension - Late blight", "https://extension.umn.edu/diseases/late-blight")],
    ),
    "leaf_mold": dict(
        nama="Jamur Daun", en="Leaf mold", status="bad",
        ringkasan="Penyakit jamur yang umum di rumah kaca atau lingkungan sangat lembap, dimulai dari daun bagian bawah.",
        gejala=[
            "Bercak hijau muda hingga kuning pada daun, muncul sekitar seminggu setelah infeksi.",
            "Pada bercak tumbuh lapisan spora hijau zaitun yang kemudian menjadi nekrotik (mati).",
            "Dimulai dari daun bawah lalu naik ke atas hingga daun gugur.",
            "Dapat tertukar dengan gejala kekurangan magnesium.",
        ],
        penanganan=[
            "Buang tanaman sakit beserta tanaman di sekitarnya dan musnahkan.",
            "Sterilkan peralatan kerja.",
            "Turunkan kelembapan dan perbaiki ventilasi, terutama di rumah kaca atau tunnel.",
            "Lakukan rotasi tanaman; pindahkan high tunnel secara berkala bila memungkinkan.",
        ],
        pencegahan=[
            "Tanam varietas tahan.",
            "Gunakan benih bersih dari sumber terpercaya.",
            "Jaga kelembapan di bawah sekitar 85%.",
        ],
        kondisi="Kelembapan relatif di atas sekitar 85% memicu spora berkecambah. Menyebar lewat angin, percikan air, alat, dan pekerja; bertahan di sisa tanaman dan dapat terbawa benih.",
        sumber=[("Cornell Vegetable Program - Tomato leaf mold", "https://vegetables.cornell.edu/crops/tomatoes/tomato-leaf-mold")],
    ),
    "mosaic_virus": dict(
        nama="Virus Mosaik", en="Mosaic virus", status="bad",
        ringkasan="Infeksi virus (ToMV/TMV) yang membuat daun belang dan cacat; tidak dapat diobati sehingga fokusnya pada sanitasi.",
        gejala=[
            "Daun belang berpola mosaik: bercak terang dan gelap bergantian.",
            "Tanaman kerdil dengan klorosis, terutama pada pucuk muda.",
            "Muncul bercak atau garis kuning dan daun berbentuk tidak normal.",
        ],
        penanganan=[
            "Cabut dan musnahkan tanaman terinfeksi beserta sisa daun dan tanah terkontaminasi.",
            "Sanitasi alat dan permukaan kerja; hindari menyentuh tanaman sehat setelah tanaman sakit.",
            "Kendalikan gulma yang dapat menjadi inang virus.",
            "Rotasi dengan tanaman non-inang atau yang tahan.",
        ],
        pencegahan=[
            "Pilih varietas tahan (misalnya yang membawa gen Tm-1, Tm-2, atau Tm-2²).",
            "Gunakan bibit dan benih yang sehat.",
            "Jaga kebersihan tangan dan alat setiap kali bekerja.",
        ],
        kondisi="Menular lewat bibit, benih, alat, getah, dan terutama tangan pekerja; jarang oleh serangga. Dapat bertahan di sisa daun dan akar hingga dua tahun di tanah kering.",
        sumber=[("NC State Extension - Tobamoviruses that affect tomato", "https://content.ces.ncsu.edu/tobamoviruses-that-affect-tomato-tmv-tomv-tobrfv")],
    ),
    "septoria_spot": dict(
        nama="Bercak Septoria", en="Septoria leaf spot", status="bad",
        ringkasan="Penyakit jamur Septoria lycopersici yang membentuk banyak bercak bulat kecil, dimulai dari daun bawah.",
        gejala=[
            "Bercak bulat kecil (kurang dari sekitar 3 mm) berwarna tan hingga abu-abu, awalnya pada daun bawah.",
            "Tepi bercak coklat tua, kadang ada halo kuning, dan titik hitam kecil di tengah.",
            "Sisi bawah daun dapat tampak lebih gelap atau basah.",
            "Bercak menyatu sehingga seluruh daun bisa mengering.",
        ],
        penanganan=[
            "Rotasi minimal dua tahun, kendalikan gulma inang, dan buang sisa tanaman.",
            "Kurangi waktu daun basah: beri ajir untuk sirkulasi udara dan mulsa agar tanah tidak terpercik ke daun.",
            "Hindari bekerja di kebun saat daun basah dan bersihkan alat.",
            "Pantau sering dan buang tanaman terinfeksi; fungisida pencegahan hanya melindungi sebelum infeksi.",
        ],
        pencegahan=[
            "Sanitasi sisa tanaman setelah panen.",
            "Gunakan mulsa dan ajir.",
            "Rotasi tanaman dan kendalikan gulma seperti horsenettle.",
        ],
        kondisi="Cuaca hangat, lembap, dan banyak hujan. Jamur bertahan di sisa tomat dan gulma; spora menyebar lewat percikan hujan, orang, atau alat saat daun basah.",
        sumber=[("NC State Extension - Septoria leaf spot of tomato", "https://content.ces.ncsu.edu/septoria-leaf-spot-of-tomato")],
    ),
    "spotted_spider_mites": dict(
        nama="Tungau Laba-laba", en="Spider mites", status="bad",
        ringkasan="Hama tungau kecil yang mengisap cairan daun; berkembang cepat pada cuaca hangat dan kering.",
        gejala=[
            "Bintik halus putih hingga kuning (stippling) pada daun.",
            "Daun menjadi coklat, mengering, dan kadang menggulung.",
            "Jaring halus di sisi bawah daun saat populasi tinggi.",
            "Sisi bawah daun menguning atau tampak perunggu, daun rontok, buah dapat terkena sengatan matahari.",
        ],
        penanganan=[
            "Periksa sisi bawah daun secara rutin, terutama pada tanaman baru.",
            "Semprot air bertekanan kuat untuk menjatuhkan tungau.",
            "Dorong musuh alami seperti kumbang kubah (lady beetle) dan lacewing.",
            "Sabun atau minyak hortikultura perlu kontak langsung dan diulang; akarisida hanya bila perlu, ikuti label.",
        ],
        pencegahan=[
            "Periksa tanaman baru sebelum dimasukkan ke area tanam.",
            "Lindungi musuh alami.",
            "Pantau saat cuaca panas dan kering.",
        ],
        kondisi="Suka cuaca hangat (di atas sekitar 27 °C) dan kering; struktur terlindung yang menghalangi hujan memperburuknya.",
        sumber=[("UConn IPM - Tomato: spider mites", "https://ipm.cahnr.uconn.edu/tomato-spider-mites/")],
    ),
    "target_spot": dict(
        nama="Bercak Target", en="Target spot", status="bad",
        ringkasan="Penyakit jamur Corynespora cassiicola dengan bercak berlingkar menyerupai papan sasaran.",
        gejala=[
            "Lesi awal berupa titik coklat tua kecil yang mirip bercak bakteri.",
            "Lesi besar berpusat coklat muda hingga abu-abu dengan cincin konsentris gelap, kadang berhalo kuning.",
            "Lesi menyatu sehingga daun mengering dan gugur lebih awal.",
            "Dapat tertukar dengan hawar daun dini.",
        ],
        penanganan=[
            "Bersihkan gulma (terutama terung-terungan), tomat liar, dan sisa tanaman.",
            "Mulai dari bibit yang sehat.",
            "Rotasi dengan tanaman di luar keluarga terung-terungan.",
            "Belum ada varietas komersial yang tahan, jadi kendali bergantung pada fungisida pelindung yang tepat waktu; tanyakan ke penyuluh.",
        ],
        pencegahan=[
            "Jaga kanopi tidak terlalu rapat agar tidak menahan kelembapan.",
            "Sanitasi gulma dan sisa tanaman.",
            "Rotasi tanaman.",
        ],
        kondisi="Suhu hangat (sekitar 28-32 °C) dengan kelembapan tinggi dan daun terus-menerus basah. Spora menyebar lewat angin dan hujan; infeksi sering mulai di dalam kanopi tanpa terlihat.",
        sumber=[("UF/IFAS EDIS - Target spot of tomato (PP351)", "https://ask.ifas.ufl.edu/publication/pp351")],
    ),
    "yellow_leaf_curl": dict(
        nama="Virus Keriting Kuning", en="Yellow leaf curl", status="bad",
        ringkasan="Infeksi TYLCV yang ditularkan kutu kebul; menyebabkan daun menguning, mengeriting, dan hasil panen turun tajam.",
        gejala=[
            "Daun muda menguning, terutama di antara tulang daun dan tepi daun.",
            "Daun menggulung ke atas atau ke bawah dan tampak keriting.",
            "Tanaman kerdil dan rimbun karena ruas memendek.",
            "Bunga rontok sehingga hasil menurun.",
        ],
        penanganan=[
            "Cabut dan musnahkan tanaman terinfeksi.",
            "Pantau kutu kebul dengan perangkap lengket kuning atau putih.",
            "Gunakan mulsa reflektif; di rumah kaca pasang kasa pelindung kutu kebul.",
            "Insektisida hanya bila perlu, dirotasi dan sesuai anjuran penyuluh.",
        ],
        pencegahan=[
            "Pilih kultivar tahan (kurang efektif bila infeksi terjadi sangat dini).",
            "Beli bibit sehat; bibit tanpa gejala pun dapat membawa virus.",
            "Jauhkan dari lahan tomat, cabai, atau kacang lain dan lakukan rotasi.",
        ],
        kondisi="Ditularkan kutu kebul (Bemisia tabaci) yang bisa membawa virus setelah makan 15-30 menit dan menyebarkannya hingga berminggu-minggu. Benih bukan jalur penularan yang berarti.",
        sumber=[("NC State Extension - Tomato yellow leaf curl virus", "https://content.ces.ncsu.edu/tomato-yellow-leaf-curl-virus")],
    ),
}


def kb_for(label: str) -> dict:
    if label in KB:
        return KB[label]
    return dict(
        nama=label.replace("_", " ").title(), en=label, status="bad",
        ringkasan="Kelas hasil deteksi model.", gejala=[], penanganan=[], pencegahan=[], kondisi="", sumber=[],
    )


# --------------------------------------------------------------------------- Tema
LIGHT = {
    "bg": "#f4f8f3", "card": "#ffffff", "ink": "#123a25", "text": "#2b3a31", "muted": "#62786a", "line": "#e1eae2",
    "g950": "#0b2f1c", "g900": "#0f3d25", "g800": "#14502f", "g700": "#1b6a3f", "g600": "#2c8a54", "g100": "#e3f2e6", "g50": "#f0f7f1",
    "lime": "#b6e05a", "pill": "#eaf1ec", "amber": "#c98a12",
    "blue_bg": "#eaf2fc", "blue_ink": "#2b4f9e", "amber_bg": "#fff7e1", "amber_ink": "#7a5a05",
    "red_bg": "#fdeceb", "red_ink": "#b23a2b", "shadow": "0 1px 2px rgba(15,61,37,.05), 0 8px 22px rgba(15,61,37,.06)",
    "code_bg": "#f1f5f0", "side_a": "#0f4228", "side_b": "#0a2c1a",
}
DARK = {
    "bg": "#0d1812", "card": "#14241b", "ink": "#e6f2ea", "text": "#cfe0d4", "muted": "#93ab9b", "line": "#223629",
    "g950": "#071a10", "g900": "#bfe5cb", "g800": "#8fd9ac", "g700": "#8fd9ac", "g600": "#3f9b63", "g100": "#1c3626", "g50": "#162a1e",
    "lime": "#b6e05a", "pill": "#1a2d22", "amber": "#e0a83a",
    "blue_bg": "#172a45", "blue_ink": "#a9c4f5", "amber_bg": "#33290f", "amber_ink": "#f3d98a",
    "red_bg": "#3a1f1b", "red_ink": "#ff9c8c", "shadow": "0 1px 2px rgba(0,0,0,.3), 0 8px 22px rgba(0,0,0,.25)",
    "code_bg": "#101d16", "side_a": "#0c2e1c", "side_b": "#071a10",
}

BASE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@500;600;700;800&display=swap');
html, body, .stApp { font-family: 'Source Sans 3','Source Sans Pro',system-ui,sans-serif; }
.stApp { background: var(--bg); color: var(--text); }
#MainMenu, footer { visibility:hidden; }
header[data-testid="stHeader"] { background:transparent; }
[data-testid="stToolbar"], [data-testid="stDecoration"] { visibility:hidden; }
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] { visibility:visible; }
[data-testid="stExpandSidebarButton"] *, [data-testid="stSidebarCollapsedControl"] * { color:var(--g800) !important; }
.block-container { padding-top:2.2rem; padding-bottom:2rem; max-width:1180px; }
[data-testid="stSidebarNav"] { display:none; }

/* ---------- teks bawaan mengikuti tema ---------- */
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li { color: var(--text); }
[data-testid="stWidgetLabel"] *, [data-testid="stMetricLabel"] *, [data-testid="stMetricValue"],
[data-testid="stExpander"] summary *, label { color: var(--text); }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color: var(--muted); }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"], [data-testid="stSidebarContent"], [data-testid="stSidebarUserContent"] {
  background: linear-gradient(180deg, var(--side_a) 0%, var(--side_b) 100%) !important; }
[data-testid="stSidebar"] { min-width:300px !important; max-width:300px !important; width:300px !important; border-right:0; }
[data-testid="stSidebarUserContent"] { padding: 1.4rem 1rem 1rem; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#e4f1e7; }
[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] * , [data-testid="stSidebar"] button svg { color:#cfe6d6; fill:#cfe6d6; }
.brand { display:flex; align-items:center; gap:.8rem; margin:.4rem .3rem 1.2rem; }
.brand .logo { width:42px; height:42px; border-radius:12px; background:linear-gradient(135deg,#59b86b,#2c8a54);
  display:flex; align-items:center; justify-content:center; color:#fff; font-size:1.3rem; box-shadow:0 4px 12px rgba(0,0,0,.25); }
.brand .name { font-family:Manrope,sans-serif; font-weight:800; font-size:1.35rem; color:#fff; line-height:1.1; }
.brand .tag { font-size:.62rem; letter-spacing:.16em; color:#9cc5a8; font-weight:700; }
.mcard { display:flex; align-items:center; gap:.8rem; padding:.8rem .9rem; border-radius:16px;
  background:rgba(255,255,255,.07); border:1px solid rgba(255,255,255,.1); margin-bottom:1.2rem; }
.mcard .av { width:40px; height:40px; border-radius:50%; background:var(--lime); color:#173b1f; font-weight:800;
  display:flex; align-items:center; justify-content:center; font-size:1.2rem; }
.mcard .n { font-family:Manrope,sans-serif; font-weight:800; color:#fff; font-size:.92rem; }
.mcard .r { color:var(--lime); font-size:.74rem; font-weight:600; }
.menu-label { font-size:.66rem; letter-spacing:.16em; font-weight:800; color:#8fb79b; margin:.2rem .4rem .5rem; }
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] { justify-content:center; border-radius:12px; padding:.72rem 1rem;
  border:1px solid transparent; margin-bottom:.35rem; transition:background .15s; }
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] * { color:#e4f1e7 !important; font-weight:600; font-size:.95rem; }
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]:hover { background:rgba(255,255,255,.07); }
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"][aria-current="page"] { background:rgba(182,224,90,.14); border-color:rgba(182,224,90,.38); }
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"][aria-current="page"] * { color:#fff !important; font-weight:800; }
[data-testid="stMain"] [data-testid="stPageLink-NavLink"] { justify-content:center; border-radius:12px; padding:.7rem 1rem; font-weight:800;
  background:var(--card); border:1px solid var(--line); box-shadow:var(--shadow); }
[data-testid="stMain"] [data-testid="stPageLink-NavLink"] * { color:var(--g800) !important; font-weight:800; }
[data-testid="stMain"] [data-testid="stPageLink-NavLink"]:hover { border-color:var(--g600); }
.side-sep { height:1px; background:rgba(255,255,255,.12); margin:1rem .3rem; }
.side-foot { font-size:.72rem; color:#8fb79b; line-height:1.6; margin:1rem .4rem; }
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] *, [data-testid="stSidebar"] label * { color:#e4f1e7 !important; }

/* ---------- header halaman ---------- */
.phead { display:flex; justify-content:space-between; align-items:flex-start; gap:1rem; margin-bottom:1.4rem; }
.crumb { font-size:.78rem; color:var(--muted); margin-bottom:.15rem; }
.crumb b { color:var(--g700); }
.ptitle { font-family:Manrope,sans-serif; font-weight:800; font-size:1.95rem; color:var(--ink); line-height:1.2; }
.psub { color:var(--muted); margin-top:.3rem; font-size:.98rem; max-width:760px; }
.rolepill { display:inline-flex; align-items:center; gap:.45rem; background:var(--card); border-radius:999px; padding:.45rem .9rem;
  font-weight:700; font-size:.78rem; color:var(--g800); box-shadow:var(--shadow); white-space:nowrap; }
.rolepill .dot { width:9px; height:9px; border-radius:50%; background:#8ed14b; }
.h2 { font-family:Manrope,sans-serif; font-weight:800; font-size:1.28rem; color:var(--ink); margin:1.4rem 0 .25rem; }
.cap { color:var(--muted); font-size:.9rem; margin-bottom:.8rem; }
.sec { font-size:.7rem; letter-spacing:.14em; font-weight:800; color:var(--g600); text-transform:uppercase; margin:.2rem 0 .6rem; }
.footer { text-align:center; color:var(--muted); font-size:.78rem; margin-top:3rem; line-height:1.7; }
.footer b { color:var(--g700); }

/* ---------- kartu ---------- */
.card { background:var(--card); border:1px solid var(--line); border-radius:16px; padding:1.1rem 1.2rem; box-shadow:var(--shadow); }
.card.dashed { border-style:dashed; box-shadow:none; }
div[data-testid="stVerticalBlockBorderWrapper"] { background:var(--card); border-radius:16px !important;
  border:1px solid var(--line) !important; box-shadow:var(--shadow); }
.empty { text-align:center; padding:2.2rem 1rem; color:var(--muted); }
.empty .ic { width:56px; height:56px; border-radius:16px; background:var(--g100); color:var(--g700); display:inline-flex;
  align-items:center; justify-content:center; margin-bottom:.9rem; }
.empty .ic svg { width:28px; height:28px; }
.empty b { display:block; color:var(--ink); font-family:Manrope,sans-serif; font-size:1.02rem; margin-bottom:.5rem; }
.empty span { display:block; max-width:420px; margin:0 auto; font-size:.9rem; }

/* tile statistik */
.tile { display:flex; gap:.9rem; align-items:center; background:var(--card); border:1px solid var(--line); border-radius:16px;
  padding:1rem 1.1rem; box-shadow:var(--shadow); height:100%; }
.tile .ti { width:42px; height:42px; flex:none; border-radius:12px; background:var(--g100); color:var(--g700);
  display:flex; align-items:center; justify-content:center; }
.tile .ti svg { width:21px; height:21px; }
.tile .tl { font-size:.66rem; letter-spacing:.12em; font-weight:800; color:var(--muted); text-transform:uppercase; }
.tile .tv { font-family:Manrope,sans-serif; font-weight:800; font-size:1.6rem; color:var(--g800); line-height:1.15; }
.tile .tc { font-size:.76rem; color:var(--muted); }
.tilegrid { display:grid; grid-template-columns:repeat(4,1fr); gap:1rem; margin:.6rem 0 .4rem; }
.tilegrid.c3 { grid-template-columns:repeat(3,1fr); }
.tilegrid.c2 { grid-template-columns:repeat(2,1fr); }

/* hero */
.hero { display:grid; grid-template-columns:1.35fr 1fr; gap:1.6rem; align-items:center; padding:2rem 2.2rem; border-radius:22px;
  background:linear-gradient(120deg,#0f4a2d 0%,#1d6f45 55%,#3b8f4f 100%); box-shadow:0 14px 34px rgba(15,61,37,.25); }
.hero .eyebrow { font-size:.68rem; letter-spacing:.16em; font-weight:800; color:var(--lime); }
.hero h2 { font-family:Manrope,sans-serif; font-weight:800; font-size:2rem; color:#fff !important; line-height:1.2; margin:.6rem 0 .8rem; padding:0; }
.hero p { color:rgba(255,255,255,.88) !important; font-size:.98rem; margin:0; }
.hero .glass { display:grid; grid-template-columns:1fr 1fr; gap:.8rem; }
.hero .g { background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.2); border-radius:14px; padding:.9rem 1rem; }
.hero .g b { display:block; font-family:Manrope,sans-serif; font-size:1.55rem; color:#fff; line-height:1.15; }
.hero .g span { font-size:.74rem; color:rgba(255,255,255,.82); }
.hero.slim { grid-template-columns:1.6fr 1fr; padding:1.7rem 2rem; }
.hero.slim h2 { font-size:1.55rem; }

/* langkah */
.stepcard { background:var(--card); border:1px solid var(--line); border-radius:16px; padding:1.1rem 1.2rem; box-shadow:var(--shadow); height:100%; }
.stepcard .no { width:28px; height:28px; border-radius:50%; background:var(--g800); color:#fff; font-weight:800; font-size:.85rem;
  display:inline-flex; align-items:center; justify-content:center; margin-bottom:.7rem; }
.stepcard .ti { width:42px; height:42px; border-radius:12px; background:var(--g100); color:var(--g700); display:flex; align-items:center; justify-content:center; margin-bottom:.7rem; }
.stepcard .ti svg { width:21px; height:21px; }
.stepcard b { display:block; font-family:Manrope,sans-serif; color:var(--ink); margin-bottom:.25rem; }
.stepcard span { color:var(--muted); font-size:.88rem; }
.cols { display:grid; gap:1rem; }
.cols.c3 { grid-template-columns:repeat(3,1fr); }
.cols.c2 { grid-template-columns:repeat(2,1fr); }
.cols.c5 { grid-template-columns:repeat(5,1fr); }
.mini { text-align:center; }
.mini .no { margin-bottom:.5rem; }
.mini b { font-size:.9rem; }
.mini span { font-size:.78rem; display:block; }

/* daftar centang */
ul.checks { list-style:none; padding:0; margin:.4rem 0 0; }
ul.checks li { display:flex; gap:.7rem; align-items:flex-start; color:var(--text); font-size:.92rem; margin:.55rem 0; }
ul.checks li i { flex:none; width:22px; height:22px; border-radius:50%; background:var(--g100); color:var(--g700); font-style:normal;
  font-size:.74rem; font-weight:800; display:inline-flex; align-items:center; justify-content:center; margin-top:1px; }
ul.checks.warn li i { background:var(--amber_bg); color:var(--amber); }
.ctitle { font-family:Manrope,sans-serif; font-weight:800; color:var(--ink); font-size:1rem; }
ul.dots { padding-left:1.1rem; margin:.3rem 0 0; }
ul.dots li { margin:.45rem 0; color:var(--text); font-size:.93rem; }
ul.dots li::marker { color:var(--g600); }

/* banner */
.banner { border-radius:12px; padding:.9rem 1.1rem; font-size:.95rem; margin:1rem 0; }
.banner.blue { background:var(--blue_bg); color:var(--blue_ink); }
.banner.amber { background:var(--amber_bg); color:var(--amber_ink); }
.banner b { color:inherit; }

/* galeri */
.gal img { width:100%; height:150px; object-fit:cover; border-radius:12px; display:block; }
.gal .k { font-size:.64rem; letter-spacing:.12em; font-weight:800; color:var(--g600); margin:.7rem 0 .2rem; text-transform:uppercase; }
.gal .n { font-family:Manrope,sans-serif; font-weight:800; color:var(--ink); }
.gal .d { font-size:.86rem; color:var(--muted); margin:.3rem 0 .4rem; display:-webkit-box; -webkit-line-clamp:3; -webkit-box-orient:vertical; overflow:hidden; min-height:3.9em; }

/* panduan */
.guide { display:grid; grid-template-columns:minmax(0,.9fr) minmax(0,1.3fr); gap:1.6rem; }
.guide img { width:100%; border-radius:14px; display:block; }
.guide .imgcap { text-align:center; color:var(--muted); font-size:.82rem; margin-top:.5rem; }
.guide .name { font-family:Manrope,sans-serif; font-weight:800; font-size:1.4rem; color:var(--ink); margin:.1rem 0 .6rem; }
.pair { display:grid; grid-template-columns:1fr 1fr; gap:1rem; margin-top:1.2rem; align-items:start; }
.pair .card { box-shadow:none; }

/* timeline */
.tl { position:relative; margin-top:.8rem; }
.tl .row { display:grid; grid-template-columns:44px 1fr; gap:.9rem; margin-bottom:.8rem; position:relative; }
.tl .row:not(:last-child)::before { content:""; position:absolute; left:20px; top:40px; bottom:-14px; width:2px; background:var(--line); }
.tl .no { width:38px; height:38px; border-radius:50%; background:var(--g800); color:#fff; font-family:Manrope,sans-serif; font-weight:800;
  display:flex; align-items:center; justify-content:center; z-index:1; }
.tl .box { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:.9rem 1.1rem; box-shadow:var(--shadow); }
.tl .box b { font-family:Manrope,sans-serif; color:var(--ink); font-size:.98rem; }
.tl .box p { color:var(--muted); font-size:.88rem; margin:.3rem 0 .55rem; }
.chip { display:inline-block; font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:.74rem; background:var(--g50);
  color:var(--g800); border:1px solid var(--line); padding:.15rem .55rem; border-radius:7px; margin:0 .3rem .3rem 0; }

/* tabel */
table.tbl { width:100%; border-collapse:separate; border-spacing:0; font-size:.88rem; background:var(--card); border:1px solid var(--line);
  border-radius:14px; overflow:hidden; box-shadow:var(--shadow); }
table.tbl th { background:var(--g50); color:var(--muted); text-align:left; padding:.7rem .9rem; font-size:.68rem; letter-spacing:.12em; text-transform:uppercase; font-weight:800; }
table.tbl td { padding:.62rem .9rem; border-top:1px solid var(--line); color:var(--text); }
table.tbl td.num, table.tbl th.num { text-align:right; }
.tblwrap { overflow-x:auto; }

/* hasil deteksi */
.result { border-radius:16px; padding:1.1rem 1.3rem; border:1px solid var(--line); background:var(--card); box-shadow:var(--shadow); margin:.9rem 0; }
.result.ok { background:var(--g100); border-color:#b7dcc3; }
.result.bad { background:var(--red_bg); border-color:rgba(178,58,43,.25); }
.result .lbl { font-size:.68rem; letter-spacing:.14em; font-weight:800; color:var(--muted); }
.result .val { font-family:Manrope,sans-serif; font-weight:800; font-size:1.55rem; color:var(--ink); line-height:1.2; margin:.2rem 0; }
.result .sub { color:var(--muted); font-size:.9rem; }
.badge { display:inline-block; font-size:.7rem; font-weight:800; padding:.18rem .65rem; border-radius:999px; margin-left:.5rem; vertical-align:middle; }
.badge.hi { background:#d4f0dc; color:#1b6a3f; } .badge.mid { background:#fff0c9; color:#7a5a05; } .badge.lo { background:#fbd9d5; color:#b23a2b; }
.det { border:1px solid var(--line); border-radius:14px; padding:.8rem 1rem; margin-bottom:.55rem; background:var(--card); }
.det-head { display:flex; justify-content:space-between; align-items:center; gap:.6rem; }
.det-name { font-weight:800; color:var(--ink); font-family:Manrope,sans-serif; }
.pill { font-size:.7rem; font-weight:800; padding:.15rem .6rem; border-radius:999px; }
.pill.ok { background:var(--g100); color:var(--g700); } .pill.bad { background:var(--red_bg); color:var(--red_ink); }
.det-desc { font-size:.84rem; color:var(--muted); margin:.3rem 0 .5rem; }
.bar { height:8px; background:var(--line); border-radius:99px; overflow:hidden; }
.bar > span { display:block; height:100%; border-radius:99px; }
.bar.ok > span { background:linear-gradient(90deg,#4fa56f,#2f7d4f); } .bar.bad > span { background:linear-gradient(90deg,#e57a6a,#c8402f); }
.conf { font-size:.8rem; font-weight:800; color:var(--ink); }

/* radio sebagai pill */
div[role="radiogroup"] { background:var(--pill); border-radius:14px; padding:.35rem; gap:.25rem; flex-wrap:wrap; display:flex; }
div[role="radiogroup"] > label { border-radius:10px; padding:.45rem .9rem; margin:0; }
div[role="radiogroup"] > label:has(input:checked) { background:var(--card); box-shadow:0 1px 4px rgba(0,0,0,.12); }
div[role="radiogroup"] > label p { font-weight:700; font-size:.9rem; }

/* tabs */
.stTabs [data-baseweb="tab-list"] { gap:1.4rem; border-bottom:1px solid var(--line); }
.stTabs [data-baseweb="tab"] { padding:.6rem 0; background:transparent; }
.stTabs [data-baseweb="tab"] * { color:var(--text); font-weight:600; }
.stTabs [aria-selected="true"] * { color:var(--g600); }
.stTabs [data-baseweb="tab-highlight"] { background:var(--g600); }

/* widget */
[data-testid="stFileUploaderDropzone"] { background:var(--card); border:1.5px dashed #b7d0bd; border-radius:14px; padding:1.1rem; }
[data-testid="stFileUploaderDropzone"]:hover { border-color:var(--g600); }
[data-testid="stFileUploaderDropzone"] * { color:var(--text); }
[data-testid="stFileUploaderDropzone"] button { border-radius:10px; border:1px solid var(--line); background:var(--card); font-weight:600; }
[data-testid="stFileChip"] { background:var(--g50) !important; border-radius:10px; }
[data-testid="stFileChip"] * { color:var(--text) !important; }
[data-testid="stCameraInput"] video, [data-testid="stCameraInput"] img { border-radius:14px; }
.stButton > button[kind="primary"] { background:var(--g800); border:none; border-radius:12px; padding:.7rem 1rem; font-weight:800;
  box-shadow:0 6px 16px rgba(20,80,47,.28); }
.stButton > button[kind="primary"] * { color:#fff; }
.stButton > button[kind="primary"]:hover { filter:brightness(1.12); }
.stDownloadButton > button, .stButton > button[kind="secondary"] { border-radius:10px; border:1px solid var(--line); background:var(--card); font-weight:700; }
.stDownloadButton > button *, .stButton > button[kind="secondary"] * { color:var(--ink); }
[data-testid="stImage"] img { border-radius:14px; border:1px solid var(--line); }
[data-testid="stExpander"] { border:1px solid var(--line); border-radius:12px; background:var(--card); }
[data-testid="stCode"], [data-testid="stCode"] pre, [data-testid="stCode"] code { background:var(--code_bg) !important; border-radius:12px; }
[data-testid="stCode"] * { color:var(--text); }

@media (max-width:900px){
  .hero, .hero.slim, .guide, .pair, .cols.c3, .cols.c5, .tilegrid, .tilegrid.c3 { grid-template-columns:1fr; }
  .phead { flex-direction:column; }
}
</style>
"""


def inject_theme(dark: bool):
    pal = DARK if dark else LIGHT
    variables = ";".join(f"--{k}:{v}" for k, v in pal.items())
    st.markdown(f"<style>:root{{{variables}}}</style>" + BASE_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- Helper HTML
def esc(x) -> str:
    return html.escape(str(x))


def md(s: str):
    """Render HTML satu baris (hindari blok kode markdown akibat indentasi/baris kosong)."""
    st.markdown(re.sub(r"\s*\n\s*", " ", s).strip(), unsafe_allow_html=True)


ICONS = {
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "check": '<polyline points="5 12 10 17 19 7"/>',
    "layers": '<polygon points="12 3 3 8 12 13 21 8"/><polyline points="3 12 12 17 21 12"/><polyline points="3 16 12 21 21 16"/>',
    "chart": '<line x1="6" y1="20" x2="6" y2="11"/><line x1="12" y1="20" x2="12" y2="5"/><line x1="18" y1="20" x2="18" y2="14"/>',
    "chip": '<rect x="6" y="6" width="12" height="12" rx="2"/><rect x="10" y="10" width="4" height="4"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
    "leaf": '<path d="M5 19C5 10 10 4 20 4c0 10-6 15-15 15z"/><path d="M5 19c3-5 6-8 10-10"/>',
    "box": '<path d="M21 8l-9-5-9 5v8l9 5 9-5z"/><path d="M3 8l9 5 9-5M12 13v8"/>',
}


def icon(name: str) -> str:
    return f'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>'


def tile(ic, label, value, caption=""):
    cap = f'<div class="tc">{esc(caption)}</div>' if caption else ""
    return (f'<div class="tile"><div class="ti">{icon(ic)}</div><div><div class="tl">{esc(label)}</div>'
            f'<div class="tv">{esc(value)}</div>{cap}</div></div>')


def tiles(items, cols=4):
    cls = "" if cols == 4 else f" c{cols}"
    md(f'<div class="tilegrid{cls}">' + "".join(tile(*i) for i in items) + "</div>")


def h2(title, cap=""):
    md(f'<div class="h2">{esc(title)}</div>' + (f'<div class="cap">{esc(cap)}</div>' if cap else ""))


def banner(text, kind="blue"):
    md(f'<div class="banner {kind}">{esc(text)}</div>')


def empty_state(ic, title, text):
    md(f'<div class="card dashed"><div class="empty"><div class="ic">{icon(ic)}</div><b>{esc(title)}</b><span>{esc(text)}</span></div></div>')


def html_table(df: pd.DataFrame, num_cols=()) -> str:
    head = "".join(f'<th class="{"num" if c in num_cols else ""}">{esc(c)}</th>' for c in df.columns)
    body = ""
    for _, row in df.iterrows():
        body += "<tr>" + "".join(f'<td class="{"num" if c in num_cols else ""}">{esc(v)}</td>' for c, v in row.items()) + "</tr>"
    return f'<div class="tblwrap"><table class="tbl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def header(crumb, title, sub):
    md(f'<div class="phead"><div><div class="crumb">{APP_NAME} / <b>{esc(crumb)}</b></div>'
       f'<div class="ptitle">{esc(title)}</div><div class="psub">{esc(sub)}</div></div>'
       f'<div class="rolepill"><span class="dot"></span>Model siap</div></div>')


def footer():
    md(f'<div class="footer"><b>{APP_NAME}</b> · Sistem Deteksi Penyakit Daun Tomat · {esc(TR["arch"])}<br>'
       f'Hasil deteksi merupakan bantuan identifikasi awal, bukan pengganti pemeriksaan ahli pertanian.</div>')


def svg_uri(svg: str) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def leaf_art(label: str) -> str:
    """Ilustrasi skematis daun + pola gejala (bukan foto). Jika assets/<label>.jpg ada, foto itu yang dipakai."""
    for ext in ("jpg", "jpeg", "png", "webp"):
        p = ASSET_DIR / f"{label}.{ext}"
        if p.is_file():
            mime = "jpeg" if ext in ("jpg", "jpeg") else ext
            return f"data:image/{mime};base64," + base64.b64encode(p.read_bytes()).decode()
    rnd = random.Random(label)
    yellow = label == "yellow_leaf_curl"
    a, b = ("#8fb340", "#5f8d2a") if yellow else ("#4f9a45", "#2f6f33")
    parts = []

    def pt(rx=0.78, ry=0.7):
        while True:
            x, y = rnd.uniform(75, 335), rnd.uniform(45, 175)
            if ((x - 205) / (140 * rx)) ** 2 + ((y - 110) / (70 * ry)) ** 2 < 1:
                return x, y

    if label == "bacterial_spot":
        for _ in range(26):
            x, y = pt(); r = rnd.uniform(2, 4.2)
            parts.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{r+3:.1f}" fill="#d9d36a" opacity=".55"/><circle cx="{x:.0f}" cy="{y:.0f}" r="{r:.1f}" fill="#2e2316"/>')
    elif label in ("early_blight", "target_spot"):
        for _ in range(6 if label == "target_spot" else 5):
            x, y = pt(.7, .6); r = rnd.uniform(15, 22)
            halo = '<circle cx="{0:.0f}" cy="{1:.0f}" r="{2:.0f}" fill="#d9d36a" opacity=".5"/>'.format(x, y, r + 6) if label == "target_spot" else ""
            parts.append(halo + f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{r:.0f}" fill="#a77b4a"/>'
                         f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{r*.68:.0f}" fill="none" stroke="#4a2f17" stroke-width="2"/>'
                         f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{r*.38:.0f}" fill="none" stroke="#4a2f17" stroke-width="2"/>'
                         f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{r:.0f}" fill="none" stroke="#4a2f17" stroke-width="1.5"/>')
    elif label == "late_blight":
        for _ in range(3):
            x, y = pt(.6, .55); rx, ry = rnd.uniform(28, 46), rnd.uniform(20, 32)
            parts.append(f'<ellipse cx="{x:.0f}" cy="{y:.0f}" rx="{rx+7:.0f}" ry="{ry+7:.0f}" fill="#8da47a" opacity=".6"/>'
                         f'<ellipse cx="{x:.0f}" cy="{y:.0f}" rx="{rx:.0f}" ry="{ry:.0f}" fill="#4d3a22" opacity=".85"/>')
    elif label == "leaf_mold":
        for _ in range(7):
            x, y = pt(); rx, ry = rnd.uniform(14, 26), rnd.uniform(10, 18)
            parts.append(f'<ellipse cx="{x:.0f}" cy="{y:.0f}" rx="{rx:.0f}" ry="{ry:.0f}" fill="#d7d65a" opacity=".75"/>'
                         f'<ellipse cx="{x:.0f}" cy="{y:.0f}" rx="{rx*.55:.0f}" ry="{ry*.55:.0f}" fill="#7a7a2c" opacity=".7"/>')
    elif label == "mosaic_virus":
        for i in range(22):
            x, y = pt(.85, .85); r = rnd.uniform(10, 22)
            parts.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{r:.0f}" fill="{"#a8d36b" if i % 2 else "#1f5a2a"}" opacity=".6"/>')
    elif label == "septoria_spot":
        for _ in range(44):
            x, y = pt(); r = rnd.uniform(2.6, 5)
            parts.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{r:.1f}" fill="#d8d1b8" stroke="#4b2f1b" stroke-width="1.4"/>')
    elif label == "spotted_spider_mites":
        for _ in range(170):
            x, y = pt(.85, .85)
            parts.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="1.3" fill="#ecea7a"/>')
        parts.append('<path d="M130 120 L200 80 M150 140 L250 90 M190 150 L280 110" stroke="#fff" stroke-width=".8" opacity=".6" fill="none"/>')
    elif yellow:
        parts.append('<path d="M75 110 Q200 205 335 110 Q215 150 75 110Z" fill="#3e5f1c" opacity=".35"/>')
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 410 220">
<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#cfe8c4"/><stop offset="1" stop-color="#8fc58a"/></linearGradient>
<linearGradient id="lf" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{a}"/><stop offset="1" stop-color="{b}"/></linearGradient></defs>
<rect width="410" height="220" fill="url(#bg)"/>
<path d="M50 110 Q205 -20 360 110 Q205 240 50 110Z" fill="url(#lf)"/>
<path d="M50 110 L360 110" stroke="#d9efc6" stroke-width="3" opacity=".8"/>
<g stroke="#d9efc6" stroke-width="1.6" opacity=".55" fill="none"><path d="M120 110 L160 55M170 110 L215 45M230 110 L270 52M120 110 L160 165M170 110 L215 175M230 110 L270 168"/></g>
{''.join(parts)}</svg>'''
    return svg_uri(svg)


def line_chart(title, xs, series, ymin=None, ymax=None, fmt="{:.2f}", w=560, h=300):
    """Grafik garis SVG inline; series = [(nama, nilai, warna_css)]."""
    pl, pr, pt, pb = 50, 14, 16, 46
    iw, ih = w - pl - pr, h - pt - pb
    vals = [v for _, vs, _ in series for v in vs]
    lo = min(vals) if ymin is None else ymin
    hi = max(vals) if ymax is None else ymax
    if hi == lo:
        hi = lo + 1
    if ymin is None:
        lo -= (hi - lo) * 0.05
    if ymax is None:
        hi += (hi - lo) * 0.05
    n = len(xs)
    X = lambda i: pl + (iw * i / (n - 1) if n > 1 else iw / 2)
    Y = lambda v: pt + ih * (1 - (v - lo) / (hi - lo))
    g = []
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        y = Y(v)
        g.append(f'<line x1="{pl}" x2="{w-pr}" y1="{y:.1f}" y2="{y:.1f}" style="stroke:var(--line)"/>'
                 f'<text x="{pl-8}" y="{y+4:.1f}" text-anchor="end" style="fill:var(--muted);font-size:11px">{fmt.format(v)}</text>')
    step = max(1, n // 8)
    for i in range(0, n, step):
        g.append(f'<text x="{X(i):.1f}" y="{pt+ih+18}" text-anchor="middle" style="fill:var(--muted);font-size:11px">{xs[i]}</text>')
    for name, vs, color in series:
        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vs))
        g.append(f'<polyline points="{pts}" fill="none" style="stroke:{color};stroke-width:2.2;stroke-linejoin:round"/>')
        if n <= 30:
            g.extend(f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="3" style="fill:{color}"/>' for i, v in enumerate(vs))
    lx = w / 2 - 62 * len(series)
    for k, (name, _, color) in enumerate(series):
        g.append(f'<rect x="{lx+k*128:.0f}" y="{h-16}" width="14" height="4" rx="2" style="fill:{color}"/>'
                 f'<text x="{lx+k*128+20:.0f}" y="{h-11}" style="fill:var(--text);font-size:12px">{esc(name)}</text>')
    md(f'<div class="card"><div class="cap" style="margin:0 0 .3rem">{esc(title)}</div>'
       f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:auto">{"".join(g)}</svg></div>')


# --------------------------------------------------------------------------- Model & metadata
@st.cache_resource(show_spinner="Memuat model...")
def load_model(path: str):
    return YOLO(path)


def training_info(model) -> dict:
    ck = getattr(model, "ckpt", None) or {}
    args = dict(ck.get("train_args") or {})
    res = ck.get("train_results")
    source = "best.pt"
    if not isinstance(res, dict) or not res:
        res, source = None, ""
        runs = sorted(BASE_DIR.glob("runs/**/results.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
        if runs:
            try:
                df = pd.read_csv(runs[0])
                df.columns = [c.strip() for c in df.columns]
                res = {c: df[c].tolist() for c in df.columns}
                source = f"runs/{runs[0].parent.name}"
            except Exception:
                res = None
    metrics = dict(ck.get("train_metrics") or {})
    best_idx = None
    if res and "metrics/mAP50-95(B)" in res and "metrics/mAP50(B)" in res:
        fit = [0.1 * a + 0.9 * b for a, b in zip(res["metrics/mAP50(B)"], res["metrics/mAP50-95(B)"])]
        best_idx = int(np.argmax(fit))
        if not metrics:
            metrics = {k: v[best_idx] for k, v in res.items() if k.startswith(("metrics/", "val/"))}
    stem = Path(str(args.get("model", "yolo11n"))).stem
    arch = "YOLO" + stem[4:] if stem.lower().startswith("yolo") else stem
    return dict(args=args, res=res, metrics=metrics, best_idx=best_idx, source=source, arch=arch,
                imgsz=int(args.get("imgsz") or 640), version=ck.get("version", ""))


def pct(v):
    return f"{v * 100:.2f}%" if isinstance(v, (int, float)) else "-"


@st.cache_resource(show_spinner=False)
def arch_info(_model, imgsz: int):
    net = _model.model
    layers = list(net.model)
    shapes = {}
    hooks = []

    def mk(i):
        def hook(m, inp, out):
            o = out[0] if isinstance(out, (list, tuple)) and len(out) else out
            shapes[i] = tuple(o.shape[1:]) if hasattr(o, "shape") else None
        return hook

    for l in layers:
        hooks.append(l.register_forward_hook(mk(l.i)))
    try:
        dev = next(net.parameters()).device
        with torch.inference_mode():
            net(torch.zeros(1, 3, imgsz, imgsz, device=dev))
    except Exception:
        pass
    finally:
        for h in hooks:
            h.remove()
    rows = []
    for l in layers:
        kind = l.type.split(".")[-1]
        shp = shapes.get(l.i)
        out = "-" if not shp else (f"{shp[0]} × {shp[1]}" if len(shp) == 2 else " × ".join(str(s) for s in shp))
        rows.append({"#": l.i, "Jenis blok": kind, "Dari": str(l.f), "Parameter": f"{l.np:,}", "Keluaran (C × H × W)": out})
    total = sum(p.numel() for p in net.parameters())
    gflops = None
    try:
        from ultralytics.utils.torch_utils import get_flops
        gflops = float(get_flops(net, imgsz))
    except Exception:
        pass
    return dict(rows=rows, total=total, layers=len(layers), gflops=gflops)


# --------------------------------------------------------------------------- Pipeline deteksi
def prepare_image(file) -> Image.Image:
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


def leaf_ratio(image: Image.Image) -> float:
    """Porsi piksel berwarna tanaman (hijau hingga kuning-hijau). Pemeriksaan kasar, bukan model."""
    small = cv2.resize(np.asarray(image), (160, 160), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)          # H: 0-179 pada OpenCV
    h, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    plant = (h >= 25) & (h <= 95) & (sat >= 35) & (val >= 40)
    return float(plant.mean())


def run_detection(model, image: Image.Image, conf: float):
    """Pillow RGB -> BGR (konvensi OpenCV/Ultralytics) -> predict -> gambar teranotasi RGB."""
    bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    t0 = time.perf_counter()
    result = model.predict(source=bgr, conf=conf, imgsz=TR["imgsz"], verbose=False)[0]
    ms = (time.perf_counter() - t0) * 1000
    annotated = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)
    dets = []
    if result.boxes is not None:
        rn = result.names
        for box in result.boxes:
            cid = int(box.cls.item())
            label = rn.get(cid, str(cid)) if isinstance(rn, dict) else rn[cid]
            dets.append((label, float(box.conf.item())))
    return annotated, dets, ms


def simulate(model, image: Image.Image, conf: float, imgsz: int):
    """Menjalankan tiap tahap secara manual agar nilai nyatanya bisa ditampilkan."""
    arr = np.asarray(image)
    h0, w0 = arr.shape[:2]
    r = min(imgsz / h0, imgsz / w0)
    nw, nh = round(w0 * r), round(h0 * r)
    dw, dh = (imgsz - nw) % 32, (imgsz - nh) % 32
    resized = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = dh // 2, dw // 2
    canvas = np.full((nh + dh, nw + dw, 3), 114, np.uint8)
    canvas[top:top + nh, left:left + nw] = resized
    tensor = torch.from_numpy(np.ascontiguousarray(canvas.transpose(2, 0, 1))).float().unsqueeze(0) / 255.0
    net = model.model
    dev = next(net.parameters()).device
    with torch.inference_mode():
        out = net(tensor.to(dev))
    pred = out[0] if isinstance(out, (list, tuple)) else out
    scores = pred[0, 4:, :]
    best = scores.max(0).values
    n_cand = int((best > conf).sum())
    try:                                   # lokasi fungsi berbeda antar versi Ultralytics
        from ultralytics.utils.nms import non_max_suppression
    except ImportError:
        from ultralytics.utils.ops import non_max_suppression
    nms = non_max_suppression(pred, conf_thres=conf, iou_thres=0.7, max_det=300)[0]
    return dict(size0=(w0, h0), resized=(nw, nh), canvas=canvas, tensor=tuple(tensor.shape),
                tmin=float(tensor.min()), tmax=float(tensor.max()), pred=tuple(pred.shape),
                n_anchor=int(pred.shape[-1]), n_cand=n_cand, n_nms=int(nms.shape[0]),
                top_score=float(best.max()))


# --------------------------------------------------------------------------- Halaman: Dashboard
def go_guide(label):
    st.session_state["guide_sel"] = kb_for(label)["nama"]
    st.switch_page(PAGE_GUIDE)


def page_dashboard():
    header("Dashboard", "Halo, selamat datang", "Ringkasan sistem dan akses cepat untuk memeriksa kesehatan daun tomat Anda.")
    m = TR["metrics"]
    md(f'''<div class="hero"><div><div class="eyebrow">IDENTIFIKASI AWAL PENYAKIT DAUN TOMAT</div>
<h2>Foto satu daun, kenali penyakitnya dalam hitungan detik.</h2>
<p>Unggah foto daun tomat yang jelas. Sistem akan mendeteksi penyakitnya dengan {esc(TR["arch"])}, lalu menampilkan tingkat keyakinan, gejala, dan langkah penanganan awal.</p></div>
<div class="glass"><div class="g"><b>{pct(m.get("metrics/mAP50(B)"))}</b><span>mAP@50</span></div>
<div class="g"><b>{pct(m.get("metrics/mAP50-95(B)"))}</b><span>mAP@50-95</span></div>
<div class="g"><b>{len(CLASS_NAMES)}</b><span>Kelas deteksi</span></div>
<div class="g"><b>{TR["imgsz"]} px</b><span>Ukuran input</span></div></div></div>''')
    md('<div style="height:.9rem"></div>')
    c1, c2, _ = st.columns([1, 1, 1.4])
    with c1:
        st.page_link(PAGE_DETECT, label="Mulai deteksi", icon=":material/photo_camera:", use_container_width=True)
    with c2:
        st.page_link(PAGE_GUIDE, label="Baca panduan penyakit", icon=":material/menu_book:", use_container_width=True)

    h2("Cara menggunakan", "Tiga langkah sederhana untuk mendapatkan hasil.")
    md('''<div class="cols c3">
<div class="stepcard"><div class="no">1</div><b>Unggah atau potret daun</b><span>Pilih foto daun tomat berformat JPG, PNG, atau WEBP, atau ambil langsung dengan kamera.</span></div>
<div class="stepcard"><div class="no">2</div><b>Jalankan analisis</b><span>Model YOLO11 menandai area bercak atau gejala pada daun beserta skor keyakinannya.</span></div>
<div class="stepcard"><div class="no">3</div><b>Baca hasil dan saran</b><span>Lihat kelas, tingkat keyakinan, gejala, penanganan awal, dan langkah pencegahan.</span></div></div>''')

    h2("Tips foto yang baik", "Kualitas foto sangat memengaruhi ketepatan deteksi.")
    md('''<div class="cols c2"><div class="card"><div class="ctitle">Disarankan</div><ul class="checks">
<li><i>✓</i>Fokus pada satu daun dengan gejala yang terlihat jelas.</li>
<li><i>✓</i>Gunakan cahaya alami yang cukup, tanpa bayangan tebal.</li>
<li><i>✓</i>Ambil dari jarak dekat dengan latar yang sederhana.</li></ul></div>
<div class="card"><div class="ctitle">Hindari</div><ul class="checks warn">
<li><i>!</i>Foto buram, gelap, atau terkena pantulan cahaya berlebih.</li>
<li><i>!</i>Banyak daun bertumpuk sehingga gejala sulit dibedakan.</li>
<li><i>!</i>Menggunakan filter atau pengeditan warna pada foto.</li></ul></div></div>''')

    h2("Riwayat deteksi Anda", "Lima hasil terakhir pada sesi ini. Gambar tidak disimpan, hanya nama kelas dan skor.")
    hist = st.session_state["history"]
    if not hist:
        empty_state("clock", "Belum ada riwayat", "Hasil analisis Anda akan muncul di sini setelah menjalankan deteksi pertama.")
    else:
        df = pd.DataFrame(hist).iloc[::-1].head(5).reset_index(drop=True)
        md(html_table(df, num_cols=("Objek", "Proses (ms)")))

    h2("Galeri referensi kelas", "Ilustrasi skematis untuk mengenali pola gejala; bukan foto lapangan terverifikasi. Letakkan foto Anda di folder assets/ untuk menggantinya.")
    labels = CLASS_NAMES
    for start in range(0, len(labels), 3):
        cols = st.columns(3, gap="medium")
        for col, label in zip(cols, labels[start:start + 3]):
            k = kb_for(label)
            with col:
                with st.container(border=True):
                    md(f'<div class="gal"><img src="{leaf_art(label)}" alt=""><div class="k">KELAS {labels.index(label)+1:02d} · {esc(k["en"])}</div>'
                       f'<div class="n">{esc(k["nama"])}</div><div class="d">{esc(k["ringkasan"])}</div></div>')
                    if st.button("Lihat gejala dan penanganan", key=f"gal_{label}", use_container_width=True):
                        go_guide(label)
    footer()


# --------------------------------------------------------------------------- Halaman: Deteksi
def level_of(c):
    return ("Tinggi", "hi") if c >= 0.9 else (("Sedang", "mid") if c >= 0.6 else ("Rendah", "lo"))


def render_result(rec: dict, idx: int):
    if rec.get("notleaf"):
        st.image(rec["preview"], use_container_width=True)
        banner(f"Gambar ini sepertinya bukan daun tomat (hanya {rec['ratio']*100:.0f}% area berwarna tanaman), "
               "sehingga tidak dianalisis. Gunakan foto daun yang jelas. Jika ini memang daun, centang "
               "'Tetap analisis' di sebelah kiri lalu jalankan lagi.", "amber")
        return
    dets = rec["dets"]
    st.image(rec["annotated"], use_container_width=True)
    if not dets:
        banner("Tidak ada objek yang terdeteksi pada batas confidence saat ini. Ini tidak otomatis berarti daun sehat. "
               "Coba turunkan batas confidence atau foto ulang dengan pencahayaan lebih baik.", "amber")
        return
    top_label, top_conf = max(dets, key=lambda d: d[1])
    k = kb_for(top_label)
    lvl, cls = level_of(top_conf)
    icon_ = "✅" if k["status"] == "ok" else "⚠️"
    md(f'<div class="result {k["status"]}"><div class="lbl">HASIL UTAMA</div>'
       f'<div class="val">{icon_} {esc(k["nama"])}<span class="badge {cls}">Keyakinan {lvl}</span></div>'
       f'<div class="sub">Confidence {top_conf*100:.1f}% · {len(dets)} objek terdeteksi</div></div>')
    if top_conf < 0.6:
        banner("Hasil kurang meyakinkan. Coba foto ulang lebih dekat, fokus pada satu daun, dengan cahaya cukup dan latar polos.", "amber")
    tiles([("layers", "Objek", len(dets), "Jumlah deteksi"), ("leaf", "Kelas", len({l for l, _ in dets}), "Jenis berbeda"),
           ("target", "Rata-rata", f"{sum(s for _, s in dets)/len(dets)*100:.1f}%", "Confidence"),
           ("clock", "Waktu proses", f"{rec['ms']:.0f} ms", "Inferensi model")])

    md('<div class="h2" style="font-size:1.05rem">Top 3 kelas terdeteksi</div>')
    best = {}
    for l, s in dets:
        best[l] = max(s, best.get(l, 0))
    for label, score in sorted(best.items(), key=lambda x: -x[1])[:3]:
        kk = kb_for(label)
        pill = "Sehat" if kk["status"] == "ok" else "Penyakit"
        md(f'<div class="det"><div class="det-head"><span class="det-name">{esc(kk["nama"])}</span><span class="pill {kk["status"]}">{pill}</span></div>'
           f'<div class="det-desc">{esc(kk["ringkasan"])}</div><div style="display:flex;align-items:center;gap:.7rem">'
           f'<div class="bar {kk["status"]}" style="flex:1"><span style="width:{score*100:.1f}%"></span></div><span class="conf">{score*100:.1f}%</span></div></div>')

    with st.expander(f"Saran penanganan awal: {k['nama']}"):
        for t in k["penanganan"]:
            st.markdown(f"- {t}")
        st.caption("Saran bersifat umum dan bukan diagnosis. Lihat halaman Panduan Penyakit untuk gejala, pencegahan, dan sumber.")
    with st.expander("Semua deteksi"):
        df = pd.DataFrame([{"No.": i, "Kelas / Penyakit": kb_for(l)["nama"], "Confidence": f"{s*100:.2f}%"}
                           for i, (l, s) in enumerate(sorted(dets, key=lambda d: -d[1]), 1)])
        md(html_table(df, num_cols=("No.", "Confidence")))

    out = io.BytesIO()
    Image.fromarray(rec["annotated"]).save(out, format="PNG")
    csv_io = io.StringIO()
    w = csv.writer(csv_io)
    w.writerow(["file", "no", "kelas", "nama_tampilan", "confidence_persen"])
    for i, (l, s) in enumerate(sorted(dets, key=lambda d: -d[1]), 1):
        w.writerow([rec["name"], i, l, kb_for(l)["nama"], f"{s*100:.2f}"])
    base = Path(rec["name"]).stem or "hasil"
    d1, d2 = st.columns(2)
    d1.download_button("Unduh gambar (PNG)", out.getvalue(), f"{base}_deteksi.png", "image/png", key=f"dli{idx}", use_container_width=True)
    d2.download_button("Unduh tabel (CSV)", csv_io.getvalue().encode(), f"{base}_deteksi.csv", "text/csv", key=f"dlc{idx}", use_container_width=True)


def page_detect():
    header("Deteksi Daun", "Deteksi penyakit daun tomat", "Ambil atau unggah foto daun tomat, jalankan analisis, lalu baca hasil beserta saran penanganannya.")
    left, right = st.columns(2, gap="large")
    images = []
    run = False
    with left:
        h2("1 · Pilih gambar", f"Format JPG, JPEG, PNG, atau WEBP. Maksimum {MAX_MB} MB per gambar, {MAX_FILES} gambar sekali analisis.")
        source = st.radio("Sumber gambar", ["📁 Unggah foto", "📷 Kamera"], horizontal=True, key="src", label_visibility="collapsed")
        files = []
        if source.endswith("Unggah foto"):
            ups = st.file_uploader("Pilih foto daun tomat", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True, label_visibility="collapsed")
            files = list(ups or [])
            if len(files) > MAX_FILES:
                st.warning(f"Hanya {MAX_FILES} gambar pertama yang diproses.")
                files = files[:MAX_FILES]
        else:
            shot = st.camera_input("Ambil foto daun tomat", label_visibility="collapsed")
            st.caption("Jika kamera tidak muncul, izinkan akses kamera pada browser. Kamera hanya tersedia lewat localhost atau HTTPS.")
            files = [shot] if shot is not None else []

        for f in files:
            name = "Foto kamera" if not source.endswith("Unggah foto") else getattr(f, "name", "foto")
            if getattr(f, "size", 0) > MAX_MB * 1024 * 1024:
                st.error(f"{name}: ukuran melebihi {MAX_MB} MB.")
                continue
            try:
                images.append((name, prepare_image(f), f.file_id))
            except (UnidentifiedImageError, OSError) as exc:
                st.error(f"{name}: gambar tidak dapat dibaca ({exc}).")

        if source.endswith("Unggah foto") and images:
            tc = st.columns(min(len(images), 3))
            for i, (nm, img, _) in enumerate(images):
                with tc[i % len(tc)]:
                    st.image(img, caption=nm, use_container_width=True)

        ratios = {fid: leaf_ratio(img) for _, img, fid in images}
        bad = [nm for nm, _, fid in images if ratios[fid] < LEAF_MIN]
        if bad:
            banner("Gambar berikut sepertinya bukan daun tomat dan akan dilewati: " + ", ".join(bad) + ".", "amber")
            st.checkbox("Tetap analisis meskipun tidak terdeteksi sebagai daun", key="force_leaf")
        with st.container(border=True):
            st.slider("Batas confidence", 0.05, 0.95, step=0.05, key="conf",
                      help="Deteksi dengan confidence di bawah nilai ini diabaikan. Semakin tinggi, semakin ketat.")
        if images:
            run = st.button(f"Mulai analisis ({len(images)} gambar)" if len(images) > 1 else "Mulai analisis",
                            type="primary", use_container_width=True)
        md('<div class="card" style="margin-top:1rem"><div class="ctitle">Tips foto yang baik</div><ul class="checks">'
           '<li><i>✓</i>Satu daun terlihat jelas dan fokus.</li><li><i>✓</i>Cahaya cukup, tanpa bayangan tebal.</li>'
           '<li><i>✓</i>Latar sederhana, tanpa filter warna.</li></ul></div>')

    with right:
        h2("2 · Hasil deteksi", "Hasil muncul setelah analisis dijalankan.")
        sig = tuple(fid for _, _, fid in images)
        if run and images:
            conf = st.session_state["conf"]
            recs = []
            bar = st.progress(0.0, text="Menganalisis gambar...")
            for i, (nm, img, fid) in enumerate(images, 1):
                if ratios[fid] < LEAF_MIN and not st.session_state.get("force_leaf"):
                    recs.append({"name": nm, "notleaf": True, "ratio": ratios[fid], "preview": img})
                    bar.progress(i / len(images), text=f"Memeriksa gambar {i}/{len(images)}...")
                    continue
                try:
                    ann, dets, ms = run_detection(model, img, conf)
                except Exception as exc:
                    st.error(f"Deteksi gagal untuk {nm}: {exc}")
                    continue
                name = nm if source.endswith("Unggah foto") else f"Foto kamera {datetime.now():%H%M%S}"
                recs.append({"name": name, "annotated": ann, "dets": dets, "ms": ms})
                top = max(dets, key=lambda d: d[1]) if dets else None
                st.session_state["history"].append({
                    "Waktu": f"{datetime.now():%H:%M:%S}", "File": name,
                    "Hasil teratas": kb_for(top[0])["nama"] if top else "Tidak terdeteksi",
                    "Confidence": f"{top[1]*100:.1f}%" if top else "-", "Objek": len(dets),
                    "Proses (ms)": round(ms), "Batas conf.": f"{conf:.2f}"})
                bar.progress(i / len(images), text=f"Menganalisis gambar {i}/{len(images)}...")
            bar.empty()
            st.session_state["batch"] = {"sig": sig, "records": recs}
        batch = st.session_state.get("batch")
        if not images:
            empty_state("target", "Menunggu gambar dianalisis", "Unggah atau potret daun tomat di sebelah kiri, lalu tekan tombol analisis. Hasil dan rincian skor akan tampil di sini.")
        elif not batch or batch["sig"] != sig or not batch["records"]:
            empty_state("target", "Siap dianalisis", "Tekan tombol Mulai analisis untuk menjalankan model pada gambar yang dipilih.")
        else:
            recs = batch["records"]
            if len(recs) == 1:
                render_result(recs[0], 0)
            else:
                for i, (t, r) in enumerate(zip(st.tabs([r["name"][:16] for r in recs]), recs)):
                    with t:
                        render_result(r, i)
    st.caption("Gambar tidak pernah disimpan di server. Yang dicatat hanya waktu, nama kelas hasil, dan skor untuk riwayat sesi ini.")
    footer()


# --------------------------------------------------------------------------- Halaman: Panduan
def page_guide():
    header("Panduan Penyakit", f"Panduan {len(CLASS_NAMES)} kategori daun tomat", "Pelajari gejala, ciri umum, penanganan awal, dan pencegahan untuk setiap label model.")
    names = [kb_for(l)["nama"] for l in CLASS_NAMES]
    if st.session_state.get("guide_sel") not in names:
        st.session_state["guide_sel"] = names[0]
    sel = st.radio("Pilih kategori", names, horizontal=True, key="guide_sel", label_visibility="collapsed")
    label = CLASS_NAMES[names.index(sel)]
    k = kb_for(label)
    gejala = "".join(f"<li>{esc(t)}</li>" for t in k["gejala"])
    pen = "".join(f"<li>{esc(t)}</li>" for t in k["penanganan"])
    cegah = "".join(f"<li>{esc(t)}</li>" for t in k["pencegahan"])
    kondisi = f'<div class="sec" style="margin-top:1rem">Kondisi pemicu dan penyebaran</div><p style="color:var(--text);font-size:.93rem;margin:0">{esc(k["kondisi"])}</p>' if k["kondisi"] else ""
    md(f'''<div class="card" style="margin-top:1rem"><div class="guide"><div><img src="{leaf_art(label)}" alt=""><div class="imgcap">Ilustrasi skematis, bukan foto diagnosis</div></div>
<div><div class="sec">RINGKASAN · {esc(k["en"]).upper()}</div><div class="name">{esc(k["nama"])}</div>
<p style="color:var(--text);margin:0 0 1rem">{esc(k["ringkasan"])}</p>
<div class="sec">GEJALA YANG UMUM DIAMATI</div><ul class="dots">{gejala}</ul>{kondisi}</div></div>
<div class="pair"><div class="card"><div class="sec">SARAN PENANGANAN AWAL</div><ul class="dots">{pen}</ul></div>
<div class="card"><div class="sec">PENCEGAHAN</div><ul class="dots">{cegah}</ul></div></div></div>''')
    with st.expander("Sumber informasi"):
        if k["sumber"]:
            for title, url in k["sumber"]:
                st.markdown(f"- [{title}]({url})")
        else:
            st.markdown("Kelas pembanding: tidak ada sumber khusus.")
    st.caption("Informasi berasal dari basis pengetahuan pendamping (ringkasan sumber extension universitas), bukan keluaran model. "
               "Konfirmasikan kondisi lapangan kepada penyuluh pertanian sebelum menentukan tindakan pengendalian.")
    banner("Gejala antarpenyakit dapat mirip dan dipengaruhi varietas, umur tanaman, serta lingkungan. Konfirmasi kondisi lapangan kepada penyuluh pertanian.")
    footer()


# --------------------------------------------------------------------------- Halaman: Proses
def page_process():
    header("Proses YOLO", f"Proses {TR['arch']}", "Penjelasan tahap demi tahap: pra-pemrosesan citra, arsitektur, pelatihan, metrik evaluasi, dan simulasi langsung pada gambar Anda.")
    t1, t2, t3, t4, t5 = st.tabs(["Alur end-to-end", "Arsitektur model", "Pelatihan", "Metrik evaluasi", "Simulasi langkah demi langkah"])
    imgsz = TR["imgsz"]

    with t1:
        h2("Dari foto ke hasil deteksi", "Sepuluh tahap yang dijalankan aplikasi setiap kali gambar dianalisis.")
        steps = [
            ("Unggah dan validasi berkas", f"Pengguna memilih berkas JPG, JPEG, PNG, atau WEBP. Aplikasi memeriksa ukuran (maksimum {MAX_MB} MB) lalu membuka gambar dengan Pillow. Berkas rusak atau bukan gambar ditolak.", ["jpg · jpeg · png · webp", f"ukuran ≤ {MAX_MB} MB", "Image.open()"]),
            ("Koreksi orientasi EXIF", "Foto dari ponsel sering menyimpan rotasi di metadata EXIF. Piksel diputar sesuai metadata agar daun tidak terbaca miring.", ["ImageOps.exif_transpose"]),
            ("Konversi ke RGB 3 kanal", "PNG dapat berupa RGBA, palet, atau grayscale. Konversi menyeragamkan gambar menjadi tiga kanal merah, hijau, biru.", ['image.convert("RGB")']),
            ("Perkecil gambar yang terlalu besar", f"Sisi terpanjang dibatasi {MAX_SIDE} px agar proses cepat tanpa mengurangi detail bercak secara berarti.", [f"thumbnail(({MAX_SIDE}, {MAX_SIDE}))"]),
            ("Konversi ke format OpenCV (BGR)", "Ultralytics menganggap array NumPy sebagai BGR (konvensi OpenCV). Gambar RGB dari Pillow karena itu diubah ke BGR sebelum dikirim ke model; jika tidak, kanal merah dan biru tertukar dan warna bercak yang dilihat model keliru.", ["cv2.COLOR_RGB2BGR"]),
            ("Letterbox ke ukuran input", f"Gambar diperkecil dengan menjaga rasio aspek hingga sisi terpanjang {imgsz} px, lalu ditambah padding abu-abu (nilai 114) agar sisi lainnya kelipatan 32.", [f"imgsz={imgsz}", "letterbox", "pad=114"]),
            ("Konversi tensor dan normalisasi", "Ultralytics membalik BGR menjadi RGB, mengubah HWC menjadi CHW, lalu membagi nilai piksel dengan 255. YOLO tidak memakai mean/std ImageNet.", ["BGR → RGB", "HWC → CHW", "uint8 → float32", "÷ 255"]),
            (f"Inferensi {TR['arch']}", f"Tensor melewati backbone, neck, dan kepala deteksi. Setiap kandidat memuat 4 nilai kotak dan {len(CLASS_NAMES)} skor kelas, sehingga bentuk keluaran [1, {4+len(CLASS_NAMES)}, N].", ["model.eval()", "torch.inference_mode()", f"keluaran [1, {4+len(CLASS_NAMES)}, N]"]),
            ("Filter confidence dan NMS", "Kandidat dengan skor di bawah batas confidence dibuang. Non-Maximum Suppression lalu menghapus kotak yang saling tumpang tindih (IoU di atas 0,7) sehingga satu objek hanya punya satu kotak.", ["conf = slider", "iou = 0.7", "NMS"]),
            ("Penyajian hasil", "Aplikasi menggambar kotak pada gambar, menampilkan kelas utama, tingkat keyakinan (≥ 90% tinggi, 60-89% sedang, < 60% rendah; ambang ini kebijakan aplikasi), rincian skor, serta gejala dan penanganan dari basis pengetahuan terpisah.", ["ambang 90% / 60%", "KB penyakit"]),
        ]
        rows = "".join(f'<div class="row"><div class="no">{i}</div><div class="box"><b>{esc(t)}</b><p>{esc(d)}</p>{"".join(f"<span class=chip>{esc(c)}</span>" for c in chips)}</div></div>' for i, (t, d, chips) in enumerate(steps, 1))
        md(f'<div class="tl">{rows}</div>')
        h2("Kode inti yang dijalankan", "Potongan ini sama dengan fungsi prepare_image() dan run_detection() pada app.py.")
        st.code(f'''image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
image.thumbnail(({MAX_SIDE}, {MAX_SIDE}))

bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)      # Ultralytics mengharapkan BGR
result = model.predict(source=bgr, conf=conf, imgsz={imgsz}, verbose=False)[0]
annotated = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)   # plot() menghasilkan BGR

for box in result.boxes:
    label = result.names[int(box.cls)]
    score = float(box.conf)''', language="python")

    with t2:
        ai = arch_info(model, imgsz)
        h2("Ringkasan arsitektur", "Dibaca langsung dari model yang dimuat aplikasi.")
        size_mb = MODEL_PATH.stat().st_size / 1_048_576
        tiles([("chip", "Total parameter", f"{ai['total']/1e6:.2f} M", f"{ai['total']:,}"), ("box", "Ukuran berkas", f"{size_mb:.1f} MB", "best.pt"),
               ("layers", "Jumlah layer", ai["layers"], "Backbone + neck + head"),
               ("chart", "Komputasi", f"{ai['gflops']:.1f} GFLOPs" if ai["gflops"] else "-", f"Input {imgsz}×{imgsz}")])
        h2("Tabel layer", "Bentuk keluaran dihitung dari masukan [1, 3, %d, %d]." % (imgsz, imgsz))
        md(html_table(pd.DataFrame(ai["rows"]), num_cols=("Parameter",)))
        h2("Konsep kunci YOLO11")
        md('''<div class="cols c2">
<div class="stepcard"><b>Backbone: Conv dan C3k2</b><span>Rangkaian konvolusi dan blok C3k2 mengekstrak fitur dari tepi sederhana hingga pola bercak pada daun.</span></div>
<div class="stepcard"><b>SPPF dan C2PSA</b><span>SPPF menggabungkan konteks dari beberapa skala; C2PSA menambahkan mekanisme perhatian (attention) pada peta fitur.</span></div>
<div class="stepcard"><b>Neck: Upsample dan Concat</b><span>Fitur dalam dan dangkal digabung sehingga objek kecil (bercak) maupun besar (area daun) sama-sama terdeteksi.</span></div>
<div class="stepcard"><b>Detect head tanpa anchor</b><span>Kepala deteksi memprediksi kotak dan skor kelas langsung pada tiga skala fitur, tanpa kotak anchor yang ditentukan manual.</span></div></div>''')

    with t3:
        a, res = TR["args"], TR["res"]
        h2("Konfigurasi pelatihan", f"Diambil dari metadata model ({TR['source'] or 'tidak tersedia'}).")
        if not a:
            banner("Metadata pelatihan tidak ditemukan pada best.pt.", "amber")
        else:
            dur = f"{res['time'][-1]/60:.1f} menit" if res and res.get("time") else "-"
            rows = [("Model awal (pretrained)", f"{a.get('model','-')}"), ("Dataset", Path(str(a.get('data','-'))).parent.name + " (" + Path(str(a.get('data','-'))).name + ")"),
                    ("Jumlah epoch", a.get("epochs", "-")), ("Ukuran input", f"{a.get('imgsz','-')} px"), ("Batch size", a.get("batch", "-")),
                    ("Optimizer", a.get("optimizer", "-")), ("Learning rate awal (lr0)", a.get("lr0", "-")), ("Learning rate akhir (lrf)", a.get("lrf", "-")),
                    ("Weight decay", a.get("weight_decay", "-")), ("Momentum", a.get("momentum", "-")), ("Close mosaic", a.get("close_mosaic", "-")),
                    ("Seed", a.get("seed", "-")), ("Durasi pelatihan", dur)]
            md(html_table(pd.DataFrame(rows, columns=["Parameter", "Nilai"])))
        if res:
            h2("Kurva pelatihan", "Loss per epoch pada data latih dan validasi.")
            xs = res.get("epoch", list(range(1, len(next(iter(res.values()))) + 1)))
            c1, c2 = st.columns(2, gap="medium")
            with c1:
                line_chart("Box loss", xs, [("Latih", res["train/box_loss"], "var(--g600)"), ("Validasi", res["val/box_loss"], "var(--amber)")])
            with c2:
                line_chart("Classification loss", xs, [("Latih", res["train/cls_loss"], "var(--g600)"), ("Validasi", res["val/cls_loss"], "var(--amber)")])
            bi = TR["best_idx"]
            if bi is not None:
                tiles([("check", "Epoch terbaik", int(xs[bi]), "Fitness tertinggi"), ("target", "mAP@50-95 terbaik", pct(res["metrics/mAP50-95(B)"][bi]), f"Epoch {int(xs[bi])}"),
                       ("chart", "Val box loss terendah", f"{min(res['val/box_loss']):.4f}", f"Epoch {int(xs[int(np.argmin(res['val/box_loss']))])}")], cols=3)
            banner("best.pt adalah bobot dari epoch dengan fitness tertinggi (0,1 × mAP@50 + 0,9 × mAP@50-95), bukan epoch terakhir. Ini menghindari model yang mulai terlalu menyesuaikan diri pada data latih.")

    with t4:
        h2("Rumus metrik", "Dihitung per kelas lalu dirata-ratakan pada data validasi.")
        st.code('''IoU        = luas irisan kotak prediksi dan kotak sebenarnya / luas gabungannya
Precision  = TP / (TP + FP)
Recall     = TP / (TP + FN)
AP         = luas di bawah kurva Precision-Recall suatu kelas
mAP@50     = rata-rata AP semua kelas dengan ambang IoU 0,50
mAP@50-95  = rata-rata mAP pada ambang IoU 0,50 hingga 0,95 (langkah 0,05)''', language="text")
        st.caption("TP = deteksi benar, FP = deteksi salah (termasuk kotak ganda atau salah kelas), FN = objek yang terlewat.")
        m = TR["metrics"]
        if m:
            tiles([("check", "Precision", pct(m.get("metrics/precision(B)")), "Rata-rata kelas"), ("target", "Recall", pct(m.get("metrics/recall(B)")), "Rata-rata kelas"),
                   ("layers", "mAP@50", pct(m.get("metrics/mAP50(B)")), "IoU 0,50"), ("chart", "mAP@50-95", pct(m.get("metrics/mAP50-95(B)")), "IoU 0,50-0,95")])
        banner("Metrik per kelas dan confusion matrix membutuhkan data validasi. Jika folder runs/ hasil train.py ada di samping app.py, gambarnya tampil otomatis di halaman Evaluasi Model.", "blue")

    with t5:
        h2("Simulasi pada gambar Anda", "Unggah satu foto daun untuk melihat nilai nyata pada setiap tahap. Gambar hanya diproses sementara dan tidak disimpan.")
        up = st.file_uploader("Foto daun untuk simulasi", type=["jpg", "jpeg", "png", "webp"], key="sim_up", label_visibility="collapsed")
        if up is None:
            empty_state("box", "Belum ada gambar", "Unggah foto di atas untuk melihat ukuran, tensor, keluaran mentah, dan hasil NMS secara langsung.")
        elif up.size > MAX_MB * 1024 * 1024:
            st.error(f"Ukuran melebihi {MAX_MB} MB.")
        else:
            try:
                img = prepare_image(up)
                conf = st.session_state["conf"]
                s = simulate(model, img, conf, imgsz)
            except Exception as exc:
                st.error(f"Simulasi gagal: {exc}")
                s = None
            if s:
                c1, c2 = st.columns(2, gap="medium")
                with c1:
                    st.image(img, caption=f"Setelah EXIF, RGB, dan perkecil: {s['size0'][0]} × {s['size0'][1]} px", use_container_width=True)
                with c2:
                    st.image(s["canvas"], caption=f"Letterbox: {s['canvas'].shape[1]} × {s['canvas'].shape[0]} px (isi {s['resized'][0]} × {s['resized'][1]})", use_container_width=True)
                tiles([("layers", "Tensor masukan", "×".join(map(str, s["tensor"])), f"Nilai {s['tmin']:.2f} sampai {s['tmax']:.2f}"),
                       ("chip", "Keluaran mentah", "×".join(map(str, s["pred"])), f"4 kotak + {len(CLASS_NAMES)} skor × {s['n_anchor']} kandidat"),
                       ("target", f"Kandidat ≥ {conf:.2f}", s["n_cand"], f"Skor tertinggi {s['top_score']:.2f}"),
                       ("check", "Setelah NMS", s["n_nms"], "IoU 0,7")])
                ann, dets, ms = run_detection(model, img, conf)
                st.image(ann, caption=f"Hasil akhir aplikasi: {len(dets)} deteksi dalam {ms:.0f} ms", use_container_width=True)
                st.caption("Nilai pada tiap tahap dihitung ulang dengan model yang sama. Selisih kecil dengan hasil akhir dapat terjadi karena detail pembulatan letterbox.")
    footer()


# --------------------------------------------------------------------------- Halaman: Evaluasi
def page_eval():
    header("Evaluasi Model", f"Evaluasi {TR['arch']}", "Ringkasan metrik dan visualisasi dari hasil pelatihan yang tersimpan pada model.")
    m, a, res = TR["metrics"], TR["args"], TR["res"]
    if not m and not res:
        banner("Metrik pelatihan tidak ditemukan pada best.pt maupun folder runs/. Jalankan train.py agar tampil di sini.", "amber")
        footer()
        return
    tiles([("check", "Precision", pct(m.get("metrics/precision(B)")), "Data validasi"), ("target", "Recall", pct(m.get("metrics/recall(B)")), "Data validasi"),
           ("layers", "mAP@50", pct(m.get("metrics/mAP50(B)")), "IoU 0,50"), ("chart", "mAP@50-95", pct(m.get("metrics/mAP50-95(B)")), "IoU 0,50-0,95")])
    h2("Konfigurasi eksperimen", "Diambil dari metadata model hasil pelatihan.")
    bi = TR["best_idx"]
    xs = (res or {}).get("epoch", [])
    tiles([("chip", "Arsitektur", TR["arch"], f"{len(CLASS_NAMES)} kelas · bobot awal pretrained"), ("layers", "Ukuran input", f"{TR['imgsz']}×{TR['imgsz']}", "Citra RGB"),
           ("chart", "Optimizer", a.get("optimizer", "-"), f"LR {a.get('lr0','-')} · batch {a.get('batch','-')}"),
           ("check", "Epoch terbaik", int(xs[bi]) if bi is not None and xs else "-", f"dari {a.get('epochs','-')} epoch")])
    if res:
        h2("Grafik proses training", "Metrik validasi dan loss per epoch.")
        xs = res.get("epoch", list(range(1, len(next(iter(res.values()))) + 1)))
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            line_chart("mAP pada data validasi", xs, [("mAP@50", res["metrics/mAP50(B)"], "var(--g600)"), ("mAP@50-95", res["metrics/mAP50-95(B)"], "var(--amber)")], ymin=0, ymax=1)
        with c2:
            line_chart("Precision dan recall", xs, [("Precision", res["metrics/precision(B)"], "var(--g600)"), ("Recall", res["metrics/recall(B)"], "var(--amber)")], ymin=0, ymax=1)
        c3, c4 = st.columns(2, gap="medium")
        with c3:
            line_chart("Box loss", xs, [("Latih", res["train/box_loss"], "var(--g600)"), ("Validasi", res["val/box_loss"], "var(--amber)")])
        with c4:
            line_chart("Classification loss", xs, [("Latih", res["train/cls_loss"], "var(--g600)"), ("Validasi", res["val/cls_loss"], "var(--amber)")])
        with st.expander("Lihat tabel riwayat lengkap"):
            keep = ["epoch", "train/box_loss", "train/cls_loss", "val/box_loss", "val/cls_loss", "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"]
            df = pd.DataFrame({k: res[k] for k in keep if k in res}).round(4)
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.download_button("Unduh riwayat pelatihan (CSV)", df.to_csv(index=False).encode(), "riwayat_pelatihan.csv", "text/csv")
    extras = [p for n in ("confusion_matrix_normalized.png", "confusion_matrix.png", "PR_curve.png", "results.png")
              for p in list(BASE_DIR.glob(f"runs/**/{n}"))[:1]]
    if extras:
        h2("Berkas hasil pelatihan", "Ditemukan pada folder runs/ di samping app.py.")
        cols = st.columns(2, gap="medium")
        for i, p in enumerate(extras):
            with cols[i % 2]:
                st.image(str(p), caption=p.name, use_container_width=True)
    else:
        banner("Confusion matrix dan kurva PR akan tampil di sini bila folder runs/ hasil train.py tersedia di samping app.py.", "blue")
    footer()


# --------------------------------------------------------------------------- Halaman: Tentang
def page_about():
    header("Tentang Sistem", f"Tentang {APP_NAME}", "Gambaran penelitian, teknologi, dan alur pemrosesan citra yang digunakan sistem.")
    m = TR["metrics"]
    md(f'''<div class="hero slim"><div><div class="eyebrow">{esc(PROJECT_LABEL)}</div><h2>{esc(PROJECT_TITLE)}</h2>
<p>Sistem membantu identifikasi awal penyakit pada daun tomat dari foto melalui antarmuka web, menggunakan model deteksi objek {esc(TR["arch"])}.</p></div>
<div class="glass"><div class="g"><b>{pct(m.get("metrics/mAP50(B)"))}</b><span>mAP@50 data validasi</span></div><div class="g"><b>{len(CLASS_NAMES)}</b><span>Kelas deteksi</span></div></div></div>''')
    h2("Alur pemrosesan citra", "Urutan yang dijalankan sistem setelah pengguna mengunggah foto.")
    md(f'''<div class="cols c5">
<div class="stepcard mini"><div class="no">1</div><b>Unggah citra</b><span>JPG/PNG/WEBP maks. {MAX_MB} MB</span></div>
<div class="stepcard mini"><div class="no">2</div><b>Pra-pemrosesan</b><span>Koreksi EXIF, RGB, perkecil, BGR</span></div>
<div class="stepcard mini"><div class="no">3</div><b>Letterbox</b><span>Ukuran {TR["imgsz"]} px, padding 114, ÷ 255</span></div>
<div class="stepcard mini"><div class="no">4</div><b>{esc(TR["arch"])}</b><span>Kotak dan skor untuk {len(CLASS_NAMES)} kelas</span></div>
<div class="stepcard mini"><div class="no">5</div><b>Tampil hasil</b><span>Kelas, skor, gejala, dan penanganan</span></div></div>''')
    h2("Teknologi yang digunakan")
    md('''<div class="cols c3">
<div class="stepcard"><div class="ti">''' + icon("chip") + '''</div><b>Ultralytics YOLO11</b><span>Model deteksi objek satu tahap yang cepat, dilatih dengan PyTorch dan dijalankan pada CPU.</span></div>
<div class="stepcard"><div class="ti">''' + icon("layers") + '''</div><b>OpenCV dan Pillow</b><span>Pembacaan gambar, koreksi orientasi, konversi warna, dan penggambaran kotak deteksi.</span></div>
<div class="stepcard"><div class="ti">''' + icon("chart") + '''</div><b>Streamlit</b><span>Kerangka Python untuk antarmuka web interaktif, termasuk unggah foto dan kamera.</span></div></div>''')
    h2(f"{len(CLASS_NAMES)} kelas yang dikenali")
    df = pd.DataFrame([{"No": i, "Nama Indonesia": kb_for(l)["nama"], "Label model": l, "Kategori": "Sehat" if kb_for(l)["status"] == "ok" else "Penyakit / hama"}
                       for i, l in enumerate(CLASS_NAMES, 1)])
    md(html_table(df))
    banner("Sistem adalah alat bantu deteksi citra, bukan diagnosis pasti. Hasil dipengaruhi kualitas foto, pencahayaan, sudut pengambilan, kondisi daun, dan kemiripan gejala antarpenyakit.", "amber")
    footer()


# --------------------------------------------------------------------------- Main
for _k in ("conf", "dark", "src", "guide_sel", "force_leaf"):            # pertahankan state widget antar halaman
    if _k in st.session_state:
        st.session_state[_k] = st.session_state[_k]
st.session_state.setdefault("conf", 0.25)
st.session_state.setdefault("history", [])

if not MODEL_PATH.is_file():
    st.error("File model **best.pt** belum ditemukan. Letakkan best.pt di folder yang sama dengan app.py.")
    st.stop()
try:
    model = load_model(str(MODEL_PATH))
except Exception as exc:
    st.error(f"Model gagal dimuat: {exc}")
    st.stop()

nm = model.names
CLASS_NAMES = list(nm.values()) if isinstance(nm, dict) else list(nm)
TR = training_info(model)

PAGE_DASH = st.Page(page_dashboard, title="Dashboard", icon=":material/dashboard:", url_path="dashboard", default=True)
PAGE_DETECT = st.Page(page_detect, title="Deteksi Daun", icon=":material/photo_camera:", url_path="deteksi")
PAGE_GUIDE = st.Page(page_guide, title="Panduan Penyakit", icon=":material/menu_book:", url_path="panduan")
PAGE_PROC = st.Page(page_process, title="Proses YOLO", icon=":material/memory:", url_path="proses")
PAGE_EVAL = st.Page(page_eval, title="Evaluasi Model", icon=":material/analytics:", url_path="evaluasi")
PAGE_ABOUT = st.Page(page_about, title="Tentang Sistem", icon=":material/info:", url_path="tentang")
PAGES = [PAGE_DASH, PAGE_DETECT, PAGE_GUIDE, PAGE_PROC, PAGE_EVAL, PAGE_ABOUT]
try:
    nav = st.navigation(PAGES, position="hidden")
except TypeError:
    nav = st.navigation(PAGES)

with st.sidebar:
    md(f'<div class="brand"><div class="logo">🍅</div><div><div class="name">{APP_NAME}</div><div class="tag">{APP_TAG}</div></div></div>')
    md(f'<div class="mcard"><div class="av">Y</div><div><div class="n">{esc(TR["arch"])}</div><div class="r">{len(CLASS_NAMES)} kelas · siap</div></div></div>')
    md('<div class="menu-label">MENU UTAMA</div>')
    for p in PAGES:
        st.page_link(p)
    md('<div class="side-sep"></div>')
    st.toggle("Mode gelap", key="dark")
    md(f'<div class="side-foot">{esc(TR["arch"])} · best.pt<br>Input citra RGB {TR["imgsz"]} × {TR["imgsz"]}<br>{len(CLASS_NAMES)} kelas deteksi</div>')

inject_theme(bool(st.session_state.get("dark", False)))
nav.run()