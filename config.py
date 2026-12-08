"""Semua pengaturan SignDesk ada di sini.

Kenapa satu file? Supaya training, demo real-time, dan aplikasi memakai angka
yang sama. Ubah angka di sini, jangan di-hardcode di file lain.
Catatan tim: file ini hanya diubah lewat kesepakatan bersama.
"""

from pathlib import Path

# ---------- Path folder ----------
# Path dihitung dari lokasi file ini, jadi aman dijalankan dari folder mana pun.
BASE_DIR = Path(__file__).resolve().parent
RAW_IMAGES_DIR = BASE_DIR / "data" / "raw_images"
LANDMARKS_DIR = BASE_DIR / "data" / "landmarks"
MODELS_DIR = BASE_DIR / "models"
ASSETS_ALFABET_DIR = BASE_DIR / "assets" / "alfabet"
ASSETS_KAMUS_DIR = BASE_DIR / "assets" / "kamus"
REPORTS_DIR = BASE_DIR / "reports"

MODEL_PATH = MODELS_DIR / "model_terbaik.joblib"

# ---------- Label ----------
HURUF = [chr(kode) for kode in range(ord("A"), ord("Z") + 1)]  # A-Z
HURUF_EKSPERIMENTAL = ["J", "Z"]  # kemungkinan bergerak; di MVP dianggap pose statis

# ---------- Kamera ----------
INDEKS_KAMERA = 0        # coba 1 atau 2 jika kamera tidak terbuka
LEBAR_KAMERA = 640
TINGGI_KAMERA = 480
TARGET_FPS_KAMERA = 30   # target FPS kamera agar tampilan video lebih halus
CERMINKAN_KAMERA = True  # tampilan mirror agar natural bagi pengguna

# ---------- MediaPipe ----------
MAKS_TANGAN = 2
PRIORITASKAN_MEDIAPIPE_TASKS = True  # utamakan HandLandmarker (Tasks API) agar deteksi ganda lebih minim
MIN_KEYAKINAN_DETEKSI = 0.55         # tangan ke-2 yang saling menutupi (M/N/Y) tetap stabil; ghost hand ditahan anti-duplikat
MIN_KEYAKINAN_KEHADIRAN = 0.55       # ambang kehadiran tangan khusus MediaPipe Tasks API
MIN_KEYAKINAN_TRACKING = 0.58
SMOOTHING_LANDMARK_ALPHA = 0.78      # cadangan EMA (tetap disimpan demi kompatibilitas)
GUNAKAN_SENSOR_LENGAN_Z = True       # aktifkan sensor pose 1 lengan KHUSUS untuk verifikasi huruf Z

# ---------- Pelacakan & Penghalusan Real-Time (One Euro Filter + Anti-Blinking) ----------
# Kecepatan dihitung dari 5 titik telapak kaku 2D + deadzone agar jitter oklusi jari/z (M/N/Y) tidak memicu beta
ONE_EURO_MIN_CUTOFF = 1.8            # halus saat 1 tangan atau 2 tangan terpisah (rentang: 1.2 - 2.5)
ONE_EURO_MIN_CUTOFF_DEKAT = 1.1      # redaman ekstra saat 2 tangan berdekatan/bersentuhan (M, N, Y, Q, W)
ONE_EURO_BETA = 20.0                 # tetap super responsif (~10 ms) saat tangan bergeser di skala 0..1
ONE_EURO_D_CUTOFF = 2.0              # cepat mendeteksi awal pergeseran tangan
ONE_EURO_DEADZONE = 0.07             # ambang kecepatan minimum telapak 2D sebelum beta aktif (menahan jitter diam)

# Anti-duplikat (mencegah 1 tangan terbaca 2x, tetap aman untuk 2 tangan BISINDO yang bersentuhan)
AMBANG_IOU_DUPLIKAT = 0.55
AMBANG_JARAK_PERGELANGAN_DUPLIKAT = 0.35

# Anti-blinking (konfirmasi tangan muncul & tahan sesaat saat motion blur)
FRAME_KONFIRMASI_TANGAN = 2          # tangan baru harus muncul >= 2 frame beruntun sebelum ditampilkan
FRAME_TAHAN_TANGAN_HILANG = 2        # tahan posisi terakhir 2 frame saat hilang sesaat
JARAK_COCOK_TRACKER_MAKS = 0.28      # jarak maks pencocokan ID tangan antar frame (koordinat 0-1)

# ---------- Penstabil prediksi ----------
JUMLAH_FRAME_VOTING = 8       # N prediksi terakhir untuk voting
AMBANG_KEYAKINAN = 0.70       # di bawah ini prediksi diabaikan
DETIK_STABIL = 1.0            # huruf harus stabil selama ini sebelum masuk teks
DETIK_JEDA_HURUF_SAMA = 1.0   # jeda/perubahan sebelum huruf sama boleh masuk lagi

# ---------- Kontrol Teks Hands-Free (Auto-Space & Gestur Kontrol) ----------
KONTROL_GESTUR_AKTIF = True   # aktifkan gestur kontrol: 🖐️ Spasi, 👎 Hapus, 🖐️🖐️ Reset
AUTO_SPASI_AKTIF = True       # otomatis tambah spasi saat tangan diturunkan/kosong setelah kata
DETIK_AUTO_SPASI = 1.8        # durasi tanpa tangan sebelum otomatis menyisipkan 1 spasi
DETIK_TAHAN_SPASI = 0.85      # tahan 1 telapak terbuka (🖐️) untuk Spasi
DETIK_TAHAN_HAPUS = 0.90      # tahan jempol ke bawah (👎) untuk Hapus 1 huruf
DETIK_TAHAN_RESET = 1.80      # tahan 2 telapak terbuka (🖐️🖐️) untuk Reset semua teks

# ---------- Penyaring Pose Non-Isyarat (OOD / Gerbang Geometri) ----------
# Menolak pose netral/asing (mis. telapak terbuka '5') agar tidak dipaksa jadi huruf Q/O/L
AMBANG_OOD_1_TANGAN = 0.23    # jarak RMS 3D maks untuk huruf 1 tangan
AMBANG_OOD_2_TANGAN = 0.27    # jarak RMS 3D maks untuk huruf 2 tangan
MARGIN_PROBABILITAS_MIN = 0.15  # selisih minimal antara top-1 dan top-2 agar tidak ragu-ragu
# Pengaman kontak antar-tangan untuk huruf 2-tangan (rasio terhadap ukuran rata-rata tangan)
TOLERANSI_CELAH_2_TANGAN = 0.14       # toleransi celah terdekat antar 2 tangan di atas p95 kelas
TOLERANSI_PERGELANGAN_2_TANGAN = 0.45  # toleransi jarak pergelangan kiri-kanan di atas p95 kelas

# ---------- Ekstraksi dari dataset gambar ----------
EKSTENSI_GAMBAR = (".jpg", ".jpeg", ".png", ".bmp")
FILE_CSV_GAMBAR = LANDMARKS_DIR / "landmarks_dari_gambar.csv"
# Regex untuk mengambil person_id dari NAMA FILE (grup pertama = id).
# Contoh: r"^(P\d+)_" untuk file "P01_A_003.jpg". None = tidak dipakai (person_id = "unknown").
POLA_PERSON_ID = None

# ---------- Pengumpulan data webcam ----------
FILE_CSV_WEBCAM = LANDMARKS_DIR / "landmarks_webcam.csv"
JEDA_REKAM_DETIK = 0.15            # jarak minimal antar sampel saat SPASI ditahan
MAKS_SAMPEL_PER_HURUF_SESI = 150   # batas wajar per huruf per sesi (agar data bervariasi)

# Apakah fitur dihitung dari frame yang sudah DICERMINKAN (seperti yang dilihat pengguna)?
# WAJIB sama di pengumpulan data dan real-time. Dataset gambar tidak dicerminkan,
# jadi default False (deteksi pada frame asli, mirror hanya untuk tampilan).
# Jika akurasi real-time buruk padahal evaluasi bagus, coba ubah ke True lalu uji ulang.
FITUR_DARI_FRAME_CERMIN = False

# ---------- Pelatihan ----------
RASIO_UJI = 0.2
RANDOM_SEED = 42
RF_JUMLAH_POHON = 300
MLP_LAPISAN = (128, 64)
MLP_MAKS_ITERASI = 500
FILE_GAMBAR_CONFUSION = REPORTS_DIR / "confusion_matrix.png"

# ---------- Kamus Gestur Kustom (User-Defined) ----------
FILE_KAMUS_KUSTOM = BASE_DIR / "data" / "kamus_kustom.json"
AMBANG_JARAK_KAMUS = 0.22       # jarak RMS maksimal agar dianggap cocok (>= AMBANG_KEYAKINAN)
JUMLAH_SAMPEL_KAMUS = 12        # jumlah frame yang direkam saat menambah 1 gestur baru
JEDA_SIAP_KAMUS_DETIK = 2.0     # hitungan mundur persiapan sebelum merekam gestur
