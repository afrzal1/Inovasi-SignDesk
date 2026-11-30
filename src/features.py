"""Ekstraksi fitur tangan (DIPAKAI BERSAMA oleh training dan real-time).

Kenapa satu file bersama? Bug paling umum di proyek seperti ini adalah
"akurat saat training, ngawur saat dipakai" karena cara menghitung fitur
berbeda. Dengan satu fungsi yang sama, hal itu tidak bisa terjadi.

Alur:
  gambar -> MediaPipe Hands -> landmark tiap tangan (21 titik x,y,z)
         -> urutkan tangan kiri ke kanan di layar
         -> normalisasi bersama (pusat + skala)
         -> padding nol jika 1 tangan + penanda jumlah tangan
         -> vektor berukuran tetap (127 angka)
"""

import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np

import config

TITIK_PER_TANGAN = 21
NILAI_PER_TITIK = 3  # x, y, z
UKURAN_TANGAN = TITIK_PER_TANGAN * NILAI_PER_TITIK  # 63
UKURAN_FITUR = config.MAKS_TANGAN * UKURAN_TANGAN + 1  # 126 + 1 penanda = 127
INDEKS_PERGELANGAN = 0  # landmark 0 = pergelangan tangan (wrist)


# ----------------------------------------------------------------------
# Bagian 1: hitungan murni (tanpa MediaPipe, mudah diuji)
# ----------------------------------------------------------------------

def urutkan_tangan(daftar_tangan):
    """Urutkan tangan dari kiri ke kanan di layar berdasarkan x pergelangan.

    Kenapa bukan label Left/Right MediaPipe? Label itu bisa tertukar saat
    gambar dicerminkan, sehingga fitur training dan real-time jadi berbeda.
    """
    return sorted(daftar_tangan, key=lambda tangan: tangan[INDEKS_PERGELANGAN][0])


def normalisasi_bersama(daftar_tangan):
    """Normalisasi SEMUA titik dari semua tangan sekaligus.

    Contoh angka sederhana (2 titik saja, 1 dimensi biar mudah dibayangkan):
      titik = [0.4, 0.8]
      1) pusat = rata-rata = 0.6
      2) dikurangi pusat   = [-0.2, +0.2]
      3) jarak maksimum    = 0.2
      4) dibagi skala      = [-1, +1]
    Hasilnya tidak peduli tangan berada di pojok mana atau sebesar apa di
    kamera. Karena pusat dan skala dihitung untuk SEMUA titik bersama, jarak
    relatif antara tangan kiri dan kanan tetap terjaga (penting untuk huruf
    dua tangan).
    """
    semua_titik = np.vstack(daftar_tangan)          # bentuk (jumlah_titik, 3)
    pusat = semua_titik.mean(axis=0)                 # rata-rata x, y, z
    titik_geser = semua_titik - pusat
    jarak = np.linalg.norm(titik_geser, axis=1)      # jarak tiap titik ke pusat
    skala = jarak.max()
    if skala < 1e-9:                                 # hindari bagi nol
        skala = 1.0
    titik_normal = titik_geser / skala

    # Pecah kembali menjadi per tangan
    hasil = []
    awal = 0
    for tangan in daftar_tangan:
        akhir = awal + len(tangan)
        hasil.append(titik_normal[awal:akhir])
        awal = akhir
    return hasil


def landmark_ke_fitur(daftar_tangan):
    """Ubah landmark (list array 21x3 per tangan) menjadi vektor fitur tetap.

    Kembalikan None jika tidak ada tangan.
    """
    if not daftar_tangan:
        return None

    daftar_tangan = [np.asarray(t, dtype=np.float64) for t in daftar_tangan]
    daftar_tangan = urutkan_tangan(daftar_tangan)[: config.MAKS_TANGAN]
    daftar_tangan = normalisasi_bersama(daftar_tangan)

    jumlah_tangan = len(daftar_tangan)
    vektor = np.zeros(UKURAN_FITUR, dtype=np.float32)
    for nomor, tangan in enumerate(daftar_tangan):
        awal = nomor * UKURAN_TANGAN
        vektor[awal:awal + UKURAN_TANGAN] = tangan.flatten()
    # Slot tangan ke-2 sudah nol jika hanya 1 tangan (padding).
    vektor[-1] = jumlah_tangan  # fitur penanda jumlah tangan
    return vektor


def nama_kolom_fitur():
    """Nama kolom untuk CSV: t1_x0, t1_y0, t1_z0, ... t2_z20, jumlah_tangan."""
    kolom = []
    for nomor_tangan in (1, 2):
        for titik in range(TITIK_PER_TANGAN):
            for sumbu in ("x", "y", "z"):
                kolom.append(f"t{nomor_tangan}_{sumbu}{titik}")
    kolom.append("jumlah_tangan")
    return kolom


def cerminkan_fitur(matriks_fitur):
    """Buat versi cermin horizontal (flip kiri-kanan) dari matriks fitur (N, 127).

    Kenapa perlu?
    1) Rekaman webcam yang dicerminkan (mirror) vs foto dataset punya arah X
       yang terbalik; tanpa ini, tangan kiri dan kanan tertukar (t1 <-> t2)
       dan akurasi jatuh drastis.
    2) Sekaligus membuat model mengenali penutur kidal maupun tangan kanan.
    """
    hasil = np.array(matriks_fitur, dtype=np.float32, copy=True)
    t1 = hasil[:, :UKURAN_TANGAN].copy()
    t2 = hasil[:, UKURAN_TANGAN : 2 * UKURAN_TANGAN].copy()

    # Balik tanda koordinat x (indeks 0, 3, 6, ..., 60) pada kedua slot tangan
    t1[:, 0::3] *= -1.0
    t2[:, 0::3] *= -1.0

    # Jika 2 tangan, setelah dicerminkan posisi kiri-kanan bertukar (t1 <-> t2)
    dua_tangan = hasil[:, -1] > 1.5
    hasil[:, :UKURAN_TANGAN] = np.where(dua_tangan[:, None], t2, t1)
    hasil[:, UKURAN_TANGAN : 2 * UKURAN_TANGAN] = np.where(dua_tangan[:, None], t1, t2)
    return hasil


# ----------------------------------------------------------------------
# Bagian 2: MediaPipe (mendukung mp.solutions dan MediaPipe Tasks 1.x)
# ----------------------------------------------------------------------

MODEL_TASK_PATH = config.MODELS_DIR / "hand_landmarker.task"
MODEL_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
_KUNCI_UNDUH_TASK = threading.Lock()


def pastikan_model_hand_landmarker():
    """Pastikan file model hand_landmarker.task tersedia di models/ (unduh jika belum ada)."""
    if MODEL_TASK_PATH.exists() and MODEL_TASK_PATH.stat().st_size > 0:
        return MODEL_TASK_PATH
    with _KUNCI_UNDUH_TASK:
        if MODEL_TASK_PATH.exists() and MODEL_TASK_PATH.stat().st_size > 0:
            return MODEL_TASK_PATH
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        tmp_path = MODEL_TASK_PATH.with_suffix(".task.tmp")
        try:
            urllib.request.urlretrieve(MODEL_TASK_URL, str(tmp_path))
            tmp_path.replace(MODEL_TASK_PATH)
        except Exception as error:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Gagal mengunduh model MediaPipe hand_landmarker.task ke {MODEL_TASK_PATH}: {error}"
            ) from error
    return MODEL_TASK_PATH


class _DetektorHandLandmarker:
    """Pembungkus thread-safe untuk MediaPipe Tasks HandLandmarker (MediaPipe >= 0.10.30 / 1.x)."""

    def __init__(self, gambar_statis=False):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        model_path = pastikan_model_hand_landmarker()
        mode = mp_vision.RunningMode.IMAGE if gambar_statis else mp_vision.RunningMode.VIDEO
        opsi = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=model_path.read_bytes()),
            running_mode=mode,
            num_hands=config.MAKS_TANGAN,
            min_hand_detection_confidence=config.MIN_KEYAKINAN_DETEKSI,
            min_hand_presence_confidence=config.MIN_KEYAKINAN_DETEKSI,
            min_tracking_confidence=config.MIN_KEYAKINAN_TRACKING,
        )
        self._mp = mp
        self._gambar_statis = gambar_statis
        self._landmarker = mp_vision.HandLandmarker.create_from_options(opsi)
        self._kunci = threading.Lock()
        self._last_ts_ms = 0

    def deteksi_rgb(self, gambar_rgb):
        gambar_rgb = np.ascontiguousarray(gambar_rgb, dtype=np.uint8)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=gambar_rgb)
        with self._kunci:
            if self._landmarker is None:
                return []
            if self._gambar_statis:
                hasil = self._landmarker.detect(mp_image)
            else:
                sekarang_ms = int(time.monotonic() * 1000)
                ts_ms = max(self._last_ts_ms + 1, sekarang_ms)
                self._last_ts_ms = ts_ms
                hasil = self._landmarker.detect_for_video(mp_image, ts_ms)
        if not hasil or not hasil.hand_landmarks:
            return []
        return [
            np.array([[p.x, p.y, p.z] for p in tangan], dtype=np.float64)
            for tangan in hasil.hand_landmarks
        ]

    def close(self):
        with self._kunci:
            if self._landmarker is not None:
                self._landmarker.close()
                self._landmarker = None


class _DetektorLegacy:
    """Pembungkus thread-safe untuk mp.solutions.hands (MediaPipe <= 0.10.x)."""

    def __init__(self, hands_obj):
        self._hands = hands_obj
        self._kunci = threading.Lock()

    def deteksi_rgb(self, gambar_rgb):
        with self._kunci:
            if self._hands is None:
                return []
            hasil = self._hands.process(gambar_rgb)
        if not hasil or not hasil.multi_hand_landmarks:
            return []
        return [
            np.array([[p.x, p.y, p.z] for p in tangan.landmark], dtype=np.float64)
            for tangan in hasil.multi_hand_landmarks
        ]

    def close(self):
        with self._kunci:
            if self._hands is not None:
                self._hands.close()
                self._hands = None


def buat_detektor(gambar_statis=False):
    """Buat detektor tangan MediaPipe (otomatis memilih API Tasks atau Solutions).

    gambar_statis=True untuk dataset foto (tiap gambar berdiri sendiri),
    False untuk video (MediaPipe melacak tangan antar frame, lebih cepat).
    Ingat panggil detektor.close() setelah selesai.
    """
    try:
        import mediapipe as mp
    except ImportError as error:
        raise RuntimeError(
            f"MediaPipe tidak bisa dimuat. Pastikan `pip install mediapipe` berhasil. Detail: {error}"
        ) from error

    if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
        hands_obj = mp.solutions.hands.Hands(
            static_image_mode=gambar_statis,
            max_num_hands=config.MAKS_TANGAN,
            min_detection_confidence=config.MIN_KEYAKINAN_DETEKSI,
            min_tracking_confidence=config.MIN_KEYAKINAN_TRACKING,
        )
        return _DetektorLegacy(hands_obj)

    if hasattr(mp, "tasks"):
        return _DetektorHandLandmarker(gambar_statis=gambar_statis)

    raise RuntimeError(
        "Versi MediaPipe yang terpasang tidak mendukung solutions maupun tasks HandLandmarker."
    )


def deteksi_landmark(gambar_bgr, detektor):
    """Jalankan MediaPipe pada satu gambar BGR (format OpenCV).

    Kembalikan list array (21, 3) per tangan, atau list kosong jika tidak ada.
    Koordinat x,y MediaPipe sudah berskala 0-1 terhadap lebar/tinggi gambar.
    """
    import cv2

    gambar_rgb = cv2.cvtColor(gambar_bgr, cv2.COLOR_BGR2RGB)  # MediaPipe butuh RGB
    if hasattr(detektor, "deteksi_rgb"):
        return detektor.deteksi_rgb(gambar_rgb)

    hasil = detektor.process(gambar_rgb)
    if not hasil.multi_hand_landmarks:
        return []
    daftar_tangan = []
    for tangan in hasil.multi_hand_landmarks:
        titik = np.array([[p.x, p.y, p.z] for p in tangan.landmark], dtype=np.float64)
        daftar_tangan.append(titik)
    return daftar_tangan


def siapkan_frame_untuk_deteksi(frame_bgr):
    """Tentukan frame yang dikirim ke detektor (cermin atau asli).

    Pengumpulan data dan real-time WAJIB memakai fungsi ini supaya orientasi
    kiri-kanan sama; kalau tidak, fitur training dan real-time akan berbeda.
    """
    import cv2

    if config.FITUR_DARI_FRAME_CERMIN:
        return cv2.flip(frame_bgr, 1)
    return frame_bgr


def ekstrak_fitur(gambar_bgr, detektor):
    """Fungsi utama: gambar -> vektor fitur (127 angka) atau None."""
    return landmark_ke_fitur(deteksi_landmark(gambar_bgr, detektor))


def ekstrak_fitur_dan_landmark(gambar_bgr, detektor):
    """Sama seperti ekstrak_fitur, tapi juga mengembalikan landmark mentah.

    Berguna untuk menggambar overlay di real-time. Hasil: (vektor|None, landmark).
    """
    landmark = deteksi_landmark(gambar_bgr, detektor)
    return landmark_ke_fitur(landmark), landmark
