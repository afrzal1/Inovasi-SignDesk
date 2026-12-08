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

import math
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


def augmentasi_rotasi_jitter(matriks_fitur, label, seed=42):
    """Perkaya data latih dengan variasi rotasi 2D ringan & noise landmark (simulasi kamera jauh).

    Membantu model lebih tahan terhadap sedikit kemiringan pergelangan serta
    ketidakpresisian titik landmark saat posisi tangan lebih jauh dari kamera.
    """
    X = np.asarray(matriks_fitur, dtype=np.float32)
    y = np.asarray(label)
    rng = np.random.default_rng(seed)

    daftar_X = [X]
    daftar_y = [y]

    # Dua tingkat variasi ringan: miring ±7° + jitter 0.012, dan miring ±10° + jitter 0.020
    for sudut_maks, sigma_noise in ((0.12, 0.012), (0.18, 0.020)):
        X_aug = X.copy()
        sudut = rng.uniform(-sudut_maks, sudut_maks, size=len(X))
        cos_a = np.cos(sudut).astype(np.float32)
        sin_a = np.sin(sudut).astype(np.float32)

        for i in range(len(X_aug)):
            nh = 2 if X_aug[i, -1] > 1.5 else 1
            dim = nh * UKURAN_TANGAN
            pts = X_aug[i, :dim].reshape(-1, 3)

            x_lama = pts[:, 0].copy()
            y_lama = pts[:, 1].copy()
            pts[:, 0] = x_lama * cos_a[i] - y_lama * sin_a[i]
            pts[:, 1] = x_lama * sin_a[i] + y_lama * cos_a[i]

            pts += rng.normal(0.0, sigma_noise, size=pts.shape).astype(np.float32)
            pts -= pts.mean(axis=0)
            skala = float(np.linalg.norm(pts, axis=1).max())
            if skala > 1e-9:
                pts /= skala

            X_aug[i, :dim] = pts.flatten()
            if nh == 1:
                X_aug[i, UKURAN_TANGAN : 2 * UKURAN_TANGAN] = 0.0
            X_aug[i, -1] = float(nh)

        daftar_X.append(X_aug)
        daftar_y.append(y)

    return np.vstack(daftar_X), np.concatenate(daftar_y)


_INDEKS_UJUNG_JARI = (4, 8, 12, 16, 20)  # ibu jari, telunjuk, tengah, manis, kelingking
_INDEKS_SENDI_PIP = (3, 6, 10, 14, 18)


def rasio_kelurusan_jari(vektor_127):
    """Hitung rasio kelurusan 5 jari (jarak ujung/sendi PIP ke pergelangan) untuk tiap tangan.

    Nilai > ~1.1 berarti jari lurus; < ~0.9 berarti jari tertekuk.
    Invarian terhadap jarak kamera dan tidak bergantung pada tangan kiri/kanan.
    """
    v = np.asarray(vektor_127, dtype=np.float32)
    jumlah_tangan = 2 if round(float(v[-1])) >= 2 else 1
    hasil = []
    for h in range(jumlah_tangan):
        pts = v[h * UKURAN_TANGAN : (h + 1) * UKURAN_TANGAN].reshape(TITIK_PER_TANGAN, 3)
        pergelangan = pts[0]
        d_ujung = np.linalg.norm(pts[list(_INDEKS_UJUNG_JARI)] - pergelangan, axis=1)
        d_pip = np.linalg.norm(pts[list(_INDEKS_SENDI_PIP)] - pergelangan, axis=1)
        hasil.append(d_ujung / (d_pip + 1e-5))
    return hasil


def hitung_jarak_antar_tangan(vektor_127):
    """Hitung (celah_terdekat_rel, jarak_pergelangan_rel) untuk pose 2 tangan.

    Kedua jarak dibagi ukuran rata-rata tangan (2D xy) sehingga 100% kebal terhadap
    perubahan jarak kamera (dekat/jauh). Kembalikan (0.0, 0.0) jika hanya 1 tangan.
    """
    v = np.asarray(vektor_127, dtype=np.float32)
    if round(float(v[-1])) < 2:
        return 0.0, 0.0

    h1 = v[:UKURAN_TANGAN].reshape(TITIK_PER_TANGAN, 3)[:, :2]
    h2 = v[UKURAN_TANGAN : 2 * UKURAN_TANGAN].reshape(TITIK_PER_TANGAN, 3)[:, :2]

    ukuran1 = float(np.linalg.norm(h1 - h1[0:1], axis=1).max())
    ukuran2 = float(np.linalg.norm(h2 - h2[0:1], axis=1).max())
    ukuran_rata = 0.5 * (ukuran1 + ukuran2)
    if ukuran_rata < 1e-5:
        return 0.0, 0.0

    # Matriks jarak 21x21 antar semua titik tangan 1 dan tangan 2 (hanya ~0.04 ms)
    selisih = h1[:, None, :] - h2[None, :, :]
    jarak_mat = np.linalg.norm(selisih, axis=2)
    celah_min = float(jarak_mat.min()) / ukuran_rata
    jarak_pergelangan = float(jarak_mat[0, 0]) / ukuran_rata
    return celah_min, jarak_pergelangan


def jempol_terbuka_untuk_L(vektor_127):
    """Cek apakah ibu jari menjulur keluar (huruf L) bukan melipat ke dalam (angka 1).

    Invarian terhadap jarak kamera dan tangan kiri/kanan:
    - Pada L asli: ujung jempol (lm4) menjauh dari pangkal kelingking (lm17) dibanding
      sendi jempol (lm2), sehingga rasio d(4,17)/d(2,17) >= 1.25 dan d(4,9)/skala >= 0.32.
    - Pada angka 1: jempol melipat ke dalam telapak, rasio d(4,17)/d(2,17) ~ 0.45-0.74.
    """
    v = np.asarray(vektor_127, dtype=np.float32)
    pts = v[:UKURAN_TANGAN].reshape(TITIK_PER_TANGAN, 3)[:, :2]
    skala = float(np.linalg.norm(pts - pts[0:1], axis=1).max())
    if skala < 1e-5:
        return False

    d_ujung_kelingking = float(np.linalg.norm(pts[4] - pts[17]))
    d_sendi_kelingking = float(np.linalg.norm(pts[2] - pts[17])) + 1e-5
    rasio_keluar = d_ujung_kelingking / d_sendi_kelingking

    d_ujung_tengah = float(np.linalg.norm(pts[4] - pts[9])) / skala
    return rasio_keluar >= 1.15 and d_ujung_tengah >= 0.30


# Token kontrol hands-free (dipakai bersama oleh features, stabilizer, app, dan realtime)
KONTROL_SPASI = "__SPASI__"
KONTROL_HAPUS = "__HAPUS__"
KONTROL_RESET = "__RESET__"
SEMUA_KONTROL = (KONTROL_SPASI, KONTROL_HAPUS, KONTROL_RESET)


def _telapak_terbuka_tegak(pts_21x3):
    """Cek apakah 1 tangan adalah telapak terbuka lebar menghadap tegak (🖐️ / angka 5)."""
    pts = np.asarray(pts_21x3, dtype=np.float64)
    w = pts[0]
    skala = float(np.linalg.norm(pts[:, :2] - w[None, :2], axis=1).max())
    if skala < 1e-5:
        return False

    tips = pts[[8, 12, 16, 20]]
    pips = pts[[6, 10, 14, 18]]
    mcps = pts[[5, 9, 13, 17]]

    # 1. Ke-4 jari utama lurus dan mengarah tegak ke atas (menghindari E/Z horizontal)
    d_tip = np.linalg.norm(tips - w, axis=1)
    d_pip = np.linalg.norm(pips - w, axis=1)
    if float((d_tip / (d_pip + 1e-5)).min()) < 1.15:
        return False

    naik_y = mcps[:, 1] - tips[:, 1]
    if float(naik_y.min()) < 0.22 * skala:
        return False

    dy_tengah = float(w[1] - pts[12, 1])
    dx_tengah = abs(float(pts[12, 0] - w[0]))
    if dy_tengah < 0.55 * skala or dy_tengah < 1.25 * dx_tengah:
        return False

    # 2. Ibu jari terbuka keluar & menjauh dari jari telunjuk
    d_th_pinky = float(np.linalg.norm(pts[4, :2] - pts[17, :2]))
    d_mcp_pinky = float(np.linalg.norm(pts[2, :2] - pts[17, :2])) + 1e-5
    if (d_th_pinky / d_mcp_pinky) < 1.18:
        return False

    d_th_idx = float(np.linalg.norm(pts[4, :2] - pts[8, :2])) / skala
    return d_th_idx >= 0.30


def _jempol_ke_bawah(pts_21x3):
    """Cek apakah 1 tangan membentuk gestur jempol ke bawah (👎) untuk Hapus 1 huruf."""
    pts = np.asarray(pts_21x3, dtype=np.float64)
    w = pts[0]
    skala = float(np.linalg.norm(pts[:, :2] - w[None, :2], axis=1).max())
    if skala < 1e-5:
        return False

    # 1. Ibu jari mengarah jelas ke bawah dan menjadi titik paling bawah di tangan
    v_th = pts[4, :2] - pts[2, :2]
    if v_th[1] < 0.22 * skala or v_th[1] < 1.25 * abs(v_th[0]):
        return False

    y_lain_maks = float(pts[[0, 5, 8, 12, 16, 20], 1].max())
    if pts[4, 1] <= y_lain_maks + 0.05 * skala:
        return False

    # 2. Minimal 3 dari 4 jari lainnya mengepal/menekuk ke arah telapak
    tips = pts[[8, 12, 16, 20]]
    pips = pts[[6, 10, 14, 18]]
    pusat_telapak = 0.5 * (pts[0, :2] + pts[9, :2])
    d_tip_telapak = np.linalg.norm(tips[:, :2] - pusat_telapak[None, :], axis=1) / skala
    d_pip_telapak = np.linalg.norm(pips[:, :2] - pusat_telapak[None, :], axis=1) / skala
    return int(np.sum(d_tip_telapak <= d_pip_telapak * 1.08)) >= 3


def deteksi_gestur_kontrol(daftar_tangan, vektor_127=None):
    """Deteksi gestur kontrol hands-free (tidak bentrok dengan 26 huruf BISINDO A-Z).

    - 1 telapak terbuka tegak (🖐️)        -> '__SPASI__'
    - 1 tangan jempol ke bawah (👎)       -> '__HAPUS__'
    - 2 telapak terbuka berjauhan (🖐️🖐️) -> '__RESET__'
    """
    if not daftar_tangan:
        return None
    if len(daftar_tangan) == 1:
        pts = daftar_tangan[0]
        if _telapak_terbuka_tegak(pts):
            return KONTROL_SPASI
        if _jempol_ke_bawah(pts):
            return KONTROL_HAPUS
        return None
    if len(daftar_tangan) == 2:
        if _telapak_terbuka_tegak(daftar_tangan[0]) and _telapak_terbuka_tegak(daftar_tangan[1]):
            v = vektor_127 if vektor_127 is not None else landmark_ke_fitur(daftar_tangan)
            celah, _ = hitung_jarak_antar_tangan(v)
            if celah >= 0.15:
                return KONTROL_RESET
    return None


def normalisasi_ulang_matriks(matriks_fitur):
    """Samakan normalisasi 3D untuk semua baris fitur (N, 127).

    Berguna agar CSV lama (yang mungkin dinormalisasi 2D) dan rekaman baru (3D)
    berada pada skala yang 100% seragam dengan ekstraksi real-time.
    """
    hasil = np.array(matriks_fitur, dtype=np.float32, copy=True)
    for i in range(len(hasil)):
        jumlah_tangan = 2 if hasil[i, -1] > 1.5 else 1
        dim = jumlah_tangan * UKURAN_TANGAN
        titik = hasil[i, :dim].reshape(-1, 3)
        titik = titik - titik.mean(axis=0)
        skala = float(np.linalg.norm(titik, axis=1).max())
        if skala > 1e-9:
            titik = titik / skala
        hasil[i, :dim] = titik.flatten()
        if jumlah_tangan == 1:
            hasil[i, UKURAN_TANGAN : 2 * UKURAN_TANGAN] = 0.0
        hasil[i, -1] = float(jumlah_tangan)
    return hasil


# Pasangan koneksi tulang tangan (21 landmark MediaPipe) untuk overlay skeleton
KONEKSI_TANGAN = (
    (0, 1), (1, 2), (2, 3), (3, 4),          # ibu jari
    (0, 5), (5, 6), (6, 7), (7, 8),          # telunjuk
    (5, 9), (9, 10), (10, 11), (11, 12),     # jari tengah
    (9, 13), (13, 14), (14, 15), (15, 16),   # jari manis
    (13, 17), (17, 18), (18, 19), (19, 20),  # kelingking
    (0, 17),                                  # telapak
)


def haluskan_landmark(landmark_baru, landmark_lama, alpha=None):
    """Haluskan pergerakan titik landmark antar frame dengan EMA agar tidak gemetar."""
    if not landmark_baru:
        return []
    if alpha is None:
        alpha = float(getattr(config, "SMOOTHING_LANDMARK_ALPHA", 0.60))
    baru_terurut = [np.asarray(t, dtype=np.float64) for t in urutkan_tangan(landmark_baru)]
    if not landmark_lama or len(landmark_lama) != len(baru_terurut):
        return baru_terurut
    hasil = []
    for t_baru, t_lama in zip(baru_terurut, landmark_lama):
        # Jika tangan berpindah jauh secara tiba-tiba, ikuti langsung agar tidak terasa lag
        pergeseran = float(np.mean(np.abs(t_baru[:, :2] - t_lama[:, :2])))
        if pergeseran > 0.12:
            hasil.append(t_baru)
        else:
            hasil.append(alpha * t_baru + (1.0 - alpha) * t_lama)
    return hasil


def gambar_skeleton_tangan(gambar_bgr, daftar_tangan, cermin_x=False):
    """Gambar garis tulang dan titik sendi tangan secara ringan dan jelas."""
    if not daftar_tangan:
        return
    import cv2

    tinggi, lebar = gambar_bgr.shape[:2]
    for tangan in daftar_tangan:
        koordinat = []
        for x, y, _ in tangan:
            px = int((1.0 - x) * lebar) if cermin_x else int(x * lebar)
            py = int(y * tinggi)
            koordinat.append((px, py))

        for a, b in KONEKSI_TANGAN:
            cv2.line(gambar_bgr, koordinat[a], koordinat[b], (0, 220, 110), 2, cv2.LINE_AA)
        for idx, (px, py) in enumerate(koordinat):
            warna = (0, 255, 255) if idx in (4, 8, 12, 16, 20) else (0, 255, 100)
            radius = 4 if idx in (0, 4, 8, 12, 16, 20) else 3
            cv2.circle(gambar_bgr, (px, py), radius, warna, -1, cv2.LINE_AA)


def prediksi_huruf_terkalibrasi(model, vektor, profil_kelas=None):
    """Prediksi huruf dari vektor 127 angka dengan pengaman jumlah tangan & filter OOD.

    Menolak pose netral/bukan-isyarat (contoh: telapak terbuka seperti angka 5)
    agar tidak dipaksa menjadi huruf yang mirip (seperti Q/O/L).

    Kembalikan tuple: (huruf_atau_None, keyakinan_0_1)
    """
    if model is None or vektor is None:
        return None, 0.0

    v = np.asarray(vektor, dtype=np.float32)
    jumlah_tangan = 2 if round(float(v[-1])) >= 2 else 1
    X = v.reshape(1, -1)

    if not hasattr(model, "predict_proba"):
        return str(model.predict(X)[0]), 1.0

    peluang = np.asarray(model.predict_proba(X)[0], dtype=np.float32).copy()
    daftar_kelas = [str(c) for c in model.classes_]

    # 1. Pengaman jumlah tangan: pose 1 tangan tidak boleh ditebak sebagai huruf 2 tangan (dan sebaliknya)
    if profil_kelas:
        mask = np.array(
            [
                1.0 if (k in profil_kelas and jumlah_tangan in profil_kelas[k].get("tangan_valid", ())) else 0.0
                for k in daftar_kelas
            ],
            dtype=np.float32,
        )
        peluang *= mask
        total = float(peluang.sum())
        if total <= 1e-6:
            return None, 0.0
        peluang /= total

    urutan = np.argsort(peluang)[::-1]
    idx1 = int(urutan[0])
    p1 = float(peluang[idx1])
    p2 = float(peluang[urutan[1]]) if len(urutan) > 1 else 0.0
    label1 = daftar_kelas[idx1]

    # 1b. Verifikasi simetris khusus huruf 2-tangan M vs N (tahan jarak jauh & telapak kiri/kanan):
    #     Pada BISINDO M (3 jari lurus di atas telapak) kedua tangan punya jari manis lurus (rasio > 1.08),
    #     sedangkan pada N (2 jari lurus) salah satu tangan menekuk jari manisnya (rasio < 0.92).
    if jumlah_tangan == 2 and label1 in ("M", "N") and "M" in daftar_kelas and "N" in daftar_kelas:
        rasio_tangan = rasio_kelurusan_jari(v)
        if len(rasio_tangan) == 2:
            # Indeks 3 = jari manis (ring finger)
            kelurusan_manis_min = float(min(rasio_tangan[0][3], rasio_tangan[1][3]))
            idx_m = daftar_kelas.index("M")
            idx_n = daftar_kelas.index("N")
            p_m = float(peluang[idx_m])
            p_n = float(peluang[idx_n])
            if label1 == "N" and kelurusan_manis_min >= 1.08 and p_m >= 0.02:
                label1 = "M"
                p1 = min(1.0, p_m + p_n)
                p2 = float(peluang[urutan[2]]) if len(urutan) > 2 else 0.0
            elif label1 == "M" and kelurusan_manis_min <= 0.92 and p_n >= 0.02:
                label1 = "N"
                p1 = min(1.0, p_m + p_n)
                p2 = float(peluang[urutan[2]]) if len(urutan) > 2 else 0.0

    # 1c. Verifikasi ibu jari khusus huruf L (mencegah gestur angka 1 terbaca sebagai L)
    if jumlah_tangan == 1 and label1 == "L" and not jempol_terbuka_untuk_L(v):
        return None, 0.0

    # 2. Gerbang jarak geometris (OOD): cek kedekatan pose terhadap prototipe kelas terpilih
    if profil_kelas and label1 in profil_kelas:
        bank = profil_kelas[label1].get("bank", {})
        info_bank = bank.get(jumlah_tangan)
        if info_bank is not None:
            prototipe = info_bank["prototipe"]
            dim = jumlah_tangan * UKURAN_TANGAN
            n_titik = jumlah_tangan * TITIK_PER_TANGAN
            selisih = prototipe - v[:dim][None, :]
            jarak_rms = float(np.min(np.sqrt(np.sum(selisih * selisih, axis=1) / n_titik)))

            ambang_dasar = float(
                getattr(config, "AMBANG_OOD_2_TANGAN", 0.27)
                if jumlah_tangan == 2
                else getattr(config, "AMBANG_OOD_1_TANGAN", 0.23)
            )
            radius_p95 = float(info_bank.get("radius_p95", ambang_dasar))
            ambang_kelas = min(ambang_dasar + 0.05, max(ambang_dasar, radius_p95 + 0.06))

            # Pose terlalu jauh dari bentuk asli huruf -> anggap pose netral/tidak dikenal
            if jarak_rms > ambang_kelas:
                return None, 0.0

            # 2b. Pengaman kontak antar-tangan untuk huruf 2-tangan (mencegah Q/W/dll terbaca saat tangan berjauhan)
            if jumlah_tangan == 2 and "celah_p95" in info_bank:
                celah_rel, perg_rel = hitung_jarak_antar_tangan(v)
                tol_celah = float(getattr(config, "TOLERANSI_CELAH_2_TANGAN", 0.14))
                tol_perg = float(getattr(config, "TOLERANSI_PERGELANGAN_2_TANGAN", 0.45))
                batas_celah = float(info_bank["celah_p95"]) + tol_celah
                batas_perg = float(info_bank.get("pergelangan_p95", 2.0)) + tol_perg

                if celah_rel > batas_celah or perg_rel > batas_perg:
                    return None, 0.0

                # Penalti halus bila celah mulai menjauh mendekati batas
                mulai_penalti = batas_celah * 0.78
                if celah_rel > mulai_penalti:
                    rasio_c = (celah_rel - mulai_penalti) / max(batas_celah - mulai_penalti, 1e-6)
                    p1 *= max(0.0, 1.0 - 0.45 * rasio_c)

            # Penalti halus bila mulai mendekati tepi distribusi kelas
            batas_mulai = ambang_kelas * 0.72
            if jarak_rms > batas_mulai:
                rasio = (jarak_rms - batas_mulai) / max(ambang_kelas - batas_mulai, 1e-6)
                p1 *= max(0.0, 1.0 - 0.55 * rasio)

    # 3. Pengaman margin: jika top-1 dan top-2 terlalu berdekatan, turunkan skor keyakinan
    margin_min = float(getattr(config, "MARGIN_PROBABILITAS_MIN", 0.15))
    margin = p1 - p2
    if margin < margin_min:
        p1 *= 0.45 + 0.55 * (max(0.0, margin) / max(margin_min, 1e-6))

    return label1, float(max(0.0, min(1.0, p1)))


def _hitung_iou_bbox(pts_a, pts_b):
    """Hitung tumpang tindih kotak pembatas (IoU) antara 2 deteksi tangan pada bidang 2D (x, y)."""
    ax1, ay1 = float(pts_a[:, 0].min()), float(pts_a[:, 1].min())
    ax2, ay2 = float(pts_a[:, 0].max()), float(pts_a[:, 1].max())
    bx1, by1 = float(pts_b[:, 0].min()), float(pts_b[:, 1].min())
    bx2, by2 = float(pts_b[:, 0].max()), float(pts_b[:, 1].max())

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-9 else 0.0


def saring_tangan_duplikat(daftar_tangan, daftar_skor=None):
    """Buang deteksi ganda pada 1 tangan yang sama tanpa membuang huruf 2-tangan BISINDO.

    Pada huruf 2-tangan asli (M, N, Q, H, dll.), jari bisa bersentuhan namun pergelangan tangan
    (landmark 0) tetap terpisah jelas; pada bug deteksi ganda, kotak pembatas sangat bertumpuk
    DAN posisi pergelangan kedua deteksi hampir identik.
    """
    if not daftar_tangan or len(daftar_tangan) < 2:
        return list(daftar_tangan) if daftar_tangan else []

    ambang_iou = float(getattr(config, "AMBANG_IOU_DUPLIKAT", 0.55))
    ambang_wrist = float(getattr(config, "AMBANG_JARAK_PERGELANGAN_DUPLIKAT", 0.35))

    if not daftar_skor or len(daftar_skor) != len(daftar_tangan):
        daftar_skor = [1.0] * len(daftar_tangan)

    # Pertahankan deteksi dengan skor keyakinan tertinggi terlebih dahulu
    urutan = sorted(range(len(daftar_tangan)), key=lambda i: float(daftar_skor[i]), reverse=True)
    terpilih = []

    for idx in urutan:
        kandidat = np.asarray(daftar_tangan[idx], dtype=np.float64)
        duplikat = False
        for t_ada in terpilih:
            iou = _hitung_iou_bbox(kandidat, t_ada)
            ukuran_a = float(np.linalg.norm(kandidat[:, :2] - kandidat[0:1, :2], axis=1).max())
            ukuran_b = float(np.linalg.norm(t_ada[:, :2] - t_ada[0:1, :2], axis=1).max())
            ukuran_rata = max(0.5 * (ukuran_a + ukuran_b), 1e-5)

            jarak_wrist = float(np.linalg.norm(kandidat[0, :2] - t_ada[0, :2])) / ukuran_rata
            jarak_rata = float(np.linalg.norm(kandidat[:, :2] - t_ada[:, :2], axis=1).mean()) / ukuran_rata

            if (iou >= ambang_iou and jarak_wrist <= ambang_wrist) or jarak_rata <= 0.22:
                duplikat = True
                break
        if not duplikat:
            terpilih.append(kandidat)

    return terpilih


class _OneEuroFilterArray:
    """One Euro Filter adaptif untuk array landmark (21x3): halus saat diam/oklusi, responsif saat geser.

    Menggunakan kecepatan 5 titik telapak kaku (pergelangan & 4 pangkal jari) pada bidang 2D (x, y)
    dengan deadzone agar jitter oklusi ujung jari dan sumbu z saat 2 tangan berdekatan (M, N, Y)
    tidak memicu beta, namun tetap langsung responsif (~10 ms) begitu tangan benar-benar bergeser.
    """

    _INDEKS_TELAPAK_KAKU = (0, 5, 9, 13, 17)

    def __init__(self, min_cutoff=1.8, beta=20.0, d_cutoff=2.0, deadzone=0.07):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.deadzone = float(deadzone)
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def filter(self, x, t_detik, min_cutoff_override=None):
        x = np.asarray(x, dtype=np.float64)
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x.copy()
            self._dx_prev = np.zeros_like(x)
            self._t_prev = t_detik
            return x.copy()

        dt = max(t_detik - self._t_prev, 1.0 / 120.0)
        self._t_prev = t_detik

        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        if dx_hat.ndim == 2 and dx_hat.shape[0] >= 18 and dx_hat.shape[1] >= 2:
            kecepatan_telapak = float(
                np.mean(np.linalg.norm(dx_hat[list(self._INDEKS_TELAPAK_KAKU), :2], axis=1))
            )
        else:
            kecepatan_telapak = float(np.mean(np.abs(dx_hat)))

        kecepatan_efektif = max(0.0, kecepatan_telapak - self.deadzone)
        min_c = self.min_cutoff if min_cutoff_override is None else float(min_cutoff_override)
        cutoff = min_c + self.beta * kecepatan_efektif
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat.copy()


class PelacakTanganHalus:
    """Pelacak temporal khusus video real-time: anti-blinking, ID stabil, dan One Euro Filter.

    Hanya dipakai pada video real-time (app.py / realtime.py), BUKAN ekstraksi foto statis.
    """

    def __init__(self, maks_tangan=None):
        self.maks_tangan = int(maks_tangan or config.MAKS_TANGAN)
        self.min_cutoff = float(getattr(config, "ONE_EURO_MIN_CUTOFF", 1.8))
        self.min_cutoff_dekat = float(getattr(config, "ONE_EURO_MIN_CUTOFF_DEKAT", 1.1))
        self.beta = float(getattr(config, "ONE_EURO_BETA", 20.0))
        self.d_cutoff = float(getattr(config, "ONE_EURO_D_CUTOFF", 2.0))
        self.deadzone = float(getattr(config, "ONE_EURO_DEADZONE", 0.07))
        self.frame_konfirmasi = int(getattr(config, "FRAME_KONFIRMASI_TANGAN", 2))
        self.frame_tahan = int(getattr(config, "FRAME_TAHAN_TANGAN_HILANG", 2))
        self.jarak_cocok_maks = float(getattr(config, "JARAK_COCOK_TRACKER_MAKS", 0.28))
        self._kunci = threading.Lock()
        self._tracks = {}
        self._next_id = 1

    @staticmethod
    def _jangkar(pts):
        # Titik tengah pergelangan (0) & pangkal jari tengah (9) lebih stabil saat tangan berputar
        return 0.5 * (pts[0, :2] + pts[9, :2])

    @staticmethod
    def _dua_tangan_berdekatan(pts_a, pts_b, batas_celah=0.08):
        """Cek apakah kotak pembatas 2 tangan bertumpuk atau sangat dekat (pose kontak M/N/Y/dll.)."""
        ax1, ay1 = float(pts_a[:, 0].min()), float(pts_a[:, 1].min())
        ax2, ay2 = float(pts_a[:, 0].max()), float(pts_a[:, 1].max())
        bx1, by1 = float(pts_b[:, 0].min()), float(pts_b[:, 1].min())
        bx2, by2 = float(pts_b[:, 0].max()), float(pts_b[:, 1].max())
        dx = max(0.0, max(ax1 - bx2, bx1 - ax2))
        dy = max(0.0, max(ay1 - by2, by1 - ay2))
        return math.hypot(dx, dy) <= batas_celah

    def reset(self):
        """Bersihkan semua jejak tangan aktif (dipakai saat kamera berhenti atau reset)."""
        with self._kunci:
            self._tracks.clear()

    def perbarui(self, daftar_tangan_mentah, waktu_detik=None):
        """Masukkan hasil deteksi_landmark() dan kembalikan landmark yang stabil & halus."""
        with self._kunci:
            return self._perbarui_terkunci(daftar_tangan_mentah, waktu_detik=waktu_detik)

    def _perbarui_terkunci(self, daftar_tangan_mentah, waktu_detik=None):
        t = time.monotonic() if waktu_detik is None else float(waktu_detik)
        deteksi = [np.asarray(h, dtype=np.float64) for h in (daftar_tangan_mentah or [])]
        deteksi = saring_tangan_duplikat(deteksi)[: self.maks_tangan]

        # Aktifkan redaman ekstra bila 2 tangan sedang berdekatan/bersentuhan (menahan jitter M, N, Y)
        min_c_aktif = None
        if len(deteksi) == 2 and self._dua_tangan_berdekatan(deteksi[0], deteksi[1]):
            min_c_aktif = self.min_cutoff_dekat

        # Cocokkan deteksi baru dengan track lama berdasarkan jarak terdekat (tidak tertukar saat menyilang)
        pasangan = []
        for tid, tr in self._tracks.items():
            jangkar_lama = self._jangkar(tr["pts"])
            for j, pts_baru in enumerate(deteksi):
                jarak = float(np.linalg.norm(self._jangkar(pts_baru) - jangkar_lama))
                if jarak <= self.jarak_cocok_maks:
                    pasangan.append((jarak, tid, j))

        pasangan.sort(key=lambda item: item[0])
        track_terpakai = set()
        det_terpakai = set()

        for _, tid, j in pasangan:
            if tid in track_terpakai or j in det_terpakai:
                continue
            tr = self._tracks[tid]
            tr["pts"] = tr["filter"].filter(deteksi[j], t, min_cutoff_override=min_c_aktif)
            tr["hits"] += 1
            tr["missed"] = 0
            track_terpakai.add(tid)
            det_terpakai.add(j)

        # Track yang hilang sesaat (mis. motion blur) ditahan selama frame_tahan sebelum dihapus
        for tid in list(self._tracks.keys()):
            if tid not in track_terpakai:
                self._tracks[tid]["missed"] += 1
                if self._tracks[tid]["missed"] > self.frame_tahan:
                    del self._tracks[tid]

        # Deteksi baru yang belum punya track -> buat kandidat baru (konfirmasi >= frame_konfirmasi)
        for j, pts_baru in enumerate(deteksi):
            if j in det_terpakai:
                continue
            if len(self._tracks) >= self.maks_tangan:
                continue
            flt = _OneEuroFilterArray(
                self.min_cutoff, self.beta, self.d_cutoff, deadzone=self.deadzone
            )
            pts_awal = flt.filter(pts_baru, t, min_cutoff_override=min_c_aktif)
            self._tracks[self._next_id] = {
                "filter": flt,
                "pts": pts_awal,
                "hits": 1,
                "missed": 0,
            }
            self._next_id += 1

        # Kembalikan hanya track yang sudah terkonfirmasi agar deteksi palsu 1 frame tidak berkedip
        aktif = [
            tr["pts"]
            for tr in self._tracks.values()
            if tr["hits"] >= self.frame_konfirmasi
        ]
        return aktif[: self.maks_tangan]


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
        min_kehadiran = float(getattr(config, "MIN_KEYAKINAN_KEHADIRAN", config.MIN_KEYAKINAN_DETEKSI))
        opsi = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=model_path.read_bytes()),
            running_mode=mode,
            num_hands=config.MAKS_TANGAN,
            min_hand_detection_confidence=config.MIN_KEYAKINAN_DETEKSI,
            min_hand_presence_confidence=min_kehadiran,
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
        daftar_tangan = [
            np.array([[p.x, p.y, p.z] for p in tangan], dtype=np.float64)
            for tangan in hasil.hand_landmarks
        ]
        daftar_skor = []
        if getattr(hasil, "handedness", None):
            for info_h in hasil.handedness:
                daftar_skor.append(float(info_h[0].score) if info_h else 1.0)
        return saring_tangan_duplikat(daftar_tangan, daftar_skor)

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
        gambar_rgb = np.ascontiguousarray(gambar_rgb, dtype=np.uint8)
        gambar_rgb.flags.writeable = False
        with self._kunci:
            if self._hands is None:
                return []
            hasil = self._hands.process(gambar_rgb)
        if not hasil or not hasil.multi_hand_landmarks:
            return []
        daftar_tangan = [
            np.array([[p.x, p.y, p.z] for p in tangan.landmark], dtype=np.float64)
            for tangan in hasil.multi_hand_landmarks
        ]
        daftar_skor = []
        if getattr(hasil, "multi_handedness", None):
            for info_h in hasil.multi_handedness:
                daftar_skor.append(
                    float(info_h.classification[0].score) if info_h.classification else 1.0
                )
        return saring_tangan_duplikat(daftar_tangan, daftar_skor)

    def close(self):
        with self._kunci:
            if self._hands is not None:
                self._hands.close()
                self._hands = None


def buat_detektor(gambar_statis=False):
    """Buat detektor tangan MediaPipe (memprioritaskan Tasks API jika tersedia).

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

    prioritas_tasks = bool(getattr(config, "PRIORITASKAN_MEDIAPIPE_TASKS", True))

    if prioritas_tasks and hasattr(mp, "tasks"):
        return _DetektorHandLandmarker(gambar_statis=gambar_statis)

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
