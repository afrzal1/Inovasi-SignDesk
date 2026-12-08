"""Sensor lengan khusus huruf Z (on-demand menggunakan MediaPipe PoseLandmarker Lite).

Kenapa khusus huruf Z saja?
- Pada BISINDO, huruf Z dibentuk oleh SATU LENGAN UTUH (bahu -> siku menekuk ->
  lengan bawah naik diagonal -> telapak tangan rata horizontal di atas).
- MediaPipe Hands hanya membaca titik jari/telapak tangan dan sering gagal saat
  tangan dilihat dari samping tipis (edge-on) atau tidak tahu posisi siku/bahu.
- Agar CPU tetap ringan & 25 huruf lainnya (A-Y) tidak terbebani, sensor lengan
  ini HANYA berjalan ketika:
    1) Terdeteksi 1 tangan rata-horizontal kandidat huruf Z (atau model menebak Z), atau
    2) Tidak ada tangan yang terdeteksi MediaPipe Hands (dicek berkala tiap ~0.15 detik
       sebagai cadangan bila telapak tangan Z dari samping luput dari detektor tangan).
"""

import math
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

import config

MODEL_POSE_PATH = config.MODELS_DIR / "pose_landmarker_lite.task"
MODEL_POSE_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
_KUNCI_UNDUH_POSE = threading.Lock()

# Indeks landmark MediaPipe Pose untuk lengan kiri & kanan:
# (bahu, siku, pergelangan, kelingking, telunjuk)
_LENGAN_KIRI = (11, 13, 15, 17, 19)
_LENGAN_KANAN = (12, 14, 16, 18, 20)


def pastikan_model_pose_landmarker():
    """Pastikan file models/pose_landmarker_lite.task tersedia (unduh jika belum ada)."""
    if MODEL_POSE_PATH.exists() and MODEL_POSE_PATH.stat().st_size > 0:
        return MODEL_POSE_PATH
    with _KUNCI_UNDUH_POSE:
        if MODEL_POSE_PATH.exists() and MODEL_POSE_PATH.stat().st_size > 0:
            return MODEL_POSE_PATH
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        tmp_path = MODEL_POSE_PATH.with_suffix(".task.tmp")
        try:
            urllib.request.urlretrieve(MODEL_POSE_URL, str(tmp_path))
            tmp_path.replace(MODEL_POSE_PATH)
        except Exception as error:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Gagal mengunduh model MediaPipe pose_landmarker_lite.task: {error}"
            ) from error
    return MODEL_POSE_PATH


def _sudut_derajat(v1, v2):
    """Hitung sudut (0..180 derajat) antara dua vektor 2D."""
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    cos_a = float(np.dot(v1, v2) / (n1 * n2))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_a))))


def apakah_kandidat_tangan_z(daftar_tangan):
    """Cek sangat cepat (<0.05 ms) apakah 1 tangan membentuk garis datar horizontal khas atas huruf Z."""
    if not daftar_tangan or len(daftar_tangan) != 1:
        return False

    pts = np.asarray(daftar_tangan[0], dtype=np.float64)
    if pts.shape[0] < 21:
        return False

    pergelangan = pts[0]
    ujung_4 = pts[[8, 12, 16, 20]]
    sendi_4 = pts[[6, 10, 14, 18]]

    rata_ujung = ujung_4.mean(axis=0)
    dx = abs(float(rata_ujung[0] - pergelangan[0]))
    dy = abs(float(rata_ujung[1] - pergelangan[1]))
    panjang_tangan = float(np.linalg.norm(rata_ujung[:2] - pergelangan[:2])) + 1e-5

    # 1. Tangan mengarah horizontal (|dx| >= 0.9 * |dy|)
    rasio_hor = dx / (dy + 1e-5)
    if rasio_hor < 0.90:
        return False

    # 2. Keempat jari relatif lurus (tidak mengepal seperti C/O/L)
    d_ujung = np.linalg.norm(ujung_4 - pergelangan, axis=1)
    d_sendi = np.linalg.norm(sendi_4 - pergelangan, axis=1)
    rata_lurus = float((d_ujung / (d_sendi + 1e-5)).mean())
    if rata_lurus < 1.02:
        return False

    # 3. Ujung jari sejajar datar (sebaran vertikal kecil dibanding panjang tangan)
    sebaran_y = float(ujung_4[:, 1].max() - ujung_4[:, 1].min()) / panjang_tangan
    return sebaran_y <= 0.48


def _evaluasi_geometri_lengan(bahu, siku, pergelangan, ujung_tangan, vis_bahu, pakai_hand_landmark=False):
    """Evaluasi apakah titik (bahu, siku, pergelangan, ujung_tangan) membentuk pola Z BISINDO.

    Semua titik berbentuk array 2D (x, y) dalam skala 0..1.
    Kembalikan (cocok_bool, skor_kepercayaan_0_1).
    """
    # 1. Lengan bawah harus mengarah KE ATAS (pergelangan lebih tinggi / y lebih kecil dari siku)
    naik_y = float(siku[1] - pergelangan[1])
    panjang_lengan_bawah = float(np.linalg.norm(pergelangan - siku))
    if naik_y < 0.055 or panjang_lengan_bawah < 0.075:
        return False, 0.0

    # 2. Tangan (pergelangan -> ujung jari) harus mengarah HORIZONTAL (garis atas huruf Z)
    v_tangan = ujung_tangan - pergelangan
    panjang_tangan = float(np.linalg.norm(v_tangan))
    if panjang_tangan < (0.04 if pakai_hand_landmark else 0.025):
        return False, 0.0

    rasio_hor_tangan = abs(float(v_tangan[0])) / (abs(float(v_tangan[1])) + 1e-5)
    batas_hor = 1.15 if pakai_hand_landmark else 1.35
    if rasio_hor_tangan < batas_hor:
        return False, 0.0

    # 3. Sudut tekukan di pergelangan (antara lengan bawah ke bawah & tangan horizontal): ~40° - 135°
    v_lengan_bawah = siku - pergelangan  # mengarah dari pergelangan turun ke siku
    sudut_pergelangan = _sudut_derajat(v_lengan_bawah, v_tangan)
    if not (35.0 <= sudut_pergelangan <= 135.0):
        return False, 0.0

    # 4. Cek sudut siku (bahu - siku - pergelangan) bila bahu terlihat jelas
    skor = 0.88 if pakai_hand_landmark else 0.84
    if vis_bahu >= 0.40:
        v_lengan_atas = bahu - siku
        v_ke_pergelangan = pergelangan - siku
        sudut_siku = _sudut_derajat(v_lengan_atas, v_ke_pergelangan)
        # Siku pada huruf Z menekuk jelas (tidak lurus vertikal > 145°)
        if sudut_siku > 142.0 or sudut_siku < 18.0:
            return False, 0.0
        # Semakin dekat ke sudut siku khas Z (45°-110°), skor makin tinggi
        if 35.0 <= sudut_siku <= 118.0:
            skor += 0.06
    elif not pakai_hand_landmark:
        # Mode cadangan tanpa hand landmark wajib melihat bahu agar tidak salah deteksi
        return False, 0.0

    # Bonus jika tangan datar sangat rapi
    if rasio_hor_tangan >= 2.0:
        skor += 0.03

    return True, float(min(0.96, skor))


class SensorLenganZ:
    """Detektor pose 1 lengan ringan yang HANYA diaktifkan untuk verifikasi/deteksi huruf Z."""

    def __init__(self, gambar_statis=False):
        self._gambar_statis = gambar_statis
        self._kunci = threading.Lock()
        self._landmarker = None
        self._gagal_init = False
        self._mp = None
        self._last_ts_ms = 0
        self._waktu_cek_kosong_terakhir = 0.0

    def _siapkan_landmarker(self):
        if self._landmarker is not None:
            return self._landmarker
        if self._gagal_init:
            return None
        with self._kunci:
            if self._landmarker is not None:
                return self._landmarker
            if self._gagal_init:
                return None
            try:
                import mediapipe as mp
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision as mp_vision

                model_path = pastikan_model_pose_landmarker()
                mode = mp_vision.RunningMode.IMAGE if self._gambar_statis else mp_vision.RunningMode.VIDEO
                opsi = mp_vision.PoseLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_buffer=model_path.read_bytes()),
                    running_mode=mode,
                    num_poses=1,
                    min_pose_detection_confidence=0.40,
                    min_pose_presence_confidence=0.40,
                    min_tracking_confidence=0.40,
                )
                self._mp = mp
                self._landmarker = mp_vision.PoseLandmarker.create_from_options(opsi)
                return self._landmarker
            except Exception:
                self._gagal_init = True
                return None

    def _deteksi_pose(self, frame_bgr):
        landmarker = self._siapkan_landmarker()
        if landmarker is None:
            return None

        # Perkecil frame ke lebar 320 untuk deteksi pose super cepat (~18 ms di CPU)
        tinggi, lebar = frame_bgr.shape[:2]
        if lebar > 320:
            skala = 320.0 / float(lebar)
            kecil = cv2.resize(
                frame_bgr,
                (320, max(1, int(round(tinggi * skala)))),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            kecil = frame_bgr

        rgb = np.ascontiguousarray(cv2.cvtColor(kecil, cv2.COLOR_BGR2RGB), dtype=np.uint8)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        with self._kunci:
            if self._landmarker is None:
                return None
            if self._gambar_statis:
                hasil = self._landmarker.detect(mp_image)
            else:
                sekarang_ms = int(time.monotonic() * 1000)
                ts_ms = max(self._last_ts_ms + 1, sekarang_ms)
                self._last_ts_ms = ts_ms
                hasil = self._landmarker.detect_for_video(mp_image, ts_ms)

        if not hasil or not hasil.pose_landmarks:
            return None
        return hasil.pose_landmarks[0]

    def periksa_huruf_z(self, frame_bgr, daftar_tangan, huruf_awal=None, keyakinan_awal=0.0):
        """Periksa huruf Z dengan sensor lengan (HANYA aktif pada kandidat Z).

        Kembalikan tuple: (huruf_akhir, keyakinan_akhir, titik_lengan_untuk_overlay_atau_None)
        """
        if not getattr(config, "GUNAKAN_SENSOR_LENGAN_Z", True):
            return huruf_awal, keyakinan_awal, None

        jumlah_tangan = len(daftar_tangan) if daftar_tangan else 0

        # 2 tangan tidak pernah menjadi huruf Z (Z BISINDO adalah 1 lengan) -> 0 ms overhead!
        if jumlah_tangan >= 2:
            return huruf_awal, keyakinan_awal, None

        kandidat_tangan = (jumlah_tangan == 1) and apakah_kandidat_tangan_z(daftar_tangan)
        tebakan_z = huruf_awal == "Z"

        # Jika 1 tangan BUKAN kandidat Z dan model juga tidak menebak Z -> 0 ms overhead!
        if jumlah_tangan == 1 and not kandidat_tangan and not tebakan_z:
            return huruf_awal, keyakinan_awal, None

        # Jika 0 tangan (kemungkinan tangan Z miring luput dari HandLandmarker):
        # batasi pengecekan setiap 0.15 detik agar tidak membebani CPU saat kamera kosong.
        if jumlah_tangan == 0:
            sekarang = time.monotonic()
            if not self._gambar_statis and (sekarang - self._waktu_cek_kosong_terakhir) < 0.15:
                return huruf_awal, keyakinan_awal, None
            self._waktu_cek_kosong_terakhir = sekarang

        pose_lm = self._deteksi_pose(frame_bgr)
        if pose_lm is None:
            return huruf_awal, keyakinan_awal, None

        # --- KASUS 1: 1 tangan terdeteksi oleh HandLandmarker ---
        if jumlah_tangan == 1:
            tangan = np.asarray(daftar_tangan[0], dtype=np.float64)
            pergelangan_hand = tangan[0, :2]
            ujung_hand = tangan[[8, 12, 16, 20], :2].mean(axis=0)

            # Pilih lengan pose (kiri atau kanan) yang pergelangannya paling dekat dengan pergelangan tangan
            kandidat_terbaik = None
            jarak_terdekat = float("inf")
            for idx_bahu, idx_siku, idx_perg, _, _ in (_LENGAN_KIRI, _LENGAN_KANAN):
                pb = pose_lm[idx_bahu]
                ps = pose_lm[idx_siku]
                pp = pose_lm[idx_perg]
                if min(ps.visibility, pp.visibility) < 0.35:
                    continue
                d = float(np.linalg.norm(np.array([pp.x, pp.y]) - pergelangan_hand))
                if d < jarak_terdekat:
                    jarak_terdekat = d
                    kandidat_terbaik = (
                        np.array([pb.x, pb.y]),
                        np.array([ps.x, ps.y]),
                        pergelangan_hand,
                        float(pb.visibility),
                    )

            if kandidat_terbaik is not None and jarak_terdekat < 0.25:
                bahu, siku, perg, vis_bahu = kandidat_terbaik
                cocok, skor_z = _evaluasi_geometri_lengan(
                    bahu, siku, perg, ujung_hand, vis_bahu, pakai_hand_landmark=True
                )
                if cocok:
                    titik_overlay = [bahu, siku, perg, ujung_hand] if vis_bahu >= 0.40 else [siku, perg, ujung_hand]
                    skor_akhir = max(skor_z, float(keyakinan_awal) if tebakan_z else 0.0)
                    return "Z", skor_akhir, titik_overlay
                elif tebakan_z:
                    # Model menebak Z tetapi pose lengan jelas bukan Z -> turunkan keyakinan
                    return huruf_awal, float(keyakinan_awal) * 0.55, None

            return huruf_awal, keyakinan_awal, None

        # --- KASUS 2: 0 tangan di HandLandmarker (cadangan tangan Z tipis dari samping) ---
        lengan_terangkat = []
        hasil_z = []
        for idx_bahu, idx_siku, idx_perg, idx_kel, idx_tel in (_LENGAN_KIRI, _LENGAN_KANAN):
            pb = pose_lm[idx_bahu]
            ps = pose_lm[idx_siku]
            pp = pose_lm[idx_perg]
            pk = pose_lm[idx_kel]
            pt = pose_lm[idx_tel]
            if min(pb.visibility, ps.visibility, pp.visibility) < 0.45:
                continue

            bahu = np.array([pb.x, pb.y])
            siku = np.array([ps.x, ps.y])
            perg = np.array([pp.x, pp.y])
            if (siku[1] - perg[1]) > 0.05:
                lengan_terangkat.append(True)
            else:
                lengan_terangkat.append(False)

            if max(pk.visibility, pt.visibility) < 0.40:
                continue
            ujung = 0.5 * (np.array([pk.x, pk.y]) + np.array([pt.x, pt.y]))
            cocok, skor_z = _evaluasi_geometri_lengan(
                bahu, siku, perg, ujung, float(pb.visibility), pakai_hand_landmark=False
            )
            if cocok:
                hasil_z.append((skor_z, [bahu, siku, perg, ujung]))

        # Wajib hanya 1 lengan yang sedang terangkat (bukan kedua tangan terangkat)
        if sum(lengan_terangkat) == 1 and len(hasil_z) == 1:
            skor_z, titik_overlay = hasil_z[0]
            return "Z", skor_z, titik_overlay

        return huruf_awal, keyakinan_awal, None

    def close(self):
        with self._kunci:
            if self._landmarker is not None:
                try:
                    self._landmarker.close()
                except Exception:
                    pass
                self._landmarker = None


def gambar_skeleton_lengan_z(gambar_bgr, titik_lengan, cermin_x=False):
    """Gambar garis lengan (bahu -> siku -> pergelangan -> ujung) khusus saat sensor Z aktif."""
    if not titik_lengan or len(titik_lengan) < 2:
        return
    tinggi, lebar = gambar_bgr.shape[:2]
    pts = []
    for x, y in titik_lengan:
        px = int((1.0 - float(x)) * lebar) if cermin_x else int(float(x) * lebar)
        py = int(float(y) * tinggi)
        pts.append((px, py))

    for i in range(len(pts) - 1):
        cv2.line(gambar_bgr, pts[i], pts[i + 1], (255, 220, 0), 3, cv2.LINE_AA)
    for px, py in pts:
        cv2.circle(gambar_bgr, (px, py), 6, (255, 255, 0), -1, cv2.LINE_AA)
        cv2.circle(gambar_bgr, (px, py), 6, (30, 30, 30), 1, cv2.LINE_AA)
