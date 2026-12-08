"""Aplikasi Streamlit SignDesk — Mode Loket Dua Sisi (Pengunjung & Petugas).

Fitur Utama:
1. Sisi Pengunjung (Isyarat -> Teks):
   - Kamera real-time (streamlit-webrtc) dengan tampilan mirror & titik landmark.
   - Prediksi huruf BISINDO A-Z + Kamus Gestur Kustom buatan pengguna sendiri.
   - Kotak teks hasil ejaan beserta tombol Spasi, Hapus, Reset, Salin, dan Tambah Kamus.
2. Kamus Gestur Kustom:
   - Pengguna dapat menekan tombol "Tambah Kamus", menunjukkan gestur tangan ke
     kamera, dan memberi arti kata/frasa sendiri.
   - Gestur tersimpan lokal sebagai angka landmark (tanpa foto/video) di data/kamus_kustom.json.
3. Sisi Petugas (Teks -> Isyarat):
   - Input teks balasan petugas.
   - Tombol "Tampilkan sebagai isyarat" yang mengubah teks menjadi urutan gambar
     huruf BISINDO (fingerspelling) dari folder assets/alfabet/.

PRIVASI & ETIKA:
- Video diproses langsung di memori perangkat dan TIDAK disimpan ke disk.
- Aplikasi tidak menyimpan nama atau data pribadi pengunjung.
- Alat bantu komunikasi dasar, bukan pengganti juru bahasa isyarat.

Jalankan dari folder utama:
    streamlit run app/app.py
"""

import atexit
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
import sys
import threading
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
for p in (str(BASE_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import av
import cv2
import joblib
import numpy as np
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer

import arm_z_sensor
import config
from custom_dictionary import KamusKustom, potong_gambar_sampel_tangan
import features
from stabilizer import PenstabilPrediksi
import text_to_sign

DISCLAIMER_UTAMA = "Alat bantu komunikasi dasar, bukan pengganti juru bahasa isyarat."
INFO_PRIVASI = (
    "Privasi terjaga: Video kamera diproses secara lokal di perangkat ini dan TIDAK disimpan ke disk. "
    "Aplikasi tidak menyimpan nama atau data pribadi pengunjung."
)


class StatusLoketBersama:
    """Penyimpanan thread-safe antara thread video WebRTC dan antarmuka Streamlit."""

    def __init__(self):
        self.kunci = threading.Lock()
        self.penstabil = PenstabilPrediksi()
        self.kamus = KamusKustom()
        self.gunakan_kamus = True
        self.gunakan_kontrol_gestur = bool(getattr(config, "KONTROL_GESTUR_AKTIF", True))
        self.huruf_tampil = "-"
        self.keyakinan = 0.0
        self.progres = 0.0
        self.ada_tangan = False
        self.sumber_prediksi = "Alfabet"
        self.detektor = None
        self.sensor_lengan_z = None
        self.waktu_frame_terakhir = 0.0

        # Status perekaman gestur kustom
        self.rekam_aktif = False
        self.rekam_arti = ""
        self.rekam_mulai_waktu = 0.0
        self.rekam_batas_waktu = 0.0
        self.rekam_target_sampel = config.JUMLAH_SAMPEL_KAMUS
        self.rekam_sampel = []
        self.rekam_gambar_sampel = None
        self.rekam_pesan = ""
        self.rekam_status_pesan = ""

        # Worker inferensi latar belakang (1 slot frame terbaru) agar video tetap mulus 30 FPS
        self._kunci_antre = threading.Lock()
        self._event_frame = threading.Event()
        self._antre_frame = None
        self._antre_model = None
        self._antre_profil = None
        self._worker_berjalan = False
        self._pelacak_tangan = features.PelacakTanganHalus()
        self._landmark_terakhir = []
        self._lengan_z_terakhir = None
        self._info_overlay_terakhir = dict(
            huruf_tampil="-",
            keyakinan=0.0,
            progres=0.0,
            teks="",
            ada_tangan=False,
            sumber="Alfabet",
            status_rekam=None,
            lengan_z=None,
        )
        self._error_inferensi = ""

    def ambil_detektor(self):
        with self.kunci:
            if self.detektor is None:
                self.detektor = features.buat_detektor(gambar_statis=False)
            return self.detektor

    def ambil_sensor_lengan_z(self):
        with self.kunci:
            if self.sensor_lengan_z is None:
                self.sensor_lengan_z = arm_z_sensor.SensorLenganZ(gambar_statis=False)
            return self.sensor_lengan_z

    def tutup(self):
        """Tutup detektor MediaPipe tangan & sensor lengan Z secara rapi."""
        with self.kunci:
            if self.detektor is not None:
                try:
                    self.detektor.close()
                except Exception:
                    pass
                self.detektor = None
            if self.sensor_lengan_z is not None:
                try:
                    self.sensor_lengan_z.close()
                except Exception:
                    pass
                self.sensor_lengan_z = None

    def kirim_frame_untuk_inferensi(self, img_bgr, model, profil_kelas=None):
        """Serahkan frame terbaru ke thread inferensi tanpa memblokir aliran video."""
        sekarang = time.monotonic()
        with self.kunci:
            self.waktu_frame_terakhir = sekarang

        with self._kunci_antre:
            # Selalu timpa dengan frame paling baru agar tidak pernah terjadi antrean/delay
            self._antre_frame = img_bgr.copy()
            self._antre_model = model
            self._antre_profil = profil_kelas
            if not self._worker_berjalan:
                self._worker_berjalan = True
                threading.Thread(
                    target=self._loop_inferensi,
                    name="SignDesk-InferenceWorker",
                    daemon=True,
                ).start()
            self._event_frame.set()

    def _loop_inferensi(self):
        """Jalankan MediaPipe & klasifikasi di latar belakang agar FPS kamera tidak tersendat."""
        while True:
            self._event_frame.wait(timeout=0.5)
            with self._kunci_antre:
                frame_bgr = self._antre_frame
                model = self._antre_model
                profil_kelas = self._antre_profil
                self._antre_frame = None
                self._event_frame.clear()

            if frame_bgr is None:
                continue

            try:
                frame_deteksi = features.siapkan_frame_untuk_deteksi(frame_bgr)
                detektor = self.ambil_detektor()
                landmark_mentah = features.deteksi_landmark(frame_deteksi, detektor)
                landmark = self._pelacak_tangan.perbarui(landmark_mentah)
                vektor = features.landmark_ke_fitur(landmark)

                # Prioritas deteksi: 1) Kamus Kustom -> 2) Gestur Kontrol Hands-Free -> 3) Alfabet A-Z + Sensor Z
                huruf_mentah, keyakinan, sumber = None, 0.0, "Alfabet"
                if vektor is not None and self.kamus_aktif() and self.kamus.jumlah_gestur() > 0:
                    arti_kustom, skor_kustom = self.kamus.prediksi(vektor)
                    if arti_kustom is not None:
                        huruf_mentah, keyakinan, sumber = arti_kustom, skor_kustom, "Kamus"

                if sumber != "Kamus" and not self.rekam_aktif and self.kontrol_gestur_aktif():
                    aksi_kontrol = features.deteksi_gestur_kontrol(landmark, vektor_127=vektor)
                    if aksi_kontrol is not None:
                        huruf_mentah, keyakinan, sumber = aksi_kontrol, 1.0, "Kontrol"

                if sumber == "Alfabet":
                    huruf_mentah, keyakinan = prediksi_huruf(model, vektor, profil_kelas=profil_kelas)

                # Sensor lengan (PoseLandmarker Lite) HANYA aktif untuk kandidat huruf Z
                titik_lengan_z = None
                if sumber == "Alfabet" and not self.rekam_aktif:
                    sensor_z = self.ambil_sensor_lengan_z()
                    huruf_mentah, keyakinan, titik_lengan_z = sensor_z.periksa_huruf_z(
                        frame_deteksi, landmark, huruf_mentah, keyakinan
                    )

                info = self.perbarui_dari_frame(
                    huruf_mentah,
                    keyakinan,
                    ada_tangan=(vektor is not None) or (titik_lengan_z is not None),
                    vektor=vektor,
                    sumber=sumber,
                    frame_bgr=frame_deteksi,
                    landmark=landmark,
                )
                with self.kunci:
                    self._landmark_terakhir = landmark
                    self._lengan_z_terakhir = titik_lengan_z
                    self._info_overlay_terakhir = info
                    self._error_inferensi = ""
            except Exception as exc:
                with self.kunci:
                    self._error_inferensi = str(exc)

    def baca_overlay_terakhir(self):
        """Ambil hasil deteksi & skeleton terbaru untuk langsung digambar di frame video."""
        sekarang = time.monotonic()
        with self.kunci:
            info = dict(self._info_overlay_terakhir)
            info["teks"] = self.penstabil.teks
            info["lengan_z"] = self._lengan_z_terakhir
            if self.rekam_aktif:
                if sekarang < self.rekam_mulai_waktu:
                    info["status_rekam"] = {
                        "aktif": True,
                        "fase": "persiapan",
                        "sisa_detik": max(0.0, self.rekam_mulai_waktu - sekarang),
                        "arti": self.rekam_arti,
                        "terkumpul": 0,
                        "target": self.rekam_target_sampel,
                    }
                else:
                    info["status_rekam"] = {
                        "aktif": True,
                        "fase": "rekam",
                        "sisa_detik": 0.0,
                        "arti": self.rekam_arti,
                        "terkumpul": len(self.rekam_sampel),
                        "target": self.rekam_target_sampel,
                    }
            else:
                info["status_rekam"] = None
            return list(self._landmark_terakhir), info, self._error_inferensi

    def atur_gunakan_kamus(self, aktif):
        with self.kunci:
            self.gunakan_kamus = bool(aktif)

    def kamus_aktif(self):
        with self.kunci:
            return self.gunakan_kamus

    def atur_kontrol_handsfree(self, aktif):
        with self.kunci:
            self.gunakan_kontrol_gestur = bool(aktif)
            self.penstabil.auto_spasi_aktif = bool(aktif) and bool(getattr(config, "AUTO_SPASI_AKTIF", True))

    def kontrol_gestur_aktif(self):
        with self.kunci:
            return self.gunakan_kontrol_gestur

    def kamera_aktif(self):
        with self.kunci:
            return (time.monotonic() - self.waktu_frame_terakhir) < 3.0

    def mulai_rekam_kamus(self, arti, jeda_detik=config.JEDA_SIAP_KAMUS_DETIK, target_sampel=config.JUMLAH_SAMPEL_KAMUS):
        arti_bersih = " ".join(str(arti).strip().upper().split())
        if not arti_bersih:
            with self.kunci:
                self.rekam_pesan = "Masukkan arti gestur terlebih dahulu sebelum merekam."
                self.rekam_status_pesan = "error"
            return False

        sekarang = time.monotonic()
        with self.kunci:
            self.rekam_aktif = True
            self.rekam_arti = arti_bersih
            self.rekam_mulai_waktu = sekarang + max(0.0, float(jeda_detik))
            self.rekam_batas_waktu = self.rekam_mulai_waktu + 10.0
            self.rekam_target_sampel = max(3, int(target_sampel))
            self.rekam_sampel = []
            self.rekam_gambar_sampel = None
            self.rekam_pesan = ""
            self.rekam_status_pesan = ""
        return True

    def batal_rekam_kamus(self):
        with self.kunci:
            self.rekam_aktif = False
            self.rekam_sampel = []
            self.rekam_gambar_sampel = None
            self.rekam_pesan = "Perekaman gestur dibatalkan."
            self.rekam_status_pesan = "info"

    def hapus_pesan_rekam(self):
        with self.kunci:
            self.rekam_pesan = ""
            self.rekam_status_pesan = ""

    def perbarui_dari_frame(
        self, huruf_mentah, keyakinan, ada_tangan, vektor=None, sumber="Alfabet", frame_bgr=None, landmark=None
    ):
        sekarang = time.monotonic()
        with self.kunci:
            self.waktu_frame_terakhir = sekarang
            self.ada_tangan = bool(ada_tangan)

            # Mode perekaman Kamus Kustom
            if self.rekam_aktif:
                if sekarang < self.rekam_mulai_waktu:
                    status_rekam = {
                        "aktif": True,
                        "fase": "persiapan",
                        "sisa_detik": max(0.0, self.rekam_mulai_waktu - sekarang),
                        "arti": self.rekam_arti,
                        "terkumpul": 0,
                        "target": self.rekam_target_sampel,
                    }
                    return dict(
                        huruf_tampil="-",
                        keyakinan=0.0,
                        progres=0.0,
                        teks=self.penstabil.teks,
                        ada_tangan=self.ada_tangan,
                        sumber="Kamus",
                        status_rekam=status_rekam,
                    )

                if vektor is not None:
                    self.rekam_sampel.append(np.asarray(vektor, dtype=np.float32).copy())
                    # Tangkap 1 gambar sampel crop area tangan saja (tanpa wajah) di tengah rekaman
                    titik_tangkap = max(1, self.rekam_target_sampel // 2)
                    if (
                        frame_bgr is not None
                        and landmark
                        and (self.rekam_gambar_sampel is None or len(self.rekam_sampel) == titik_tangkap)
                    ):
                        cermin_tampilan = config.CERMINKAN_KAMERA and not config.FITUR_DARI_FRAME_CERMIN
                        potongan = potong_gambar_sampel_tangan(
                            frame_bgr, landmark, ukuran=240, cermin=cermin_tampilan
                        )
                        if potongan is not None:
                            self.rekam_gambar_sampel = potongan

                terkumpul = len(self.rekam_sampel)
                if terkumpul >= self.rekam_target_sampel or sekarang > self.rekam_batas_waktu:
                    if terkumpul >= 3:
                        try:
                            info_simpan = self.kamus.tambah_gestur(
                                self.rekam_arti,
                                self.rekam_sampel,
                                gambar_sampel_bgr=self.rekam_gambar_sampel,
                            )
                            self.rekam_pesan = (
                                f"Gestur '{info_simpan['arti']}' ({info_simpan['jumlah_tangan']} tangan, "
                                f"{info_simpan['jumlah_sampel']} sampel + gambar sampel) berhasil disimpan ke kamus!"
                            )
                            self.rekam_status_pesan = "sukses"
                        except Exception as err:
                            self.rekam_pesan = f"Gagal menyimpan gestur: {err}"
                            self.rekam_status_pesan = "error"
                    else:
                        self.rekam_pesan = (
                            "Waktu habis: tangan tidak terdeteksi cukup lama. "
                            "Pastikan tangan terlihat jelas di kamera lalu coba lagi."
                        )
                        self.rekam_status_pesan = "error"

                    self.rekam_aktif = False
                    self.rekam_sampel = []
                    self.rekam_gambar_sampel = None
                    self.penstabil.riwayat.clear()
                    self.penstabil.huruf_kandidat = None
                    self.penstabil.waktu_mulai_stabil = None
                    status_rekam = None
                else:
                    status_rekam = {
                        "aktif": True,
                        "fase": "rekam",
                        "sisa_detik": 0.0,
                        "arti": self.rekam_arti,
                        "terkumpul": terkumpul,
                        "target": self.rekam_target_sampel,
                    }

                return dict(
                    huruf_tampil="-",
                    keyakinan=0.0,
                    progres=0.0,
                    teks=self.penstabil.teks,
                    ada_tangan=self.ada_tangan,
                    sumber="Kamus",
                    status_rekam=status_rekam,
                )

            # Mode deteksi normal (sertakan ada_tangan agar Auto-Space bekerja saat tangan benar-benar turun)
            status = self.penstabil.perbarui(huruf_mentah, keyakinan, ada_tangan=self.ada_tangan)
            if huruf_mentah in features.SEMUA_KONTROL:
                self.huruf_tampil = status["huruf_stabil"] or "-"
            else:
                self.huruf_tampil = status["huruf_stabil"] or (huruf_mentah if huruf_mentah else "-")
            self.keyakinan = float(keyakinan) if self.huruf_tampil != "-" else 0.0
            self.progres = float(status["progres"])
            self.sumber_prediksi = "Kontrol" if self.huruf_tampil in features.SEMUA_KONTROL else sumber
            return dict(
                huruf_tampil=self.huruf_tampil,
                keyakinan=self.keyakinan,
                progres=self.progres,
                teks=status["teks"],
                ada_tangan=self.ada_tangan,
                sumber=self.sumber_prediksi,
                status_rekam=None,
            )

    def baca_status(self):
        sekarang = time.monotonic()
        with self.kunci:
            status_rekam = None
            if self.rekam_aktif:
                if sekarang < self.rekam_mulai_waktu:
                    status_rekam = {
                        "aktif": True,
                        "fase": "persiapan",
                        "sisa_detik": max(0.0, self.rekam_mulai_waktu - sekarang),
                        "arti": self.rekam_arti,
                        "terkumpul": 0,
                        "target": self.rekam_target_sampel,
                    }
                else:
                    status_rekam = {
                        "aktif": True,
                        "fase": "rekam",
                        "sisa_detik": 0.0,
                        "arti": self.rekam_arti,
                        "terkumpul": len(self.rekam_sampel),
                        "target": self.rekam_target_sampel,
                    }
            return dict(
                huruf_tampil=self.huruf_tampil,
                keyakinan=self.keyakinan,
                progres=self.progres,
                teks=self.penstabil.teks,
                ada_tangan=self.ada_tangan,
                sumber=self.sumber_prediksi,
                kamera_aktif=(sekarang - self.waktu_frame_terakhir) < 3.0,
                status_rekam=status_rekam,
                rekam_pesan=self.rekam_pesan,
                rekam_status_pesan=self.rekam_status_pesan,
            )

    def tambah_spasi(self):
        with self.kunci:
            self.penstabil.tambah_spasi()

    def hapus_terakhir(self):
        with self.kunci:
            self.penstabil.hapus_terakhir()

    def reset_pelacak(self):
        """Bersihkan jejak pelacak tangan saat kamera dihentikan atau berganti mode."""
        with self.kunci:
            self._pelacak_tangan.reset()
            self._landmark_terakhir = []
            self._lengan_z_terakhir = None

    def reset(self):
        with self.kunci:
            self.penstabil.reset()
            self._pelacak_tangan.reset()
            self._landmark_terakhir = []
            self._lengan_z_terakhir = None
            self.huruf_tampil = "-"
            self.keyakinan = 0.0
            self.progres = 0.0
            self._info_overlay_terakhir["huruf_tampil"] = "-"
            self._info_overlay_terakhir["keyakinan"] = 0.0
            self._info_overlay_terakhir["progres"] = 0.0
            self._info_overlay_terakhir["teks"] = ""


@st.cache_resource
def muat_status_bersama():
    """Buat objek StatusLoketBersama satu kali agar bertahan lintas rerun Streamlit."""
    text_to_sign.siapkan_aset_alfabet()
    status = StatusLoketBersama()
    # Siapkan detektor MediaPipe di awal agar frame pertama webcam tidak tersendat/freeze
    try:
        status.ambil_detektor()
    except Exception:
        pass
    return status


class ServerKameraMJPEG:
    """Streaming kamera lokal via OpenCV + mini-server MJPEG (delay sangat rendah ~30-60 ms).

    Menghindari proses encode/decode bolak-balik WebRTC di browser sambil tetap
    mempertahankan seluruh antarmuka Streamlit (Mode Loket 2 arah & Kamus Kustom).
    """

    def __init__(self):
        self._kunci = threading.Lock()
        self._kondisi = threading.Condition()
        self._berjalan = False
        self._stop_event = threading.Event()
        self._thread_kamera = None
        self._jpeg_terakhir = None
        self._urutan_frame = 0
        self._token_sesi = 0
        self._indeks_kamera = config.INDEKS_KAMERA
        self._pesan_error = ""

        # Bind ke port kosong lokal (127.0.0.1:0) agar tidak pernah bentrok port
        induk = self

        class _HandlerMJPEG(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return  # Diamkan log akses HTTP agar terminal tetap bersih

            def do_GET(self):
                if not self.path.startswith("/video_feed"):
                    self.send_response(404)
                    self.end_headers()
                    return

                self.send_response(200)
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
                self.send_header("Pragma", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()

                urutan_terkirim = -1
                try:
                    while True:
                        with induk._kondisi:
                            if not induk._berjalan:
                                break
                            if induk._urutan_frame == urutan_terkirim:
                                induk._kondisi.wait(timeout=0.5)
                            if not induk._berjalan:
                                break
                            jpeg = induk._jpeg_terakhir
                            urutan_baru = induk._urutan_frame

                        if jpeg is None or urutan_baru == urutan_terkirim:
                            continue

                        urutan_terkirim = urutan_baru
                        header = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                        )
                        self.wfile.write(header)
                        self.wfile.write(jpeg)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    pass

        self._http_server = ThreadingHTTPServer(("127.0.0.1", 0), _HandlerMJPEG)
        self._http_server.daemon_threads = True
        self.port = int(self._http_server.server_address[1])
        self._thread_http = threading.Thread(
            target=self._http_server.serve_forever,
            name="SignDesk-MJPEGServer",
            daemon=True,
        )
        self._thread_http.start()
        atexit.register(self.tutup_semua)

    def aktif(self):
        with self._kunci:
            return self._berjalan

    def pesan_error(self):
        with self._kunci:
            return self._pesan_error

    def url_stream(self):
        with self._kunci:
            return f"http://127.0.0.1:{self.port}/video_feed?t={self._token_sesi}"

    def _buka_kamera(self, indeks):
        # Di Windows, DirectShow (CAP_DSHOW) membuka kamera jauh lebih cepat & buffer lebih rendah
        if sys.platform.startswith("win") and hasattr(cv2, "CAP_DSHOW"):
            cap = cv2.VideoCapture(indeks, cv2.CAP_DSHOW)
            if cap is not None and cap.isOpened():
                return cap
            if cap is not None:
                cap.release()
        cap = cv2.VideoCapture(indeks)
        return cap

    def mulai(self, status_bersama, model, profil_kelas=None, indeks_kamera=None):
        """Mulai capture kamera OpenCV dan tayangkan lewat stream MJPEG lokal."""
        indeks = config.INDEKS_KAMERA if indeks_kamera is None else int(indeks_kamera)
        with self._kunci:
            if self._berjalan and self._indeks_kamera == indeks:
                return True, ""

        self.hentikan()

        cap = self._buka_kamera(indeks)
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            err = (
                f"Kamera indeks {indeks} tidak bisa dibuka. "
                "Pastikan kamera tidak sedang dipakai aplikasi/tab lain, atau coba indeks kamera lain."
            )
            with self._kunci:
                self._pesan_error = err
            return False, err

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.LEBAR_KAMERA)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.TINGGI_KAMERA)
        cap.set(cv2.CAP_PROP_FPS, getattr(config, "TARGET_FPS_KAMERA", 30))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        with self._kunci:
            self._stop_event.clear()
            self._berjalan = True
            self._indeks_kamera = indeks
            self._token_sesi = int(time.time() * 1000)
            self._pesan_error = ""

        self._thread_kamera = threading.Thread(
            target=self._loop_kamera,
            args=(cap, status_bersama, model, profil_kelas),
            name="SignDesk-LocalCameraLoop",
            daemon=True,
        )
        self._thread_kamera.start()

        # Tunggu sejenak hingga frame pertama siap agar <img> langsung tampil mulus
        batas = time.monotonic() + 1.5
        while time.monotonic() < batas:
            with self._kondisi:
                if self._jpeg_terakhir is not None or not self._berjalan:
                    break
            time.sleep(0.02)

        return True, ""

    def _loop_kamera(self, cap, status_bersama, model, profil_kelas):
        param_jpeg = [int(cv2.IMWRITE_JPEG_QUALITY), 80]
        gagal_beruntun = 0
        try:
            while not self._stop_event.is_set():
                ok, img = cap.read()
                if not ok or img is None:
                    gagal_beruntun += 1
                    if gagal_beruntun >= 30:
                        with self._kunci:
                            self._pesan_error = "Koneksi kamera terputus saat membaca frame."
                        break
                    time.sleep(0.01)
                    continue
                gagal_beruntun = 0

                tinggi, lebar = img.shape[:2]
                if lebar > config.LEBAR_KAMERA:
                    skala = config.LEBAR_KAMERA / float(lebar)
                    img = cv2.resize(
                        img,
                        (config.LEBAR_KAMERA, int(round(tinggi * skala))),
                        interpolation=cv2.INTER_LINEAR,
                    )

                # Inferensi berjalan di thread terpisah -> capture & stream tetap instan ~30 FPS
                status_bersama.kirim_frame_untuk_inferensi(img, model, profil_kelas=profil_kelas)
                landmark, info, error_inf = status_bersama.baca_overlay_terakhir()

                if error_inf:
                    if config.CERMINKAN_KAMERA and not config.FITUR_DARI_FRAME_CERMIN:
                        img = cv2.flip(img, 1)
                    cv2.putText(
                        img,
                        f"Deteksi terganggu: {error_inf[:48]}",
                        (14, 34),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 120, 255),
                        2,
                    )
                else:
                    img = gambar_overlay_video(img, landmark, info)

                berhasil_enc, buf = cv2.imencode(".jpg", img, param_jpeg)
                if berhasil_enc:
                    data_jpeg = buf.tobytes()
                    with self._kondisi:
                        self._jpeg_terakhir = data_jpeg
                        self._urutan_frame += 1
                        self._kondisi.notify_all()
        finally:
            cap.release()
            with self._kunci:
                self._berjalan = False
            with self._kondisi:
                self._jpeg_terakhir = None
                self._kondisi.notify_all()

    def hentikan(self):
        """Hentikan kamera dan lepaskan perangkat webcam agar bisa dipakai aplikasi/mode lain."""
        self._stop_event.set()
        with self._kunci:
            self._berjalan = False
            t = self._thread_kamera
            self._thread_kamera = None
        with self._kondisi:
            self._kondisi.notify_all()
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        with self._kondisi:
            self._jpeg_terakhir = None

    def tutup_semua(self):
        self.hentikan()
        try:
            self._http_server.shutdown()
            self._http_server.server_close()
        except Exception:
            pass


@st.cache_resource
def muat_server_kamera_lokal():
    """Buat satu instance ServerKameraMJPEG lokal yang bertahan lintas rerun Streamlit."""
    return ServerKameraMJPEG()


@st.cache_resource
def muat_model_terlatih():
    """Muat model & profil OOD dari models/model_terbaik.joblib.

    Kembalikan (model, nama_model, profil_kelas, pesan_error).
    """
    if not config.MODEL_PATH.exists():
        return (
            None,
            None,
            None,
            f"File model belum ditemukan di `{config.MODEL_PATH}`. "
            "Jalankan `python src/train.py` terlebih dahulu di terminal.",
        )
    try:
        paket = joblib.load(config.MODEL_PATH)
        return (
            paket["model"],
            paket.get("nama_model", "Model"),
            paket.get("profil_kelas"),
            None,
        )
    except Exception as error:
        return None, None, None, f"Gagal memuat model: {error}. Coba jalankan ulang `python src/train.py`."


def prediksi_huruf(model, vektor, profil_kelas=None):
    """Hitung (huruf, keyakinan) dari vektor fitur 127 angka dengan filter OOD."""
    return features.prediksi_huruf_terkalibrasi(model, vektor, profil_kelas=profil_kelas)


def prediksi_gabungan(model, kamus, vektor, gunakan_kamus=True, profil_kelas=None):
    """Gabungkan prediksi Kamus Kustom (jika cocok) dan model alfabet A-Z."""
    if vektor is None:
        return None, 0.0, "Alfabet"
    if gunakan_kamus and kamus is not None and kamus.jumlah_gestur() > 0:
        arti_kustom, skor_kustom = kamus.prediksi(vektor)
        if arti_kustom is not None:
            return arti_kustom, skor_kustom, "Kamus"
    huruf, keyakinan = prediksi_huruf(model, vektor, profil_kelas=profil_kelas)
    return huruf, keyakinan, "Alfabet"


def gambar_overlay_video(img, landmark, info):
    """Gambar skeleton tangan (dan lengan khusus Z), prediksi huruf/gestur, bar stabilisasi, dan teks."""
    cermin_tampilan = config.CERMINKAN_KAMERA and not config.FITUR_DARI_FRAME_CERMIN
    if cermin_tampilan:
        img = cv2.flip(img, 1)

    features.gambar_skeleton_tangan(img, landmark, cermin_x=cermin_tampilan)
    if info.get("lengan_z"):
        arm_z_sensor.gambar_skeleton_lengan_z(img, info["lengan_z"], cermin_x=cermin_tampilan)

    tinggi, lebar = img.shape[:2]
    # Gelapkan hanya pita bar atas & bawah (jauh lebih cepat daripada menyalin seluruh frame)
    tinggi_atas = min(82, tinggi)
    tinggi_bawah = min(60, tinggi)
    img[:tinggi_atas] = (img[:tinggi_atas].astype(np.uint16) * 72 >> 8).astype(np.uint8)
    img[tinggi - tinggi_bawah :] = (
        img[tinggi - tinggi_bawah :].astype(np.uint16) * 72 >> 8
    ).astype(np.uint8)

    status_rekam = info.get("status_rekam")
    if status_rekam and status_rekam.get("aktif"):
        arti_rekam = status_rekam["arti"][:20]
        if status_rekam["fase"] == "persiapan":
            sisa = status_rekam["sisa_detik"]
            cv2.putText(
                img,
                f"SIAP REKAM '{arti_rekam}': {sisa:.1f} dtk",
                (14, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (0, 220, 255),
                2,
            )
            cv2.putText(
                img,
                "Tunjukkan gestur tangan Anda sekarang...",
                (14, 62),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (230, 230, 230),
                1,
            )
        else:
            terkumpul = status_rekam["terkumpul"]
            target = status_rekam["target"]
            cv2.putText(
                img,
                f"MEREKAM '{arti_rekam}': {terkumpul}/{target}",
                (14, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (0, 255, 120),
                2,
            )
            lebar_maks = 260
            isi = int(lebar_maks * min(1.0, terkumpul / max(1, target)))
            cv2.rectangle(img, (14, 46), (14 + lebar_maks, 66), (120, 120, 120), 1)
            if isi > 0:
                cv2.rectangle(img, (14, 46), (14 + isi, 66), (0, 255, 120), -1)
    else:
        huruf = info["huruf_tampil"]
        persen = int(round(info["keyakinan"] * 100))
        warna = (0, 255, 100) if info["keyakinan"] >= config.AMBANG_KEYAKINAN else (0, 200, 255)
        warna_bar = (0, 255, 120)
        if huruf == features.KONTROL_SPASI:
            label_atas = "Kontrol: SPASI (tahan)"
            warna = (255, 220, 0)
            warna_bar = (255, 220, 0)
            skala_font = 0.72
        elif huruf == features.KONTROL_HAPUS:
            label_atas = "Kontrol: HAPUS 1 HURUF"
            warna = (0, 175, 255)
            warna_bar = (0, 175, 255)
            skala_font = 0.72
        elif huruf == features.KONTROL_RESET:
            label_atas = "Kontrol: TAHAN UNTUK RESET..."
            warna = (70, 70, 255)
            warna_bar = (70, 70, 255)
            skala_font = 0.68
        elif info.get("sumber") == "Kamus" and huruf != "-":
            huruf_singkat = huruf[:18] + (".." if len(huruf) > 18 else "")
            label_atas = f"Kamus: {huruf_singkat} ({persen}%)"
            skala_font = 0.68
        elif huruf == "-" and info.get("ada_tangan"):
            label_atas = "Pose netral / bukan isyarat"
            warna = (180, 200, 220)
            skala_font = 0.68
        else:
            label_atas = f"Huruf: {huruf} ({persen}%)"
            if huruf == "Z" and info.get("lengan_z"):
                label_atas += " [sensor lengan]"
            elif huruf in config.HURUF_EKSPERIMENTAL:
                label_atas += " [eksperimental]"
            skala_font = 0.78
        cv2.putText(img, label_atas, (14, 32), cv2.FONT_HERSHEY_SIMPLEX, skala_font, warna, 2)

        # Bar progres stabilisasi (hijau=huruf, cyan=spasi, oranye=hapus, merah=reset)
        lebar_maks = 220
        isi = int(lebar_maks * info["progres"])
        cv2.rectangle(img, (14, 46), (14 + lebar_maks, 66), (120, 120, 120), 1)
        if isi > 0:
            cv2.rectangle(img, (14, 46), (14 + isi, 66), warna_bar, -1)

    potongan = info["teks"][-28:] if len(info["teks"]) > 28 else info["teks"]
    cv2.putText(
        img,
        f"Teks: {potongan}_",
        (14, tinggi - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
    )
    return img


def tampilkan_panel_teks_pengunjung(status_bersama):
    """Panel metrik, status perekaman kamus, dan kontrol teks pengunjung."""
    info = status_bersama.baca_status()

    # Tampilkan status perekaman kamus secara live bila sedang merekam atau baru selesai
    status_rekam = info.get("status_rekam")
    if status_rekam and status_rekam.get("aktif"):
        if status_rekam["fase"] == "persiapan":
            st.warning(
                f"⏳ Bersiap merekam gestur **'{status_rekam['arti']}'** dalam "
                f"**{status_rekam['sisa_detik']:.1f} detik** — arahkan gestur tangan ke kamera!"
            )
        else:
            terkumpul = status_rekam["terkumpul"]
            target = status_rekam["target"]
            st.info(f"🔴 Sedang merekam gestur **'{status_rekam['arti']}'**: **{terkumpul}/{target}** sampel")
            st.progress(min(1.0, terkumpul / max(1, target)))
    elif info.get("rekam_pesan"):
        jenis = info.get("rekam_status_pesan")
        if jenis == "sukses":
            st.success(info["rekam_pesan"])
        elif jenis == "error":
            st.error(info["rekam_pesan"])
        else:
            st.info(info["rekam_pesan"])

    kol_m1, kol_m2, kol_m3 = st.columns(3)
    label_huruf = info["huruf_tampil"]
    peta_kontrol_ui = {
        features.KONTROL_SPASI: "SPASI",
        features.KONTROL_HAPUS: "HAPUS",
        features.KONTROL_RESET: "RESET",
    }
    if label_huruf in peta_kontrol_ui:
        judul_metrik = "Kontrol Gestur"
        label_huruf = peta_kontrol_ui[label_huruf]
    else:
        if label_huruf in config.HURUF_EKSPERIMENTAL:
            label_huruf += " *"
        judul_metrik = "Gestur (Kamus)" if info.get("sumber") == "Kamus" and label_huruf != "-" else "Huruf Terbaca"
    kol_m1.metric(judul_metrik, label_huruf)
    kol_m2.metric("Keyakinan", f"{int(round(info['keyakinan'] * 100))}%")
    kol_m3.metric("Status Tangan", "Terdeteksi" if info["ada_tangan"] else "Tidak ada")

    st.progress(min(1.0, max(0.0, info["progres"])), text="Progres tahan ~1 detik untuk memasukkan huruf/gestur")

    st.markdown("**Teks Hasil Isyarat Pengunjung:**")
    teks_sekarang = info["teks"]
    st.info(teks_sekarang if teks_sekarang else "(Belum ada huruf yang masuk — tahan isyarat ~1 detik di depan kamera)")

    st.caption(
        "🙌 **Kontrol Hands-Free:** `🖐️` Telapak terbuka = **Spasi** *(atau turunkan tangan ±1,8 dtk)*  •  "
        "`👎` Jempol bawah = **Hapus**  •  `🖐️🖐️` 2 telapak = **Reset** *(tahan ±1,8 dtk)*"
    )

    def _rerun_panel():
        if hasattr(st, "fragment"):
            try:
                st.rerun(scope="fragment")
                return
            except Exception:
                pass
        st.rerun()

    t1, t2, t3, t4 = st.columns(4)
    if t1.button("Spasi", use_container_width=True):
        status_bersama.tambah_spasi()
        _rerun_panel()
    if t2.button("Hapus", use_container_width=True):
        status_bersama.hapus_terakhir()
        _rerun_panel()
    if t3.button("Reset", use_container_width=True):
        status_bersama.reset()
        _rerun_panel()
    if t4.button("Salin", use_container_width=True):
        st.session_state["tampilkan_salin"] = True

    if st.session_state.get("tampilkan_salin"):
        st.caption("Klik ikon salin di pojok kanan kotak di bawah ini:")
        st.code(teks_sekarang or "", language=None)


def tampilkan_kamus_kustom(status_bersama):
    """Panel untuk menambah, melihat, dan menghapus gestur di Kamus Gestur Kustom."""
    st.divider()
    kol_judul, kol_tombol = st.columns([3, 2])
    with kol_judul:
        jumlah = status_bersama.kamus.jumlah_gestur()
        st.markdown(f"**Kamus Gestur Kustom** ({jumlah} gestur tersimpan)")
    with kol_tombol:
        buka_form = st.session_state.get("form_tambah_kamus_buka", False)
        label_tombol = "Tutup Form Kamus" if buka_form else "➕ Tambah Kamus"
        if st.button(label_tombol, type="primary" if not buka_form else "secondary", use_container_width=True):
            st.session_state["form_tambah_kamus_buka"] = not buka_form
            status_bersama.hapus_pesan_rekam()
            st.rerun()

    gunakan_kamus = st.checkbox(
        "Aktifkan pengenalan gestur dari Kamus Kustom saat kamera menyala",
        value=status_bersama.kamus_aktif(),
    )
    status_bersama.atur_gunakan_kamus(gunakan_kamus)

    gunakan_kontrol = st.checkbox(
        "Aktifkan kontrol teks hands-free (Auto-Spasi, 🖐️ Spasi, 👎 Hapus, 🖐️🖐️ Reset)",
        value=status_bersama.kontrol_gestur_aktif(),
    )
    status_bersama.atur_kontrol_handsfree(gunakan_kontrol)

    if st.session_state.get("form_tambah_kamus_buka", False):
        with st.container(border=True):
            st.markdown("**Tambah Gestur Baru ke Kamus**")
            st.caption(
                "1) Pastikan kamera sudah menyala (**Mulai Kamera** / **START**), 2) Ketik arti gestur, "
                "3) Klik **Rekam & Simpan Gestur** lalu tunjukkan gestur tangan Anda."
            )

            with st.form("form_kamus_kustom", clear_on_submit=False):
                arti_input = st.text_input(
                    "Arti gestur (kata atau frasa singkat):",
                    max_chars=40,
                    placeholder="Contoh: TERIMA KASIH, TOLONG, DAFTAR",
                )
                jeda_pilihan = st.radio(
                    "Jeda persiapan sebelum merekam:",
                    options=[2.0, 0.0],
                    format_func=lambda d: "2 detik (disarankan untuk gestur 2 tangan)" if d > 0 else "Langsung rekam (0 detik)",
                    horizontal=True,
                )
                submit_rekam = st.form_submit_button("📸 Rekam & Simpan Gestur", use_container_width=True)

            if submit_rekam:
                if not status_bersama.kamera_aktif():
                    st.error("Kamera belum aktif. Klik tombol **Mulai Kamera** / **START** di atas terlebih dahulu.")
                elif not arti_input.strip():
                    st.warning("Isi kolom **Arti gestur** terlebih dahulu.")
                else:
                    status_bersama.mulai_rekam_kamus(arti_input, jeda_detik=jeda_pilihan)
                    st.rerun()

            if status_bersama.baca_status().get("status_rekam"):
                if st.button("Batalkan Perekaman", use_container_width=True):
                    status_bersama.batal_rekam_kamus()
                    st.rerun()

    daftar = status_bersama.kamus.daftar_ringkas()
    if daftar:
        with st.expander(f"Lihat Daftar Kamus Kustom ({len(daftar)})", expanded=True):
            st.caption(
                "Setiap gestur dilengkapi gambar sampel (potongan area tangan saja / ilustrasi landmark) "
                "di `assets/kamus/` dan dapat tampil otomatis di Sisi Petugas (Teks -> Isyarat)."
            )
            kolom_per_baris = 3
            for mulai in range(0, len(daftar), kolom_per_baris):
                potongan = daftar[mulai : mulai + kolom_per_baris]
                kolom_kartu = st.columns(kolom_per_baris)
                for kol, item in zip(kolom_kartu, potongan):
                    with kol:
                        with st.container(border=True):
                            path_img = item.get("path_gambar")
                            if path_img is not None and Path(path_img).exists():
                                st.image(str(path_img), use_container_width=True)
                            else:
                                st.markdown(
                                    f"<div style='border:1px dashed #666; border-radius:8px; padding:24px 6px; "
                                    f"text-align:center; background:#1c2028; color:#eee;'>"
                                    f"<b>{item['arti']}</b></div>",
                                    unsafe_allow_html=True,
                                )
                            st.markdown(f"**{item['arti']}**")
                            st.caption(f"{item['jumlah_tangan']} tangan • {item['jumlah_sampel']} sampel")

                            unggah = st.file_uploader(
                                "Ganti foto sampel",
                                type=["png", "jpg", "jpeg"],
                                key=f"upload_kamus_{item['id']}",
                                label_visibility="collapsed",
                            )
                            if unggah is not None:
                                data_bytes = np.frombuffer(unggah.getvalue(), dtype=np.uint8)
                                img_baru = cv2.imdecode(data_bytes, cv2.IMREAD_COLOR)
                                if img_baru is not None:
                                    status_bersama.kamus.perbarui_gambar_gestur(item["id"], img_baru)
                                    st.rerun()

                            if st.button("🗑️ Hapus", key=f"hapus_kamus_{item['id']}", use_container_width=True):
                                status_bersama.kamus.hapus_gestur(item["id"])
                                st.rerun()


def tampilkan_kolom_petugas(status_bersama=None):
    """Kolom kanan: input balasan petugas dan tampilan urutan gambar isyarat (alfabet & kamus kustom)."""
    st.subheader("Sisi Petugas (Teks -> Isyarat)")
    st.caption(
        "Ketik balasan singkat untuk pengunjung. Kata yang ada di Kamus Kustom otomatis "
        "tampil sebagai gambar sampel kamus; kata lainnya dieja per huruf BISINDO."
    )

    with st.form("form_balasan_petugas", clear_on_submit=False):
        input_teks = st.text_input(
            "Ketik balasan petugas (huruf A-Z):",
            value=st.session_state.get("teks_petugas_terakhir", "HALO SILAKAN"),
            max_chars=60,
            placeholder="Contoh: HALO ADIKARA",
        )
        tombol_tampil = st.form_submit_button("Tampilkan sebagai isyarat", use_container_width=True)

    if tombol_tampil:
        st.session_state["teks_petugas_terakhir"] = input_teks

    teks_aktif = st.session_state.get("teks_petugas_terakhir", input_teks)
    kamus_aktif = status_bersama.kamus if status_bersama is not None else None
    hasil = text_to_sign.teks_ke_isyarat(teks_aktif, kamus=kamus_aktif)

    if hasil["karakter_dibuang"]:
        dibuang_str = ", ".join(repr(k) for k in hasil["karakter_dibuang"])
        st.warning(f"Karakter selain A-Z diabaikan otomatis: {dibuang_str}")

    if not hasil["kata_isyarat"]:
        st.info("Masukkan minimal 1 huruf (A-Z) untuk menampilkan gambar isyarat.")
        return

    st.markdown(f"**Ejaan Isyarat:** `{hasil['teks_bersih']}`")

    ada_eksperimental = False
    Kolom_Per_Baris = 6
    for indeks_kata, kata in enumerate(hasil["kata_isyarat"], start=1):
        adalah_kamus = len(kata) == 1 and kata[0].get("dari_kamus", False)
        if adalah_kamus:
            st.markdown(f"**Kata {indeks_kata}: {kata[0]['huruf']}** *(Kamus Kustom)*")
            kol_k, _ = st.columns([2, 4])
            with kol_k:
                item = kata[0]
                if item["path_gambar"] is not None and Path(item["path_gambar"]).exists():
                    st.image(str(item["path_gambar"]), caption=f"⭐ {item['huruf']}", use_container_width=True)
                else:
                    st.info(f"Gestur kamus: **{item['huruf']}**")
            continue

        huruf_kata = "".join(item["huruf"] for item in kata)
        st.markdown(f"**Kata {indeks_kata}: {huruf_kata}**")

        for mulai in range(0, len(kata), Kolom_Per_Baris):
            potongan = kata[mulai : mulai + Kolom_Per_Baris]
            kolom_gambar = st.columns(Kolom_Per_Baris)
            for kol, item in zip(kolom_gambar, potongan):
                with kol:
                    label_huruf = item["huruf"]
                    if item["eksperimental"]:
                        ada_eksperimental = True
                        label_huruf += " (eks.)"
                    if item["path_gambar"] is not None and Path(item["path_gambar"]).exists():
                        st.image(str(item["path_gambar"]), caption=label_huruf, use_container_width=True)
                    else:
                        st.markdown(
                            f"<div style='border:1px dashed #888; border-radius:8px; padding:18px 6px; "
                            f"text-align:center; background:#222; color:#eee;'>"
                            f"<b style='font-size:1.4em;'>{item['huruf']}</b><br>"
                            f"<small>letakkan {item['huruf']}.png di assets/alfabet/</small></div>",
                            unsafe_allow_html=True,
                        )

    if ada_eksperimental:
        st.caption(
            "*Catatan: Huruf **J** dan **Z** pada BISINDO aslinya melibatkan gerakan/lengan; "
            "untuk **Z**, sensor lengan otomatis aktif saat pose Z diperagakan."
        )


def matikan_aplikasi_dan_cmd(server_kamera, status_bersama):
    """Hentikan kamera, tutup server MJPEG & detektor, lalu matikan proses Streamlit/CMD dengan bersih."""
    try:
        server_kamera.tutup_semua()
    except Exception:
        pass
    try:
        status_bersama.tutup()
    except Exception:
        pass

    def _keluar_tertunda():
        time.sleep(0.6)
        os._exit(0)

    threading.Thread(target=_keluar_tertunda, name="SignDesk-Shutdown", daemon=True).start()


def main():
    st.set_page_config(
        page_title="SignDesk — Mode Loket BISINDO",
        layout="wide",
    )

    status_bersama = muat_status_bersama()
    server_kamera = muat_server_kamera_lokal()

    kol_judul, kol_keluar = st.columns([5, 1])
    with kol_judul:
        st.title("SignDesk — Mode Loket Komunikasi Alfabet BISINDO")
    with kol_keluar:
        st.write("")
        if st.button("🚪 Keluar Aplikasi", type="secondary", use_container_width=True):
            st.session_state["sedang_keluar"] = True

    if st.session_state.get("sedang_keluar"):
        matikan_aplikasi_dan_cmd(server_kamera, status_bersama)
        st.success(
            "✅ **Aplikasi SignDesk telah dihentikan dengan aman.**\n\n"
            "Kamera telah dilepaskan dan proses terminal/CMD otomatis ditutup. "
            "Anda dapat menutup tab browser ini."
        )
        st.stop()

    st.warning(f"**Disclaimer:** {DISCLAIMER_UTAMA}")
    st.caption(INFO_PRIVASI)

    model, nama_model, profil_kelas, pesan_error_model = muat_model_terlatih()

    kol_pengunjung, kol_petugas = st.columns(2, gap="large")

    with kol_pengunjung:
        st.subheader("Sisi Pengunjung (Isyarat -> Teks)")
        if pesan_error_model:
            st.error(pesan_error_model)
            st.info(
                "Kamera belum diaktifkan karena model belum tersedia. "
                "Setelah menjalankan `python src/train.py`, muat ulang (refresh) halaman ini."
            )
        else:
            st.caption(
                f"Model aktif: **{nama_model}** | Ambang keyakinan: **{int(config.AMBANG_KEYAKINAN * 100)}%** | "
                "Huruf **J** & **Z** bertanda *(eksperimental)*."
            )

            mode_kamera = st.radio(
                "Mode Kamera:",
                options=["lokal_mjpeg", "webrtc"],
                format_func=lambda m: (
                    "⚡ Lokal Cepat (MJPEG — Delay Rendah)"
                    if m == "lokal_mjpeg"
                    else "🌐 WebRTC (Browser — Cadangan)"
                ),
                horizontal=True,
                key="mode_kamera_signdesk",
            )

            if mode_kamera == "lokal_mjpeg":
                kol_btn, kol_idx = st.columns([3, 1])
                with kol_idx:
                    indeks_pilih = st.selectbox(
                        "Kamera",
                        options=[0, 1, 2],
                        index=min(2, max(0, int(config.INDEKS_KAMERA))),
                        label_visibility="collapsed",
                        help="Pilih nomor kamera jika webcam utama bukan indeks 0",
                    )
                with kol_btn:
                    sedang_aktif = server_kamera.aktif()
                    if sedang_aktif:
                        if st.button("⏹️ Hentikan Kamera", type="secondary", use_container_width=True):
                            server_kamera.hentikan()
                            status_bersama.reset_pelacak()
                            st.rerun()
                    else:
                        if st.button("▶️ Mulai Kamera (Delay Rendah)", type="primary", use_container_width=True):
                            ok, err = server_kamera.mulai(
                                status_bersama,
                                model,
                                profil_kelas=profil_kelas,
                                indeks_kamera=indeks_pilih,
                            )
                            if not ok and err:
                                st.error(err)
                            else:
                                st.rerun()

                if server_kamera.aktif():
                    url_feed = server_kamera.url_stream()
                    st.markdown(
                        f"<img src='{url_feed}' alt='Kamera SignDesk' "
                        f"style='width:100%; border-radius:10px; display:block; background:#111;' />",
                        unsafe_allow_html=True,
                    )
                else:
                    err_lokal = server_kamera.pesan_error()
                    if err_lokal:
                        st.error(err_lokal)
                    st.markdown(
                        "<div style='border:1px dashed #666; border-radius:10px; padding:56px 16px; "
                        "text-align:center; background:#15171c; color:#bbb;'>"
                        "Kamera belum menyala.<br>"
                        "<small>Klik tombol <b>▶️ Mulai Kamera (Delay Rendah)</b> di atas untuk memulai.</small>"
                        "</div>",
                        unsafe_allow_html=True,
                    )
            else:
                # Lepaskan kamera OpenCV jika sebelumnya aktif di mode lokal agar tidak bentrok dengan WebRTC
                if server_kamera.aktif():
                    server_kamera.hentikan()

                def callback_frame(frame: av.VideoFrame) -> av.VideoFrame:
                    img = frame.to_ndarray(format="bgr24")
                    if not img.flags.writeable:
                        img = img.copy()

                    # Batasi lebar frame maksimal agar pemrosesan ringan dan mulus
                    tinggi, lebar = img.shape[:2]
                    if lebar > config.LEBAR_KAMERA:
                        skala = config.LEBAR_KAMERA / float(lebar)
                        img = cv2.resize(
                            img,
                            (config.LEBAR_KAMERA, int(round(tinggi * skala))),
                            interpolation=cv2.INTER_LINEAR,
                        )

                    # Kirim frame ke thread inferensi latar belakang (non-blocking -> video tetap 30 FPS)
                    status_bersama.kirim_frame_untuk_inferensi(img, model, profil_kelas=profil_kelas)
                    landmark, info, error_inf = status_bersama.baca_overlay_terakhir()

                    if error_inf:
                        if config.CERMINKAN_KAMERA and not config.FITUR_DARI_FRAME_CERMIN:
                            img = cv2.flip(img, 1)
                        cv2.putText(
                            img,
                            f"Deteksi terganggu: {error_inf[:48]}",
                            (14, 34),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (0, 120, 255),
                            2,
                        )
                    else:
                        img = gambar_overlay_video(img, landmark, info)

                    return av.VideoFrame.from_ndarray(img, format="bgr24")

                target_fps = int(getattr(config, "TARGET_FPS_KAMERA", 30))
                webrtc_streamer(
                    key="signdesk-webcam",
                    mode=WebRtcMode.SENDRECV,
                    video_frame_callback=callback_frame,
                    media_stream_constraints={
                        "video": {
                            "width": {"ideal": config.LEBAR_KAMERA},
                            "height": {"ideal": config.TINGGI_KAMERA},
                            "frameRate": {"ideal": target_fps, "max": 30},
                        },
                        "audio": False,
                    },
                    video_html_attrs={"autoPlay": True, "controls": False, "muted": True},
                    async_processing=True,
                )

            # Gunakan st.fragment(run_every=0.3) agar panel teks & metrik responsif tanpa me-reload video
            if hasattr(st, "fragment"):
                panel_otomatis = st.fragment(run_every=0.3)(tampilkan_panel_teks_pengunjung)
                panel_otomatis(status_bersama)
            else:
                if st.button("Segarkan Teks dari Kamera"):
                    st.rerun()
                tampilkan_panel_teks_pengunjung(status_bersama)

            tampilkan_kamus_kustom(status_bersama)

    with kol_petugas:
        tampilkan_kolom_petugas(status_bersama)

    st.divider()
    st.caption(
        f"{DISCLAIMER_UTAMA} | Fase MVP: Alfabet BISINDO (A-Z) + Kamus Gestur Kustom, mendukung isyarat 1 & 2 tangan."
    )


if __name__ == "__main__":
    main()
