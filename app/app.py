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

import config
from custom_dictionary import KamusKustom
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
        self.huruf_tampil = "-"
        self.keyakinan = 0.0
        self.progres = 0.0
        self.ada_tangan = False
        self.sumber_prediksi = "Alfabet"
        self.detektor = None
        self.waktu_frame_terakhir = 0.0

        # Status perekaman gestur kustom
        self.rekam_aktif = False
        self.rekam_arti = ""
        self.rekam_mulai_waktu = 0.0
        self.rekam_batas_waktu = 0.0
        self.rekam_target_sampel = config.JUMLAH_SAMPEL_KAMUS
        self.rekam_sampel = []
        self.rekam_pesan = ""
        self.rekam_status_pesan = ""

    def ambil_detektor(self):
        with self.kunci:
            if self.detektor is None:
                self.detektor = features.buat_detektor(gambar_statis=False)
            return self.detektor

    def atur_gunakan_kamus(self, aktif):
        with self.kunci:
            self.gunakan_kamus = bool(aktif)

    def kamus_aktif(self):
        with self.kunci:
            return self.gunakan_kamus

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
            self.rekam_pesan = ""
            self.rekam_status_pesan = ""
        return True

    def batal_rekam_kamus(self):
        with self.kunci:
            self.rekam_aktif = False
            self.rekam_sampel = []
            self.rekam_pesan = "Perekaman gestur dibatalkan."
            self.rekam_status_pesan = "info"

    def hapus_pesan_rekam(self):
        with self.kunci:
            self.rekam_pesan = ""
            self.rekam_status_pesan = ""

    def perbarui_dari_frame(self, huruf_mentah, keyakinan, ada_tangan, vektor=None, sumber="Alfabet"):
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

                terkumpul = len(self.rekam_sampel)
                if terkumpul >= self.rekam_target_sampel or sekarang > self.rekam_batas_waktu:
                    if terkumpul >= 3:
                        try:
                            info_simpan = self.kamus.tambah_gestur(self.rekam_arti, self.rekam_sampel)
                            self.rekam_pesan = (
                                f"Gestur '{info_simpan['arti']}' ({info_simpan['jumlah_tangan']} tangan, "
                                f"{info_simpan['jumlah_sampel']} sampel) berhasil disimpan ke kamus!"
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

            # Mode deteksi normal
            status = self.penstabil.perbarui(huruf_mentah, keyakinan)
            self.huruf_tampil = status["huruf_stabil"] or (huruf_mentah if huruf_mentah else "-")
            self.keyakinan = float(keyakinan)
            self.progres = float(status["progres"])
            self.sumber_prediksi = sumber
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

    def reset(self):
        with self.kunci:
            self.penstabil.reset()
            self.huruf_tampil = "-"
            self.keyakinan = 0.0
            self.progres = 0.0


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


@st.cache_resource
def muat_model_terlatih():
    """Muat model dari models/model_terbaik.joblib. Kembalikan (model, nama_model, pesan_error)."""
    if not config.MODEL_PATH.exists():
        return (
            None,
            None,
            f"File model belum ditemukan di `{config.MODEL_PATH}`. "
            "Jalankan `python src/train.py` terlebih dahulu di terminal.",
        )
    try:
        paket = joblib.load(config.MODEL_PATH)
        return paket["model"], paket.get("nama_model", "Model"), None
    except Exception as error:
        return None, None, f"Gagal memuat model: {error}. Coba jalankan ulang `python src/train.py`."


def prediksi_huruf(model, vektor):
    """Hitung (huruf, keyakinan) dari vektor fitur 127 angka."""
    if model is None or vektor is None:
        return None, 0.0
    X = np.asarray(vektor, dtype=np.float32).reshape(1, -1)
    if hasattr(model, "predict_proba"):
        peluang = model.predict_proba(X)[0]
        idx = int(np.argmax(peluang))
        return str(model.classes_[idx]), float(peluang[idx])
    return str(model.predict(X)[0]), 1.0


def prediksi_gabungan(model, kamus, vektor, gunakan_kamus=True):
    """Gabungkan prediksi Kamus Kustom (jika cocok) dan model alfabet A-Z."""
    if vektor is None:
        return None, 0.0, "Alfabet"
    if gunakan_kamus and kamus is not None and kamus.jumlah_gestur() > 0:
        arti_kustom, skor_kustom = kamus.prediksi(vektor)
        if arti_kustom is not None:
            return arti_kustom, skor_kustom, "Kamus"
    huruf, keyakinan = prediksi_huruf(model, vektor)
    return huruf, keyakinan, "Alfabet"


def gambar_overlay_video(img, landmark, info):
    """Gambar titik landmark, prediksi huruf/gestur, bar stabilisasi, dan teks di frame video."""
    tinggi, lebar = img.shape[:2]
    for tangan in landmark:
        for x, y, _ in tangan:
            cv2.circle(img, (int(x * lebar), int(y * tinggi)), 4, (0, 255, 0), -1)

    if config.CERMINKAN_KAMERA and not config.FITUR_DARI_FRAME_CERMIN:
        img = cv2.flip(img, 1)

    # Latar bar atas & bawah agar tulisan mudah dibaca
    lapisan = img.copy()
    cv2.rectangle(lapisan, (0, 0), (lebar, 82), (20, 20, 20), -1)
    cv2.rectangle(lapisan, (0, tinggi - 60), (lebar, tinggi), (20, 20, 20), -1)
    cv2.addWeighted(lapisan, 0.72, img, 0.28, 0, img)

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
        if info.get("sumber") == "Kamus" and huruf != "-":
            huruf_singkat = huruf[:18] + (".." if len(huruf) > 18 else "")
            label_atas = f"Kamus: {huruf_singkat} ({persen}%)"
            skala_font = 0.68
        else:
            label_atas = f"Huruf: {huruf} ({persen}%)"
            if huruf in config.HURUF_EKSPERIMENTAL:
                label_atas += " [eksperimental]"
            skala_font = 0.8
        cv2.putText(img, label_atas, (14, 32), cv2.FONT_HERSHEY_SIMPLEX, skala_font, warna, 2)

        # Bar progres stabilisasi 1 detik
        lebar_maks = 220
        isi = int(lebar_maks * info["progres"])
        cv2.rectangle(img, (14, 46), (14 + lebar_maks, 66), (120, 120, 120), 1)
        if isi > 0:
            cv2.rectangle(img, (14, 46), (14 + isi, 66), (0, 255, 120), -1)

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

    if st.session_state.get("form_tambah_kamus_buka", False):
        with st.container(border=True):
            st.markdown("**Tambah Gestur Baru ke Kamus**")
            st.caption(
                "1) Pastikan kamera sudah menyala (**START**), 2) Ketik arti gestur, "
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
                    st.error("Kamera belum aktif. Klik tombol **START** pada kotak video di atas terlebih dahulu.")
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
        with st.expander(f"Lihat Daftar Kamus Kustom ({len(daftar)})", expanded=False):
            st.caption("Hanya menyimpan angka koordinat tangan (tanpa foto/video) di `data/kamus_kustom.json`.")
            for item in daftar:
                c1, c2 = st.columns([4, 1])
                with c1:
                    st.markdown(
                        f"**{item['arti']}** — {item['jumlah_tangan']} tangan "
                        f"({item['jumlah_sampel']} sampel)"
                    )
                with c2:
                    if st.button("Hapus", key=f"hapus_kamus_{item['id']}", use_container_width=True):
                        status_bersama.kamus.hapus_gestur(item["id"])
                        st.rerun()


def tampilkan_kolom_petugas():
    """Kolom kanan: input balasan petugas dan tampilan urutan gambar isyarat (fingerspelling)."""
    st.subheader("Sisi Petugas (Teks -> Isyarat)")
    st.caption("Ketik balasan singkat untuk pengunjung, lalu tampilkan sebagai urutan huruf isyarat BISINDO.")

    with st.form("form_balasan_petugas", clear_on_submit=False):
        input_teks = st.text_input(
            "Ketik balasan petugas (huruf A-Z):",
            value=st.session_state.get("teks_petugas_terakhir", "HALO SILAKAN"),
            max_chars=60,
            placeholder="Contoh: NAMA SIAPA",
        )
        tombol_tampil = st.form_submit_button("Tampilkan sebagai isyarat", use_container_width=True)

    if tombol_tampil:
        st.session_state["teks_petugas_terakhir"] = input_teks

    teks_aktif = st.session_state.get("teks_petugas_terakhir", input_teks)
    hasil = text_to_sign.teks_ke_isyarat(teks_aktif)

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
            "*Catatan: Huruf **J** dan **Z** pada BISINDO aslinya melibatkan gerakan; "
            "pada MVP ini ditampilkan sebagai pose statis (eksperimental)."
        )


def main():
    st.set_page_config(
        page_title="SignDesk — Mode Loket BISINDO",
        layout="wide",
    )

    st.title("SignDesk — Mode Loket Komunikasi Alfabet BISINDO")
    st.warning(f"**Disclaimer:** {DISCLAIMER_UTAMA}")
    st.caption(INFO_PRIVASI)

    status_bersama = muat_status_bersama()
    model, nama_model, pesan_error_model = muat_model_terlatih()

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

            def callback_frame(frame: av.VideoFrame) -> av.VideoFrame:
                img = frame.to_ndarray(format="bgr24")
                if not img.flags.writeable:
                    img = img.copy()

                # Batasi lebar frame maksimal agar pemrosesan real-time ringan dan tidak freeze
                tinggi, lebar = img.shape[:2]
                if lebar > config.LEBAR_KAMERA:
                    skala = config.LEBAR_KAMERA / float(lebar)
                    img = cv2.resize(
                        img,
                        (config.LEBAR_KAMERA, int(round(tinggi * skala))),
                        interpolation=cv2.INTER_AREA,
                    )

                img = features.siapkan_frame_untuk_deteksi(img)
                try:
                    detektor = status_bersama.ambil_detektor()
                    vektor, landmark = features.ekstrak_fitur_dan_landmark(img, detektor)
                    huruf_mentah, keyakinan, sumber = prediksi_gabungan(
                        model,
                        status_bersama.kamus,
                        vektor,
                        gunakan_kamus=status_bersama.kamus_aktif(),
                    )
                    info = status_bersama.perbarui_dari_frame(
                        huruf_mentah,
                        keyakinan,
                        ada_tangan=(vektor is not None),
                        vektor=vektor,
                        sumber=sumber,
                    )
                    img = gambar_overlay_video(img, landmark, info)
                except Exception as exc:
                    if config.CERMINKAN_KAMERA and not config.FITUR_DARI_FRAME_CERMIN:
                        img = cv2.flip(img, 1)
                    cv2.putText(
                        img,
                        f"Deteksi terganggu: {str(exc)[:48]}",
                        (14, 34),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 120, 255),
                        2,
                    )
                return av.VideoFrame.from_ndarray(img, format="bgr24")

            webrtc_streamer(
                key="signdesk-webcam",
                mode=WebRtcMode.SENDRECV,
                video_frame_callback=callback_frame,
                media_stream_constraints={
                    "video": {
                        "width": {"ideal": config.LEBAR_KAMERA},
                        "height": {"ideal": config.TINGGI_KAMERA},
                        "frameRate": {"ideal": 24, "max": 30},
                    },
                    "audio": False,
                },
                video_html_attrs={"autoPlay": True, "controls": False, "muted": True},
                async_processing=True,
            )

            # Gunakan st.fragment(run_every=0.5) jika versi Streamlit mendukung agar teks otomatis terbarui
            if hasattr(st, "fragment"):
                panel_otomatis = st.fragment(run_every=0.5)(tampilkan_panel_teks_pengunjung)
                panel_otomatis(status_bersama)
            else:
                if st.button("Segarkan Teks dari Kamera"):
                    st.rerun()
                tampilkan_panel_teks_pengunjung(status_bersama)

            tampilkan_kamus_kustom(status_bersama)

    with kol_petugas:
        tampilkan_kolom_petugas()

    st.divider()
    st.caption(
        f"{DISCLAIMER_UTAMA} | Fase MVP: Alfabet BISINDO (A-Z) + Kamus Gestur Kustom, mendukung isyarat 1 & 2 tangan."
    )


if __name__ == "__main__":
    main()
