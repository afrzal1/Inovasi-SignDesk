"""Manajemen kamus gestur kustom yang ditambahkan langsung oleh pengguna.

Pengguna dapat menekan tombol "Tambah Kamus" di aplikasi, memperagakan gestur
1 atau 2 tangan di depan kamera, lalu memberi arti kata/frasa untuk gestur itu.

PRIVASI:
- Hanya menyimpan vektor angka landmark (127 angka) + arti gestur di JSON.
- TIDAK menyimpan foto, video, ataupun wajah pengguna.
"""

from collections import Counter
from datetime import datetime
import json
import sys
import threading
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

import config
import features


def potong_gambar_sampel_tangan(frame_bgr, daftar_tangan, ukuran=240, cermin=False):
    """Potong (crop) area tangan saja menjadi gambar kotak rapi (mirip assets/alfabet/).

    Hanya mengambil area sekitar landmark tangan (tanpa wajah) agar privasi tetap terjaga.
    """
    if frame_bgr is None or not daftar_tangan:
        return None

    img = cv2.flip(frame_bgr, 1) if cermin else frame_bgr
    tinggi, lebar = img.shape[:2]
    semua_x = []
    semua_y = []
    for tangan in daftar_tangan:
        for x, y, _ in tangan:
            px = (1.0 - float(x)) * lebar if cermin else float(x) * lebar
            py = float(y) * tinggi
            semua_x.append(px)
            semua_y.append(py)

    if not semua_x:
        return None

    x_min, x_max = min(semua_x), max(semua_x)
    y_min, y_max = min(semua_y), max(semua_y)
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    sisi = max(x_max - x_min, y_max - y_min, 80.0) * 1.45
    setengah = 0.5 * sisi

    x1 = max(0, int(round(cx - setengah)))
    y1 = max(0, int(round(cy - setengah)))
    x2 = min(lebar, int(round(cx + setengah)))
    y2 = min(tinggi, int(round(cy + setengah)))

    potongan = img[y1:y2, x1:x2]
    if potongan.size == 0:
        return None
    return cv2.resize(potongan, (ukuran, ukuran), interpolation=cv2.INTER_AREA)


def render_ilustrasi_landmark(vektor_127, jumlah_tangan=1, ukuran=240):
    """Render gambar sampel ilustrasi skeleton 2D rapi dari vektor landmark tersimpan.

    Dipakai sebagai cadangan otomatis bila gestur lama belum memiliki foto tangkapan tangan.
    """
    kanvas = np.full((ukuran, ukuran, 3), (26, 30, 38), dtype=np.uint8)
    if vektor_127 is None:
        return kanvas

    v = np.asarray(vektor_127, dtype=np.float32)
    nh = 2 if int(jumlah_tangan) >= 2 else 1
    dim = nh * features.UKURAN_TANGAN
    pts = v[:dim].reshape(nh, features.TITIK_PER_TANGAN, 3)

    # Normalisasi koordinat (x, y) ke kanvas kotak dengan margin rapi
    xy = pts[:, :, :2].reshape(-1, 2)
    x_min, y_min = float(xy[:, 0].min()), float(xy[:, 1].min())
    x_max, y_max = float(xy[:, 0].max()), float(xy[:, 1].max())
    rentang = max(x_max - x_min, y_max - y_min, 1e-4)
    margin = int(ukuran * 0.16)
    area = ukuran - 2 * margin
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)

    warna_tangan = [(80, 230, 140), (255, 210, 80)]
    for h in range(nh):
        koord = []
        for x, y, _ in pts[h]:
            px = int(round(ukuran * 0.5 + ((float(x) - cx) / rentang) * area))
            py = int(round(ukuran * 0.5 + ((float(y) - cy) / rentang) * area))
            koord.append((px, py))

        warna_garis = warna_tangan[h % len(warna_tangan)]
        for a, b in features.KONEKSI_TANGAN:
            cv2.line(kanvas, koord[a], koord[b], warna_garis, 2, cv2.LINE_AA)
        for idx, (px, py) in enumerate(koord):
            warna_titik = (0, 255, 255) if idx in (4, 8, 12, 16, 20) else warna_garis
            cv2.circle(kanvas, (px, py), 4 if idx in (0, 4, 8, 12, 16, 20) else 3, warna_titik, -1, cv2.LINE_AA)

    return kanvas


def _simpan_png(gambar_bgr, target_path):
    """Simpan gambar BGR sebagai PNG (aman untuk path berspasi/Windows)."""
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    berhasil, buf = cv2.imencode(".png", gambar_bgr)
    if berhasil:
        target_path.write_bytes(buf.tobytes())
        return True
    return False


def _jarak_rms_landmark(vektor_a, vektor_b, jumlah_tangan):
    """Hitung jarak RMS 3D per titik landmark antara dua vektor fitur."""
    jumlah_tangan = 2 if int(jumlah_tangan) >= 2 else 1
    dim = jumlah_tangan * features.UKURAN_TANGAN
    n_titik = jumlah_tangan * features.TITIK_PER_TANGAN
    selisih = vektor_a[:dim] - vektor_b[:dim]
    return float(np.sqrt(np.sum(selisih * selisih) / n_titik))


def _jarak_ke_keyakinan(jarak, ambang_jarak=config.AMBANG_JARAK_KAMUS):
    """Konversi jarak landmark ke skor keyakinan 0.0 - 1.0."""
    if ambang_jarak <= 0:
        return 0.0
    penalti = (float(jarak) / float(ambang_jarak)) * (1.0 - float(config.AMBANG_KEYAKINAN))
    return float(max(0.0, min(1.0, 1.0 - penalti)))


class KamusKustom:
    """Penyimpanan dan pencocokan real-time untuk gestur kustom pengguna."""

    def __init__(self, path_file=None, dir_gambar=None):
        self.path_file = Path(path_file) if path_file else Path(config.FILE_KAMUS_KUSTOM)
        if dir_gambar is not None:
            self.dir_gambar = Path(dir_gambar)
        elif path_file is not None:
            self.dir_gambar = self.path_file.parent / "gambar_kamus"
        else:
            self.dir_gambar = Path(getattr(config, "ASSETS_KAMUS_DIR", config.BASE_DIR / "assets" / "kamus"))
        self._kunci = threading.Lock()
        self._entri = []
        self._cache_pencocokan = []
        self.muat()

    def _bangun_cache(self):
        """Siapkan array NumPy agar pencocokan real-time di tiap frame sangat cepat."""
        cache = []
        for item in self._entri:
            sampel = np.asarray(item["sampel"], dtype=np.float32)
            if sampel.ndim != 2 or sampel.shape[0] == 0:
                continue
            jumlah_tangan = 2 if int(item["jumlah_tangan"]) >= 2 else 1
            dim = jumlah_tangan * features.UKURAN_TANGAN
            sampel_aktif = sampel[:, :dim]
            centroid = sampel_aktif.mean(axis=0)
            cache.append({
                "id": item["id"],
                "arti": item["arti"],
                "jumlah_tangan": jumlah_tangan,
                "dim": dim,
                "n_titik": jumlah_tangan * features.TITIK_PER_TANGAN,
                "sampel_aktif": sampel_aktif,
                "centroid": centroid,
            })
        self._cache_pencocokan = cache

    def muat(self):
        """Muat daftar gestur kustom dari file JSON."""
        with self._kunci:
            if not self.path_file.exists():
                self._entri = []
                self._cache_pencocokan = []
                return
            try:
                data = json.loads(self.path_file.read_text(encoding="utf-8"))
                entri_mentah = data.get("gestur", []) if isinstance(data, dict) else []
                entri_valid = []
                for item in entri_mentah:
                    if not isinstance(item, dict):
                        continue
                    arti = str(item.get("arti", "")).strip()
                    sampel = item.get("sampel", [])
                    if not arti or not sampel:
                        continue
                    entri_id = str(item.get("id") or f"gestur_{len(entri_valid) + 1}")
                    entri_valid.append({
                        "id": entri_id,
                        "arti": arti,
                        "jumlah_tangan": int(item.get("jumlah_tangan", 1)),
                        "sampel": sampel,
                        "gambar": str(item.get("gambar", "")),
                        "dibuat_pada": str(item.get("dibuat_pada", "")),
                    })
                self._entri = entri_valid
            except Exception:
                self._entri = []
            self._bangun_cache()

    def _path_gambar_entri(self, entri):
        """Kembalikan Path gambar sampel untuk 1 entri (buat ilustrasi otomatis jika belum ada)."""
        path_target = self.dir_gambar / f"{entri['id']}.png"
        if path_target.exists():
            return path_target

        rel = entri.get("gambar", "")
        if rel:
            kandidat = Path(rel)
            if not kandidat.is_absolute():
                kandidat = config.BASE_DIR / rel
            if kandidat.exists():
                return kandidat

        # Entri lama yang belum punya foto: render ilustrasi skeleton tangan dari centroid sampel
        try:
            sampel = np.asarray(entri["sampel"], dtype=np.float32)
            if sampel.ndim == 2 and len(sampel) > 0:
                centroid = sampel.mean(axis=0)
                ilustrasi = render_ilustrasi_landmark(centroid, jumlah_tangan=entri["jumlah_tangan"])
                if _simpan_png(ilustrasi, path_target):
                    return path_target
        except Exception:
            pass
        return None

    def _hapus_file_gambar_entri(self, entri):
        kandidat_list = [self.dir_gambar / f"{entri['id']}.png"]
        rel = entri.get("gambar", "")
        if rel:
            p = Path(rel)
            kandidat_list.append(p if p.is_absolute() else config.BASE_DIR / rel)
        for p in kandidat_list:
            try:
                if p.exists() and p.is_file():
                    p.unlink(missing_ok=True)
            except OSError:
                pass

    def _simpan_tanpa_kunci(self):
        """Simpan daftar gestur ke disk secara atomik (harus dipanggil di dalam lock)."""
        self.path_file.parent.mkdir(parents=True, exist_ok=True)
        isi = {
            "versi": 2,
            "catatan_privasi": "Menyimpan vektor angka landmark (127 dimensi), arti gestur, dan gambar sampel crop tangan saja.",
            "gestur": self._entri,
        }
        tmp_path = self.path_file.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(isi, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(self.path_file)

    def tambah_gestur(self, arti, daftar_vektor, gambar_sampel_bgr=None):
        """Tambahkan atau perbarui gestur baru ke kamus beserta gambar sampelnya."""
        arti_bersih = " ".join(str(arti).strip().upper().split())
        if not arti_bersih:
            raise ValueError("Arti gestur tidak boleh kosong.")
        if not daftar_vektor:
            raise ValueError("Belum ada sampel gestur tangan yang terekam.")

        vektor_arr = [np.asarray(v, dtype=np.float32).tolist() for v in daftar_vektor if v is not None]
        if not vektor_arr:
            raise ValueError("Sampel landmark tangan kosong.")

        # Ambil jumlah tangan mayoritas agar 1-2 frame yang kehilangan tangan ke-2 tidak merusak rata-rata
        hitungan_tangan = Counter(2 if round(float(v[-1])) >= 2 else 1 for v in vektor_arr)
        jumlah_tangan = hitungan_tangan.most_common(1)[0][0]
        sampel_konsisten = [
            v for v in vektor_arr if (2 if round(float(v[-1])) >= 2 else 1) == jumlah_tangan
        ]

        gestur_id = f"gestur_{int(time.time() * 1000)}"
        path_png = self.dir_gambar / f"{gestur_id}.png"
        if gambar_sampel_bgr is not None:
            gambar_simpan = cv2.resize(gambar_sampel_bgr, (240, 240), interpolation=cv2.INTER_AREA)
        else:
            centroid = np.asarray(sampel_konsisten, dtype=np.float32).mean(axis=0)
            gambar_simpan = render_ilustrasi_landmark(centroid, jumlah_tangan=jumlah_tangan)
        _simpan_png(gambar_simpan, path_png)

        try:
            gambar_rel = str(path_png.relative_to(config.BASE_DIR)).replace("\\", "/")
        except ValueError:
            gambar_rel = str(path_png)

        entri_baru = {
            "id": gestur_id,
            "arti": arti_bersih,
            "jumlah_tangan": jumlah_tangan,
            "sampel": sampel_konsisten,
            "gambar": gambar_rel,
            "dibuat_pada": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        with self._kunci:
            # Jika arti yang sama sudah ada, hapus file gambar lama lalu perbarui entri
            lama = [e for e in self._entri if e["arti"] == arti_bersih]
            for e_lama in lama:
                self._hapus_file_gambar_entri(e_lama)
            self._entri = [e for e in self._entri if e["arti"] != arti_bersih]
            self._entri.append(entri_baru)
            self._bangun_cache()
            self._simpan_tanpa_kunci()

        return {
            "id": entri_baru["id"],
            "arti": entri_baru["arti"],
            "jumlah_tangan": entri_baru["jumlah_tangan"],
            "jumlah_sampel": len(sampel_konsisten),
            "path_gambar": path_png if path_png.exists() else None,
            "dibuat_pada": entri_baru["dibuat_pada"],
        }

    def perbarui_gambar_gestur(self, gestur_id, gambar_bgr):
        """Ganti gambar sampel untuk satu gestur kustom (misal dari unggahan pengguna)."""
        if gambar_bgr is None:
            return False
        with self._kunci:
            for e in self._entri:
                if e["id"] == gestur_id:
                    path_png = self.dir_gambar / f"{gestur_id}.png"
                    gambar_kotak = cv2.resize(gambar_bgr, (240, 240), interpolation=cv2.INTER_AREA)
                    if _simpan_png(gambar_kotak, path_png):
                        try:
                            e["gambar"] = str(path_png.relative_to(config.BASE_DIR)).replace("\\", "/")
                        except ValueError:
                            e["gambar"] = str(path_png)
                        self._simpan_tanpa_kunci()
                        return True
        return False

    def hapus_gestur(self, gestur_id):
        """Hapus satu gestur dari kamus berdasarkan id beserta file gambar sampelnya."""
        with self._kunci:
            terhapus = [e for e in self._entri if e["id"] == gestur_id]
            if not terhapus:
                return False
            for e in terhapus:
                self._hapus_file_gambar_entri(e)
            self._entri = [e for e in self._entri if e["id"] != gestur_id]
            self._bangun_cache()
            self._simpan_tanpa_kunci()
            return True

    def daftar_ringkas(self):
        """Kembalikan ringkasan semua gestur kustom beserta path gambar sampelnya."""
        with self._kunci:
            return [
                {
                    "id": e["id"],
                    "arti": e["arti"],
                    "jumlah_tangan": e["jumlah_tangan"],
                    "jumlah_sampel": len(e["sampel"]),
                    "path_gambar": self._path_gambar_entri(e),
                    "dibuat_pada": e["dibuat_pada"],
                }
                for e in self._entri
            ]

    def peta_gambar_per_arti(self):
        """Kembalikan dict {ARTI_UPPER: Path_gambar} untuk lookup cepat di Sisi Petugas (Teks -> Isyarat)."""
        with self._kunci:
            return {
                e["arti"].upper(): self._path_gambar_entri(e)
                for e in self._entri
            }

    def jumlah_gestur(self):
        with self._kunci:
            return len(self._entri)

    def prediksi(self, vektor, ambang_jarak=config.AMBANG_JARAK_KAMUS):
        """Cocokkan vektor 127 angka dengan kamus kustom.

        Kembalikan (arti, keyakinan) atau (None, 0.0) jika belum ada yang cocok.
        """
        if vektor is None:
            return None, 0.0

        v = np.asarray(vektor, dtype=np.float32)
        jumlah_tangan = 2 if round(float(v[-1])) >= 2 else 1

        with self._kunci:
            if not self._cache_pencocokan:
                return None, 0.0
            kandidat = [c for c in self._cache_pencocokan if c["jumlah_tangan"] == jumlah_tangan]

        if not kandidat:
            return None, 0.0

        terbaik_arti = None
        jarak_terkecil = float("inf")

        for item in kandidat:
            dim = item["dim"]
            n_titik = item["n_titik"]
            v_aktif = v[:dim]

            selisih_centroid = item["centroid"] - v_aktif
            jarak_centroid = float(np.sqrt(np.sum(selisih_centroid * selisih_centroid) / n_titik))

            selisih_sampel = item["sampel_aktif"] - v_aktif[None, :]
            jarak_semua = np.sqrt(np.sum(selisih_sampel * selisih_sampel, axis=1) / n_titik)
            jarak_terdekat = float(np.min(jarak_semua))

            jarak_gabungan = 0.4 * jarak_centroid + 0.6 * jarak_terdekat
            if jarak_gabungan < jarak_terkecil:
                jarak_terkecil = jarak_gabungan
                terbaik_arti = item["arti"]

        if terbaik_arti is None:
            return None, 0.0

        keyakinan = _jarak_ke_keyakinan(jarak_terkecil, ambang_jarak=ambang_jarak)
        if keyakinan < config.AMBANG_KEYAKINAN:
            return None, keyakinan
        return terbaik_arti, keyakinan


def uji_kamus_kustom():
    """Uji fungsionalitas KamusKustom tanpa kamera."""
    import tempfile

    print("=== Menguji KamusKustom tanpa kamera ===")
    rng = np.random.default_rng(42)
    tangan_halo = rng.random((21, 3))
    tangan_halo[:, 0] += 0.2
    v_halo = features.landmark_ke_fitur([tangan_halo])

    tangan_lain = rng.random((21, 3))
    tangan_lain[:, 0] += 0.5
    v_lain = features.landmark_ke_fitur([tangan_lain])

    with tempfile.TemporaryDirectory() as tmpdir:
        path_json = Path(tmpdir) / "kamus_test.json"
        kamus = KamusKustom(path_file=path_json)
        assert kamus.jumlah_gestur() == 0

        # Tambah gestur 1 tangan
        sampel = [v_halo + rng.normal(0, 0.01, size=v_halo.shape).astype(np.float32) for _ in range(6)]
        info = kamus.tambah_gestur("halo", sampel)
        assert info["arti"] == "HALO"
        assert info["jumlah_tangan"] == 1
        assert kamus.jumlah_gestur() == 1

        # Uji muat ulang dari JSON
        kamus_reload = KamusKustom(path_file=path_json)
        assert kamus_reload.jumlah_gestur() == 1

        # Uji kecocokan gestur sama
        arti, skor = kamus_reload.prediksi(v_halo)
        assert arti == "HALO" and skor >= config.AMBANG_KEYAKINAN, f"Dapat: {arti}, {skor}"
        print(f"[OK] Gestur cocok: {arti} ({skor:.2%})")

        # Uji gestur berbeda tidak salah cocok
        arti_lain, skor_lain = kamus_reload.prediksi(v_lain)
        assert arti_lain is None, f"Seharusnya None untuk pose acak, dapat: {arti_lain} ({skor_lain})"
        print(f"[OK] Gestur berbeda diabaikan (skor={skor_lain:.2%}).")

        # Uji hapus gestur
        assert kamus_reload.hapus_gestur(info["id"]) is True
        assert kamus_reload.jumlah_gestur() == 0
        print("[OK] Hapus gestur berhasil.")

    print("\nSemua pengujian KamusKustom BERHASIL!")


if __name__ == "__main__":
    uji_kamus_kustom()
