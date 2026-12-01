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

import numpy as np

import config
import features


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

    def __init__(self, path_file=None):
        self.path_file = Path(path_file) if path_file else Path(config.FILE_KAMUS_KUSTOM)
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
                    entri_valid.append({
                        "id": str(item.get("id") or f"gestur_{len(entri_valid) + 1}"),
                        "arti": arti,
                        "jumlah_tangan": int(item.get("jumlah_tangan", 1)),
                        "sampel": sampel,
                        "dibuat_pada": str(item.get("dibuat_pada", "")),
                    })
                self._entri = entri_valid
            except Exception:
                self._entri = []
            self._bangun_cache()

    def _simpan_tanpa_kunci(self):
        """Simpan daftar gestur ke disk secara atomik (harus dipanggil di dalam lock)."""
        self.path_file.parent.mkdir(parents=True, exist_ok=True)
        isi = {
            "versi": 1,
            "catatan_privasi": "Hanya berisi angka landmark tangan (127 dimensi) dan arti gestur, tanpa gambar/video.",
            "gestur": self._entri,
        }
        tmp_path = self.path_file.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(isi, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(self.path_file)

    def tambah_gestur(self, arti, daftar_vektor):
        """Tambahkan atau perbarui gestur baru ke kamus dari rekaman vektor landmark."""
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

        entri_baru = {
            "id": f"gestur_{int(time.time() * 1000)}",
            "arti": arti_bersih,
            "jumlah_tangan": jumlah_tangan,
            "sampel": sampel_konsisten,
            "dibuat_pada": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        with self._kunci:
            # Jika arti yang sama sudah ada, perbarui entri tersebut
            self._entri = [e for e in self._entri if e["arti"] != arti_bersih]
            self._entri.append(entri_baru)
            self._bangun_cache()
            self._simpan_tanpa_kunci()

        return {
            "id": entri_baru["id"],
            "arti": entri_baru["arti"],
            "jumlah_tangan": entri_baru["jumlah_tangan"],
            "jumlah_sampel": len(sampel_konsisten),
            "dibuat_pada": entri_baru["dibuat_pada"],
        }

    def hapus_gestur(self, gestur_id):
        """Hapus satu gestur dari kamus berdasarkan id."""
        with self._kunci:
            awal = len(self._entri)
            self._entri = [e for e in self._entri if e["id"] != gestur_id]
            berubah = len(self._entri) != awal
            if berubah:
                self._bangun_cache()
                self._simpan_tanpa_kunci()
            return berubah

    def daftar_ringkas(self):
        """Kembalikan ringkasan semua gestur kustom (tanpa array sampel besar)."""
        with self._kunci:
            return [
                {
                    "id": e["id"],
                    "arti": e["arti"],
                    "jumlah_tangan": e["jumlah_tangan"],
                    "jumlah_sampel": len(e["sampel"]),
                    "dibuat_pada": e["dibuat_pada"],
                }
                for e in self._entri
            ]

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
