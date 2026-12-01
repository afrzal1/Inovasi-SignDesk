# Panduan Fitur Kamus Gestur Kustom (SignDesk)

Fitur **Kamus Gestur Kustom** memungkinkan pengguna menambahkan gestur tangan sendiri (1 atau 2 tangan) secara langsung melalui webcam, memberi arti kata/frasa pada gestur tersebut, dan langsung menggunakannya untuk komunikasi *real-time* berdampingan dengan model alfabet BISINDO A–Z.

---

## 1. Alur Penggunaan (User Flow)

1. **Jalankan Aplikasi & Aktifkan Kamera**
   - Buka aplikasi melalui `JALANKAN_APLIKASI.bat` (atau `python run_app.py`).
   - Klik tombol **START** pada jendela kamera di sisi **Pengunjung**.
2. **Buka Form Tambah Kamus**
   - Klik tombol **`➕ Tambah Kamus`** di bawah panel teks pengunjung.
3. **Isi Arti Gestur & Pilih Jeda Persiapan**
   - Ketik arti gestur pada kolom **Arti gestur** (contoh: `TERIMA KASIH`, `TOLONG`, `DAFTAR`).
   - Pilih jeda persiapan:
     - **2 detik** *(disarankan untuk gestur 2 tangan, memberi waktu melepas mouse dan membentuk gestur)*.
     - **Langsung rekam (0 detik)** *(cocok untuk gestur 1 tangan)*.
4. **Rekam Gestur**
   - Klik tombol **`📸 Rekam & Simpan Gestur`**.
   - Selama hitungan mundur (*persiapan*), overlay video menampilkan **`SIAP REKAM '<ARTI>'`**.
   - Setelah hitungan mundur selesai, sistem otomatis mengambil **12 sampel** landmark tangan (*overlay* **`MEREKAM '<ARTI>': X/12`**).
   - Begitu 12 sampel terkumpul (atau minimal 3 sampel jika melewati batas waktu 10 detik), gestur otomatis tersimpan ke `data/kamus_kustom.json` dan **langsung aktif** dikenali di kamera.
5. **Kelola Kamus**
   - Centang/hapus centang **"Aktifkan pengenalan gestur dari Kamus Kustom"** untuk mengaktifkan atau menonaktifkan sementara pencocokan kamus kustom.
   - Buka **`Lihat Daftar Kamus Kustom`** untuk melihat daftar gestur tersimpan beserta jumlah tangan & sampelnya, atau menghapus gestur tertentu dengan tombol **Hapus**.

---

## 2. Cara Kerja di Balik Layar (Arsitektur Teknis)

### A. Alur Perekaman Gestur (`app/app.py` → `src/custom_dictionary.py`)

```text
Klik "➕ Tambah Kamus" & isi "Arti gestur"
  │
  ▼
Klik "📸 Rekam & Simpan Gestur"
  │  (StatusLoketBersama.mulai_rekam_kamus)
  ▼
[Fase 1: Persiapan] — tunggu JEDA_SIAP_KAMUS_DETIK (default 2.0 detik)
  │  (tidak memasukkan teks selama persiapan)
  ▼
[Fase 2: Perekaman] — kumpulkan hingga JUMLAH_SAMPEL_KAMUS (12 frame)
  │  tiap frame: MediaPipe -> ekstrak_fitur() -> vektor 127 angka
  ▼
[Penyaringan & Simpan] — KamusKustom.tambah_gestur()
  │  1. Normalisasi label menjadi HURUF BESAR
  │  2. Pilih jumlah tangan mayoritas (1 atau 2 tangan) agar frame noise terbuang
  │  3. Simpan ke data/kamus_kustom.json secara atomik
```

### B. Alur Pengenalan Real-Time (`prediksi_gabungan`)

Pada setiap frame webcam yang masuk ke `callback_frame`:

```text
Frame Kamera -> MediaPipe Hands -> Vektor Fitur 127 Angka
                                        │
        ┌───────────────────────────────┴───────────────────────────────┐
        ▼ (Kamus Kustom aktif & tidak kosong)                           │
[1] KamusKustom.prediksi(vektor)                                        │
    - Filter gestur dengan jumlah tangan yang sama (1 vs 2 tangan)      │
    - Hitung jarak RMS 3D per landmark ke centroid & sampel terdekat    │
    - Konversi jarak -> skor keyakinan (0% - 100%)                      │
        │                                                               │
        ├── Skor >= AMBANG_KEYAKINAN (0.70) ──► Pakai arti Kamus Kustom │
        │                                                               │
        └── Skor < 0.70 (tidak cocok) ──────────────────────────────────┤
                                                                        ▼
                                                        [2] Model Alfabet A–Z
                                                            (MLPClassifier)
                                                                        │
        ┌───────────────────────────────────────────────────────────────┘
        ▼
[3] PenstabilPrediksi (voting 10 frame + tahan ~1 detik)
    - Jika 1 huruf (A-Z): disambung langsung (contoh: "RAHMA")
    - Jika > 1 karakter (kata kamus): otomatis diberi spasi pemisah
      (contoh: "A TERIMA KASIH ")
```

---

## 3. Metode Pencocokan Gestur (Kenapa Tanpa Training Ulang?)

Berbeda dengan model alfabet A–Z yang dilatih *offline* menggunakan `MLPClassifier`, fitur **Kamus Gestur Kustom** memakai pendekatan **pencocokan berbasis jarak geometris (*few-shot nearest-prototype matching*)** pada ruang fitur 127 dimensi dari `src/features.py`:

1. **Invarian Posisi & Ukuran**: Vektor fitur dari `landmark_ke_fitur()` sudah melalui *joint normalization* (berpusat di rata-rata 0 dan skala maksimum 1), sehingga posisi tangan di kiri/kanan kamera atau jarak dekat/jauh tetap konsisten.
2. **Pemisahan 1 Tangan vs 2 Tangan**: Sistem hanya membandingkan gestur 1 tangan dengan entri 1 tangan (63 koordinat / 21 titik), dan gestur 2 tangan dengan entri 2 tangan (126 koordinat / 42 titik).
3. **Skor Jarak Gabungan**:
   - Menghitung jarak *Root Mean Square* (RMS) 3D per titik landmark terhadap **rata-rata (*centroid*)** sampel gestur (`bobot 0.4`) dan **sampel terdekat** (`bobot 0.6`):
     $$	ext{jarak} = 0{,}4 	imes 	ext{jarak}_{	ext{centroid}} + 0{,}6 	imes \min(	ext{jarak}_{	ext{sampel}})$$
   - Jarak dikonversi ke skor keyakinan:
     $$	ext{keyakinan} = 	ext{clamp}\left(1 - rac{	ext{jarak}}{	ext{AMBANG\_JARAK\_KAMUS}} 	imes (1 - 	ext{AMBANG\_KEYAKINAN}),\; 0,\; 1ight)$$
   - Jika `keyakinan >= 0.70` (setara `jarak <= 0.22`), gestur langsung dikenali tanpa perlu melatih ulang model MLP.

---

## 4. Pengaturan & File Terkait

| File | Peran |
|---|---|
| [`src/custom_dictionary.py`](src/custom_dictionary.py) | Kelas `KamusKustom`: muat/simpan JSON, filter jumlah tangan, hitung jarak & prediksi |
| [`app/app.py`](app/app.py) | Antarmuka `➕ Tambah Kamus`, state perekaman di `StatusLoketBersama`, overlay video, `prediksi_gabungan` |
| [`src/stabilizer.py`](src/stabilizer.py) | `PenstabilPrediksi`: otomatis menambahkan spasi untuk label kata kamus (`len > 1`) |
| [`config.py`](config.py) | Parameter: `FILE_KAMUS_KUSTOM`, `AMBANG_JARAK_KAMUS` (`0.22`), `JUMLAH_SAMPEL_KAMUS` (`12`), `JEDA_SIAP_KAMUS_DETIK` (`2.0`) |
| `data/kamus_kustom.json` | File penyimpanan lokal kamus gestur pengguna (terbentuk otomatis saat gestur pertama disimpan) |

---

## 5. Privasi & Tips Penggunaan

- **Privasi Terjaga**: `data/kamus_kustom.json` **hanya menyimpan angka koordinat landmark tangan** dan label arti gestur — **tidak pernah menyimpan foto, video, atau wajah pengguna**.
- **Tips Akurasi**:
  - Gunakan pencahayaan yang cukup dan pastikan seluruh telapak/jari tangan terlihat utuh di bingkai kamera.
  - Saat merekam, sedikit variasi sudut kecil diperbolehkan, tetapi pertahankan bentuk gestur utama selama 12 sampel diambil.
  - Jika suatu gestur kustom terlalu mirip dengan salah satu huruf alfabet (misalnya sering tertukar dengan huruf `A` atau `B`), rekam ulang dengan pose yang lebih khas atau hapus entri tersebut dari **Lihat Daftar Kamus Kustom**.
