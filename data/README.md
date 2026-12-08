# Data SignDesk

Dokumentasi sumber dataset, lisensi, dan komposisi data yang digunakan pada proyek **SignDesk (MVP Alfabet BISINDO A–Z)**.

## 1. Sumber Dataset & Atribusi

| Dataset / File CSV | Sumber / URL | Lisensi & Sitasi | Jumlah Penutur | Jumlah Sampel | Catatan |
|---|---|---|---|---:|---|
| **Kaggle BISINDO Alphabets** (`landmarks_dari_gambar.csv`, `person_id=kaggle`) | Kaggle: *Bahasa Isyarat Indonesia (BISINDO) Alphabets* (pengunggah: `achmadnoer`, `https://www.kaggle.com/datasets/achmadnoer/alfabet-bisindo`) | Sesuai ketentuan halaman dataset Kaggle (penggunaan riset/non-komersial; cek halaman sumber sebelum distribusi ulang) | Terbatas (dataset gambar publik 1–3 latar: kemeja putih, dinding putih, kemeja titik) | 281 mentah → **193 bersih** | Foto statis A–Z tampak depan; hanya angka landmark yang disimpan di CSV. |
| **Mendeley BISINDO Dataset** (`landmarks_dari_gambar.csv`, `person_id=mendeley`) | Mendeley Data: *BISINDO Dataset* (`https://data.mendeley.com/datasets/4xnkvr88tk`) | Lisensi publik Mendeley Data (wajib mencantumkan sitasi sumber saat publikasi) | Terbatas (dataset citra publik A–Z) | 857 mentah → **426 bersih** | Sebagian gambar huruf 2-tangan yang tangan keduanya luput dari MediaPipe otomatis disaring di `src/train.py`. |
| **Citra BISINDO & Mendeley Tambahan** (`landmarks_raw_images.csv`, `person_id=unknown`) | Ekstraksi gabungan citra publik BISINDO (`citra_bisindo`: 174 & `mendeley`: 376 bersih) | Mengikuti lisensi sumber citra publik masing-masing | Tidak berlabel per individu (`unknown`) | 1.052 mentah → **550 bersih** | Dideduplikasi otomatis terhadap `landmarks_dari_gambar.csv` di `src/train.py`. |
| **Rekaman Webcam Mandiri (`P01`)** (`landmarks_webcam.csv` & `landmarks_kamera.csv`, `person_id=P01`) | Rekaman internal anggota tim (`afrzal1`) menggunakan `src/collect_data.py` | Data internal proyek SignDesk (persetujuan penutur internal, tanpa penyimpanan foto/wajah) | **1 penutur internal (`P01`)** | 1.458 mentah → **1.447 bersih** | 26 huruf A–Z (55–58 sampel/huruf). Kedua file CSV identik dan otomatis dideduplikasi oleh `src/train.py`. |

## 2. Ringkasan Pembersihan Data (`src/train.py`)

Saat `src/train.py` atau `src/evaluasi_lintas_grup.py` dijalankan pada seluruh CSV di `data/landmarks/`:
- Total baris dibaca lintas 4 CSV: **5.106 baris**
- Duplikat lintas CSV yang dibuang: **2.008 baris**
- Baris dengan jumlah tangan tidak konsisten (mis. huruf 2-tangan yang tangan ke-2 gagal terdeteksi MediaPipe): **482 baris**
- **Total data bersih akhir:** **2.616 sampel** mencakup seluruh **26 huruf (A–Z)**:
  - `P01` (webcam): **1.447** sampel
  - `unknown` (`citra_bisindo` + `mendeley`): **550** sampel
  - `mendeley`: **426** sampel
  - `kaggle`: **193** sampel

## 3. Aturan Privasi & Struktur Folder

- `raw_images/`: dataset gambar mentah (tidak di-commit ke Git). Asumsi: satu sub-folder per huruf (`A/` sampai `Z/`).
- `landmarks/`: file CSV berisi **hanya angka koordinat landmark 127 dimensi + label huruf + `person_id`**. Tidak ada foto, video, atau wajah pengguna yang disimpan.
- `kamus_kustom.json`: penyimpanan lokal Kamus Gestur Kustom buatan pengguna (vektor landmark + arti gestur + referensi crop area tangan).
- Rekaman penutur baru (termasuk rencana validasi bersama komunitas Tuli seperti GERKATIN/PUSBISINDO/SLB) wajib disertai **persetujuan tertulis** dan memakai kode anonim (`P02`, `P03`, dst.).
