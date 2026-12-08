# Bab Hasil dan Evaluasi — Proposal Inovasi Software SignDesk

> **Catatan Penggunaan:** Seluruh angka di bawah ini diambil murni dari hasil pengujian nyata repositori SignDesk (`src/train.py`, `src/evaluate.py`, dan `src/evaluasi_lintas_grup.py` → `reports/evaluasi_lintas_grup.json`), tanpa angka yang dikarang. Jika Anda melakukan uji coba langsung bersama penutur Tuli/pengguna loket, tambahkan hasilnya pada subbab **Evaluasi Pengguna**.

---

## 1. Deskripsi Dataset dan Metodologi Evaluasi

Pengembangan prototipe **SignDesk (Fase MVP: Alfabet BISINDO A–Z + Kamus Gestur Kustom + Kontrol Teks *Hands-Free*)** menggunakan pendekatan ekstraksi titik kunci tangan (*hand landmarks*) melalui **MediaPipe HandLandmarker** (`max_num_hands=2`), dipadukan dengan **`PelacakTanganHalus`** (*One Euro Filter* berbasis 5 titik telapak kaku 2D + *deadzone* + anti-blinking 2 frame + anti-duplikat). Setiap sampel direpresentasikan sebagai vektor fitur berukuran tetap **127 angka** yang terdiri atas:
- Koordinat 3D `(x, y, z)` dari 21 titik per tangan untuk maksimal 2 tangan (126 angka) yang telah **diurutkan dari kiri ke kanan layar** berdasarkan posisi horizontal pergelangan tangan, kemudian **dinormalisasi secara bersama (*joint normalization*)** terhadap titik pusat dan rentang maksimum kedua tangan agar hubungan spasial antar-tangan pada huruf 2-tangan BISINDO tetap terjaga.
- Penanda jumlah tangan terdeteksi (`jumlah_tangan`: `1.0` atau `2.0`) sebagai fitur ke-127.

### Komposisi Data Nyata (Setelah Deduplikasi & Pembersihan Jumlah Tangan)
Dari total **5.106 baris** mentah lintas 4 file CSV di `data/landmarks/`, proses pemuatan data (`src/train.py`) secara otomatis membuang **2.008 baris duplikat lintas CSV** dan **482 baris dengan jumlah tangan tidak konsisten** (misalnya foto huruf 2-tangan yang tangan keduanya luput dari MediaPipe). Total data bersih akhir adalah **2.616 sampel** yang mencakup seluruh **26 kelas huruf (A–Z)**:
1. **Citra Publik (`1.169 sampel bersih`)**:
   - `kaggle` (*Bahasa Isyarat Indonesia BISINDO Alphabets*, `achmadnoer`): **193 sampel**
   - `mendeley` (koleksi BISINDO A–Z Mendeley Data): **426 sampel**
   - `unknown` (gabungan `citra_bisindo` 174 sampel & `mendeley` tambahan 376 sampel): **550 sampel**
2. **Rekaman Mandiri via Webcam (`P01` — `1.447 sampel bersih`)**:
   - Berasal dari **1 penutur internal (`person_id = P01`)**, mencakup seluruh 26 huruf A–Z (55–58 sampel mentah/huruf). Demi menjaga privasi, sistem hanya menyimpan vektor angka landmark beserta label huruf dan kode penutur tanpa menyimpan foto atau rekaman wajah.

### Skema Pengujian Lintas-Grup (*Leave-One-Group-Out*)
Untuk menghindari kebocoran data (*data leakage*) dan mengukur kemampuan generalisasi model pada sumber kamera/penutur yang tidak ikut dilatih, evaluasi dilakukan dengan mengeluarkan **seluruh sampel satu grup** sebagai data uji (`src/evaluasi_lintas_grup.py`). Skenario utama yang menjadi tolok ukur paling ketat adalah:
- **Data Latih (`X_latih`)**: Seluruh 1.169 sampel citra publik (`kaggle`, `mendeley`, `unknown`), diperkaya dengan **augmentasi cermin horizontal** (`cerminkan_fitur`) serta **augmentasi rotasi ±7°/±10° & *jitter* landmark**.
- **Data Uji (`X_uji`)**: Seluruh **1.447 sampel webcam** dari penutur **`P01`**. Dengan skema ini, model sama sekali belum pernah melihat satu pun frame dari kamera maupun tangan penutur `P01` selama pelatihan.

---

## 2. Hasil Eksperimen dan Perkembangan Model

Tabel berikut merangkum perkembangan performa pada uji lintas-penutur terhadap penutur webcam **`P01`**:

| Tahap Eksperimen | Model & Pipeline | Sampel Uji (`P01`) | Akurasi Uji | Macro F1-Score | Huruf Recall 100% | Huruf Recall < 70% |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Baseline awal (tanpa cermin) | Random Forest (300 pohon) | 1.458 | 37,7% | 0,32 | - | - |
| Baseline awal (tanpa cermin) | MLP (128, 64) + StandardScaler | 1.458 | 35,0% | - | - | - |
| Iterasi 1 (+ cermin horizontal — Proposal Penyisihan) | MLP (128, 64) — sebelum pembersihan data | 1.458 | 88,4% | 0,86 | 16 / 26 | `U` (0%), `D` (11%), `Z` (30%) |
| **Versi Final (`evaluasi_lintas_grup.py`)** | **MLP (128, 64) + pembersihan 482 baris + cermin + rotasi/jitter** | **1.447** | **95,1%** | **0,947** | **21 / 26** | **`D` (52%), `Z` (38%)** |

### Hasil Uji Bergantian Lintas 4 Grup (`reports/evaluasi_lintas_grup.json`)

| Grup yang Dikeluarkan Jadi Data Uji | Sampel Latih | Sampel Uji | Akurasi Uji | Macro F1 |
| :--- | :---: | :---: | :---: | :---: |
| **`P01` (Webcam, 1 penutur internal)** | 1.169 | 1.447 | **95,1%** | **0,947** |
| `mendeley` (Citra publik) | 2.190 | 426 | 96,0% | 0,958 |
| `unknown` (Citra BISINDO + Mendeley lain) | 2.066 | 550 | 95,6% | 0,957 |
| `kaggle` (Citra publik) | 2.423 | 193 | 99,5% | 0,996 |

### Performa Kecepatan & Uji Bentrok *Hands-Free* (CPU-Only)
Pengukuran pada laptop pengembang (CPU AMD, Windows, tanpa GPU) menghasilkan:
- **Median waktu proses per frame:** **19,7–21,7 ms** (*p95*: **29,9–32,1 ms**) untuk deteksi MediaPipe + ekstraksi fitur 127-D + klasifikasi MLP + kontrol gestur (jauh di bawah target NFR-01 `< 200 ms`, meningkat dari rata-rata ~35 ms pada versi proposal penyisihan).
- **Beban tambahan pelacak halus (`One Euro Filter`) & kontrol *hands-free*:** `< 0,3 ms/frame` (RAM pipeline ~276 MB).
- **Uji bentrok gestur kontrol *hands-free* terhadap 26 huruf A–Z:** Diuji pada seluruh **5.232 sampel** (2.616 asli + 2.616 cermin) — hanya terjadi **2 bentrok (0,04%)**, keduanya pada huruf `Z` Mendeley (`__SPASI__`).

### Temuan Utama
1. **Dampak Krusial Augmentasi Cermin Horizontal & Pembersihan Data 2-Tangan:**
   - Augmentasi cermin (`cerminkan_fitur`) mengatasi perbedaan orientasi kiri-kanan antara foto dataset publik dan kamera webcam, menaikkan akurasi dari **37,7% → 88,4%**.
   - Pembersihan otomatis **482 baris jumlah tangan tak konsisten** (bersama perbaikan sampel `U` dan augmentasi rotasi/jitter) menaikkan recall huruf `U` dari **0% → 93%** dan akurasi total pada `P01` dari **88,4% → 95,1%**.
2. **Performa per Huruf (`P01`):**
   - **21 dari 26 huruf** mencapai *recall* sempurna **100%** (`A, B, C, E, F, G, H, I, J, L, M, N, O, P, Q, R, S, T, V, W, X`).
   - **24 dari 26 huruf (92,3% alfabet)** mencapai *recall* **≥ 93%** (`K`: 96%, `Y`: 95%, `U`: 93%).

---

## 3. Analisis Kesalahan (*Error Analysis*), Kelemahan, dan Keterbatasan

Pada pengujian `P01` terbaru (1.447 sampel, hanya klasifikator MLP tanpa penstabil frame dan tanpa sensor lengan `Z`), kesalahan terkonsentrasi pada **2 huruf di bawah target 70%**:

1. **`Z` ditebak sebagai `O` (35 kali — *recall* `Z` = 38%)**:
   - *Penyebab*: Pada BISINDO, huruf `Z` melibatkan postur **satu lengan utuh** (bahu–siku–telapak datar), sedangkan detektor tangan hanya membaca 21 titik telapak/jari dan data latih citra publik `Z` sangat sedikit.
   - *Mitigasi di Aplikasi*: Ditambahkan sensor 1 lengan *on-demand* (`src/arm_z_sensor.py` memakai MediaPipe PoseLandmarker Lite) khusus huruf `Z`, sekaligus menandai `Z` sebagai `[eksperimental]` di layar.
2. **`D` ditebak sebagai `P` (18 kali) dan `S` (9 kali — *recall* `D` = 52%)**:
   - *Penyebab*: Huruf `D`, `P`, dan `S` pada BISINDO sama-sama menggunakan 2 tangan dengan kontak jari pada telunjuk pasangan, sehingga kemiringan sudut webcam menggeser koordinat relatif vertikal (`y`).
   - *Mitigasi*: Augmentasi rotasi ±7°/±10° & *jitter* sudah menaikkan recall `D` dari 11% → 52%; perbaikan lanjutan membutuhkan variasi data multi-penutur dan sudut kamera beragam.

### Keterbatasan Sistem Saat Ini (Jujur & Transparan)
- **Evaluasi baru memakai 1 penutur webcam internal (`P01`)**: Frame rekaman webcam bersifat berurutan (bukan sampel independen dari banyak orang), sehingga angka 95,1% belum mencerminkan variasi bentuk tangan pengguna nyata di loket.
- **Belum diuji langsung bersama penutur Tuli / di loket sungguhan**: Validasi langsung bersama komunitas Tuli (GERKATIN, PUSBISINDO, SLB) dan pilot di 1 loket nyata menjadi prioritas langkah berikutnya.
- **Cakupan MVP terbatas pada alfabet A–Z + Kamus Gestur Kustom statis**: Belum mencakup kalimat kontinu BISINDO maupun ekspresi non-manual. Akurasi Kamus Gestur Kustom belum dievaluasi secara kuantitatif.
- **Huruf dinamis (`J` dan `Z`) masih bersifat `[eksperimental]`**: Model MVP masih membaca pose diam per frame; huruf bergerak akan ditangani model sekuens (LSTM/GRU) di Fase 2.

---

## 4. Keterkaitan dengan UU No. 8/2016, SDGs, dan Asta Cita

1. **UU No. 8 Tahun 2016 Pasal 19 & Pasal 24**: Mendukung pemenuhan hak penyandang disabilitas atas akomodasi yang layak, penerjemahan di tempat layanan publik tanpa tambahan biaya (Pasal 19), serta hak memperoleh fasilitas komunikasi bahasa isyarat dalam interaksi resmi (Pasal 24).
2. **SDG 3 (Kehidupan Sehat & Sejahtera — pendukung)**: Konteks pendaftaran layanan kesehatan tempat salah paham data berdampak serius.
3. **SDG 4 (Pendidikan Berkualitas)**: Menyediakan sarana literasi dua arah di loket layanan pendidikan/kampus dan memperkenalkan bentuk alfabet BISINDO secara visual melalui Sisi Petugas (*Teks → Isyarat*).
4. **SDG 8 (Pekerjaan Layak dan Pertumbuhan Ekonomi)**: Menurunkan hambatan komunikasi di loket pelayanan kerja, perbankan, dan administrasi publik.
5. **SDG 9 (Industri, Inovasi, dan Infrastruktur)**: Teknologi asistif ringan (*lightweight*) yang berjalan di CPU laptop standar loket (median ~20–22 ms/frame, tanpa GPU, tanpa server cloud) serta menjamin privasi penuh (*zero video storage*).
6. **Asta Cita 4**: Penguatan SDM dan inklusi penyandang disabilitas berbasis **BISINDO** (dengan target evaluasi kegunaan **SUS ≥ 68** pada tahap uji pengguna berikutnya), dilengkapi posisi etis tegas bahwa SignDesk adalah *"alat bantu komunikasi dasar, bukan pengganti juru bahasa isyarat."*

---

## 5. Lima Pertanyaan Sulit Juri dan Saran Jawaban

### Pertanyaan 1: *"Mengapa kalian hanya menerjemahkan alfabet (A–Z), padahal percakapan sehari-hari penutur Tuli menggunakan kosakata isyarat dan ekspresi wajah?"*
- **Saran Jawaban**:
  "Betul sekali, Bapak/Ibu. Alfabet memang bukan untuk percakapan penuh. Namun di **loket layanan publik**, data paling krusial yang sering salah tangkap justru data spesifik yang wajib dieja: **nama lengkap, inisial, kode booking, atau nama jalan**. Untuk kata layanan yang sering diulang kami menyediakan **Kamus Gestur Kustom** (12 sampel webcam tanpa *retraining*) dan kontrol teks *hands-free*, sementara kosakata layanan penuh adalah target Fase 2 dengan model sekuens."

### Pertanyaan 2: *"Apakah angka 95,1% tidak terlalu optimis? Bagaimana jaminannya pada pengguna baru?"*
- **Saran Jawaban**:
  "Kami menghindari *random split* yang menyebabkan *data leakage* dan menguji model dengan **mengeluarkan seluruh data penutur webcam `P01`** dari pelatihan (`src/evaluasi_lintas_grup.py`). Model dilatih 100% dari 1.169 foto publik lalu diuji pada 1.447 sampel webcam `P01`, menghasilkan **95,1%** (F1 makro 0,947) dengan 21 huruf recall 100%. Namun kami juga jujur mengakui keterbatasannya: penutur webcam baru 1 orang (`P01`) dengan frame berurutan dan masih ada 2 huruf lemah (`D` 52%, `Z` 38%), sehingga validasi multi-penutur bersama komunitas Tuli menjadi langkah pertama kami."

### Pertanyaan 3: *"Kenapa tidak memakai Deep Learning berbasis CNN/Vision Transformer langsung pada gambar kamera, melainkan MediaPipe + MLP?"*
- **Saran Jawaban**:
  "Ada tiga alasan *engineering* untuk komputer loket publik: (1) **Kecepatan di CPU biasa** — terukur median **21,7 ms per frame** tanpa GPU diskrit; (2) **Ketahanan terhadap latar belakang** — normalisasi bersama pada 127 angka landmark membuat model fokus pada geometri tangan, bukan warna baju/tembok; dan (3) **Privasi** — kamera diproses di RAM dan tidak pernah menyimpan foto/video wajah pengunjung."

### Pertanyaan 4: *"Bagaimana menangani perbedaan tangan kidal/kanan, kamera mirror, dan getaran saat 2 tangan berdekatan?"*
- **Saran Jawaban**:
  "Kami tidak bergantung pada label `Left`/`Right` bawaan MediaPipe melainkan mengurutkan tangan berdasarkan koordinat `x` pergelangan, menerapkan *joint normalization* + augmentasi cermin horizontal, serta menambahkan **`PelacakTanganHalus`** (*One Euro Filter* berbasis 5 titik telapak 2D + *deadzone* + redaman ekstra 2-tangan dekat dan anti-blinking 2 frame) agar huruf 2-tangan seperti `M`, `N`, dan `Y` tetap stabil."

### Pertanyaan 5: *"Bagaimana mencegah huruf masuk berulang-ulang atau memaksa menebak saat tangan bergerak, dan bagaimana pengunjung mengoreksi teks tanpa menyentuh mouse petugas?"*
- **Saran Jawaban**:
  "Kami menggabungkan **Gerbang OOD** (menolak pose asing/netral), **penstabil 4 lapis** (`src/stabilizer.py`: ambang keyakinan 70%, margin top-1/top-2 ≥ 0,15, **voting 8 frame**, tahan stabil 1,0 detik + *cooldown* 1,0 detik), serta **kontrol teks *hands-free* hibrida**: *Auto-Space* otomatis saat tangan diturunkan (1,8 dtk) dan gestur non-bentrok (`🖐️` Spasi, `👎` Hapus, `🖐️🖐️` Reset) yang bisa diaktifkan/dimatikan lewat checkbox bersama tombol manual cadangan."
