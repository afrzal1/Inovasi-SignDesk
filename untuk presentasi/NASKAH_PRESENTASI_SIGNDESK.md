# Naskah Presentasi Finalis 10 Menit — SignDesk

> **Panduan Cepat untuk Tim:**
> - **Total durasi:** 10 menit (7,5 menit bicara + 2,5 menit *live demo*).
> - **Acuan:** Proposal Penyisihan ADIKARA 2026 (*Tim THIS IS A REQUIRED QUESTION — Universitas Telkom*) + Branch `main` terbaru (`d575f96`: *One Euro Filter*, **Kontrol Teks *Hands-Free* Hibrida**, Kamus Gestur Kustom + kartu gambar petugas, dan sensor lengan `Z` *on-demand*).
> - **Kecepatan bicara ideal:** santai dan jelas (±125 kata/menit). Jangan terburu-buru; beri jeda 1 detik setiap pergantian slide.
> - **Pembagian tugas (jika bertim 2–3 orang):**
>   - *Pembicara 1:* Slide 1–3 (Masalah & Konteks Data)
>   - *Pembicara 2:* Slide 4–6 (Solusi, Cara Kerja & Operator Live Demo)
>   - *Pembicara 3:* Slide 7–10 (Hasil Evaluasi, Keterbatasan, Rencana & Penutup)

---

## Slide 1 — Cover (`0:00 – 0:20` | 20 detik)
**Visual di layar:** Judul *SignDesk*, subjudul, dan 4 contoh kartu isyarat nyata `H-A-L-O`.

### Naskah Bicara
> "Selamat pagi/siang Dewan Juri **ADIKARA 2026** yang kami hormati.
> Kami dari **Tim THIS IS A REQUIRED QUESTION, Universitas Telkom** — saya bersama Rafi Syaputra, Afrizal Sysdianto Prathama, dan Salman Muhammad Zumhur — membawakan **SignDesk**, prototipe alat bantu komunikasi BISINDO dua arah untuk loket layanan publik.
> Aplikasi ini membaca alfabet A sampai Z untuk satu maupun dua tangan, dilengkapi Kamus Gestur Kustom dan kontrol teks *hands-free*, berjalan langsung di CPU laptop biasa tanpa GPU, dan tidak pernah menyimpan video pengunjung."

### Catatan Pemahaman Tim
- **Kenapa langsung sebut "prototipe MVP"?** Agar juri langsung tahu kita realistis dan tidak melebih-lebihkan produk.
- **Apa itu BISINDO?** Bahasa Isyarat Indonesia — bahasa isyarat alami komunitas Tuli Indonesia (berbeda dengan SIBI di sekolah formal). Banyak huruf BISINDO memakai **dua tangan sekaligus** (seperti `H` dan `A` di layar).

---

## Slide 2 — Masalah (`0:20 – 1:30` | 1 menit 10 detik)
**Visual di layar:** 4 kartu data besar (`1,92 juta`, `±500`, `1 : 3.840`, `91%`) dan kutipan Deputi Kemenko PMK.

### Naskah Bicara
> "Mengapa SignDesk dibutuhkan? Mari kita lihat data resmi Kemenko PMK yang dirilis **3 Oktober 2025**.
> Di Indonesia terdapat sekitar **1,92 juta penyandang Tuli**, namun tenaga **Juru Bahasa Isyarat — atau JBI — yang bersertifikat resmi baru sekitar 500 orang** di seluruh Indonesia.
> Artinya, satu JBI secara rasio harus melayani **3.840 penyandang Tuli** — padahal rekomendasi ideal yang dirujuk Kemenko PMK adalah **1 banding 100**.
> Di samping itu, **91 persen** penyandang Tuli memakai bahasa isyarat sehari-hari yang berbeda dari yang diajarkan di sekolah formal.
> Seperti ditegaskan Deputi Kemenko PMK, memang ada *gap* komunikasi nyata antara layanan publik dan masyarakat Tuli. Di loket rumah sakit, kampus, atau kelurahan, hampir mustahil menempatkan satu JBI manusia di setiap meja."

### Catatan Pemahaman Tim
- **Kenapa tertulis rilis `3 Okt 2025`?** Pertemuan/audiensinya berlangsung 1 Oktober 2025, dan siaran resmi di situs `kemenkopmk.go.id` terbit **3 Oktober 2025** — kita seragamkan menyebut `3 Oktober 2025` agar 100% cocok dengan Slide 10 Referensi [1].
- **Hal yang wajib dipahami:** Angka `1,92 juta`, `±500 JBI`, `1:3.840`, dan `91%` adalah data resmi yang disampaikan Deputi Kemenko PMK, bukan hasil survei kita sendiri.
- **Gestur:** Tunjuk angka **`±500`** lalu **`1 : 3.840`** agar juri langsung menangkap ketimpangannya.

---

## Slide 3 — Konteks Hukum & Batas Klaim (`1:30 – 2:30` | 1 menit)
**Visual di layar:** Grafik perbandingan `1 : 100` vs `1 : 3.840`, kartu UU No. 8/2016 Pasal 19, dan kartu *Batas klaim kami*.

### Naskah Bicara
> "Secara grafik, beban layanan per satu JBI di Indonesia **38 kali lipat** lebih tinggi dari rekomendasi.
> Padahal, **Undang-Undang Nomor 8 Tahun 2016 Pasal 19 dan Pasal 24** sudah menjamin hak penyandang disabilitas untuk memperoleh akomodasi yang layak, penerjemahan di tempat layanan publik **tanpa tambahan biaya**, serta fasilitas komunikasi bahasa isyarat dalam interaksi resmi.
> Lalu mengapa tidak cukup menulis di kertas saja? Seperti kami catat di proposal dari data BPS, **17,85 persen** penyandang disabilitas usia di atas lima tahun tidak pernah mengenyam pendidikan formal, sehingga tulisan tangan saja tidak selalu efektif bagi semua pengunjung.
> Di sini kami juga ingin jujur soal cakupan target kami. WHO mencatat 430 juta orang di dunia membutuhkan rehabilitasi gangguan pendengaran, tetapi tidak semuanya memakai bahasa isyarat. Target SignDesk jauh lebih spesifik: **pengguna bahasa isyarat di loket layanan tatap muka**."

### Catatan Pemahaman Tim
- **Selaras Proposal PDF (Bab 1.1 & 1.2):** Menyebut **Pasal 19 & Pasal 24** UU 8/2016 plus angka **17,85% tidak pernah sekolah formal (BPS)** langsung menjawab pertanyaan klasik juri *"kenapa tidak menulis di kertas saja?"* sekaligus menyambung dengan proposal penyisihan Anda.
- **Beda angka 2,5 juta (Proposal) vs 1,92 juta (PPT):** Jika ditanya juri, jelaskan bahwa `>2,5 juta` di proposal berasal dari artikel tentang Pusbisindo, sedangkan di PPT kita memakai data terbaru kementerian (**Kemenko PMK, rilis 3 Okt 2025: 1,92 juta**).

---

## Slide 4 — Solusi SignDesk (`2:30 – 3:30` | 1 menit)
**Visual di layar:** *Screenshot* asli aplikasi terbaru (`branch main`) + 3 kartu fitur + strip *disclaimer*.

### Naskah Bicara
> "Inilah tampilan nyata aplikasi SignDesk versi terbaru yang sudah berjalan lokal. Kami merancangnya dalam **satu layar untuk dua arah komunikasi**.
> Di **sisi kiri** untuk Pengunjung: webcam membaca alfabet BISINDO A sampai Z untuk satu maupun dua tangan. Uniknya, pengunjung juga bisa mengatur teks secara **hands-free** tanpa menyentuh mouse petugas — tersedia *Auto-Space* otomatis saat tangan diturunkan, telapak terbuka untuk Spasi, jempol ke bawah untuk Hapus, dan dua telapak terbuka untuk Reset, lengkap dengan tombol manual cadangan.
> Di **sisi kanan** untuk Petugas: petugas mengetik balasan singkat, dan aplikasi menampilkannya sebagai **kartu gambar Kamus Kustom** jika cocok, atau ejaan huruf BISINDO.
> Kami juga menyediakan **Kamus Gestur Kustom**: pengguna bisa merekam kata yang sering dipakai — seperti *TERIMA KASIH* atau *DAFTAR* — cukup 12 sampel webcam tanpa melatih ulang model.
> Dan kami tampilkan *disclaimer* tegas di layar: **SignDesk adalah alat bantu komunikasi dasar, bukan pengganti juru bahasa isyarat.**"

### Catatan Pemahaman Tim
- **Antisipasi pertanyaan juri: "Kenapa petugas tidak ketik teks biasa saja?"**
  - Jawab jujur: *"Fungsi utama di loket memang membaca isyarat pengunjung menjadi teks untuk petugas. Fitur teks ke kartu isyarat di sisi kanan bersifat pendukung visual sekaligus literasi BISINDO bagi petugas, dan kami akan memvalidasi preferensi tampilannya langsung bersama penutur Tuli pada tahap uji komunitas."*
- **Keunggulan baru di `main`:** Kartu Kamus Kustom otomatis tampil di sisi petugas saat kata tersebut diketik!

---

## Slide 5 — Cara Kerja Singkat (`3:30 – 4:20` | 50 detik)
**Visual di layar:** Alur 4 langkah (`Kamera → Titik tangan → Klasifikasi → Teks stabil`) + 3 angka KPI (`21,7 ms`, `0`, `2.616`).

### Naskah Bicara
> "Secara teknis, kami sengaja membuatnya ringan agar bisa dipakai di laptop loket biasa tanpa GPU.
> Alurnya: kamera lokal MJPEG dibaca oleh **MediaPipe** lalu dihaluskan oleh **One Euro Filter** agar titik tangan tidak bergetar ketika dua tangan berdekatan seperti huruf M, N, dan Y.
> Selanjutnya vektor 127 angka diproses secara berprioritas: mengecek Kamus Kustom, gestur kontrol *hands-free*, lalu klasifikator **MLP** dengan pengaman anti-salah baca, sebelum distabilkan lewat *voting* 8 frame dan tahan sekitar satu detik.
> Hasil pengukuran kami di laptop pengembang tanpa GPU: waktu prosesnya hanya **19,7 hingga 21,7 milidetik per frame** (*p95* di bawah 32 milidetik — membaik dari ~35 ms di proposal penyisihan), dan uji gestur *hands-free* pada seluruh **5.232 sampel A–Z** hanya mencatat tingkat bentrok **0,04 persen** (2 sampel pada huruf Z).
> Demi privasi, **nol foto atau video pengunjung yang disimpan** — total data latih bersih yang kami pakai adalah **2.616 sampel** dari gabungan dataset publik Kaggle, Mendeley, dan 1 penutur webcam internal."

### Catatan Pemahaman Tim (Istilah Teknis dalam Bahasa Sederhana)
- **MediaPipe + One Euro Filter:** MediaPipe mendeteksi 21 titik tangan per tangan; *One Euro Filter* adalah penghalus pintar yang membuat titik tidak gemetar saat tangan diam, tapi tetap responsif saat tangan bergerak cepat.
- **MLP (*Multi-Layer Perceptron*):** model *machine learning* ringan yang menebak huruf dari 127 angka koordinat (jauh lebih cepat dan kebal warna baju dibanding CNN gambar mentah).
- **Catatan jujur latensi `21,7 ms`:** Diukur dari 63 frame gambar aset di laptop pengembang (CPU AMD, Windows), bukan uji webcam langsung di loket nyata.

---

## Slide 6 — Demo Langsung (`4:20 – 6:50` | 2 menit 30 detik)
**Visual di layar:** 3 langkah simulasi loket (termasuk *hands-free*) + catatan cadangan & huruf eksperimental.

### Naskah Bicara (Sambil `Alt+Tab` ke Aplikasi SignDesk)
> "Sekarang mari kita lihat aplikasinya berjalan langsung dalam simulasi loket singkat."
>
> *(Buka browser SignDesk, pastikan checkbox **Aktifkan kontrol teks hands-free** tercentang, lalu klik **Mulai Kamera (Delay Rendah)**)*
>
> "**Langkah pertama, sisi Pengunjung dengan kontrol *hands-free*.** Saya eja nama pendek tiga huruf... *(peragakan 3 huruf stabil, misal `A-N-I` atau `B-I-M-A`, tahan ~1 detik per huruf hingga masuk kotak teks)*. Sekarang tanpa menyentuh mouse sama sekali, saya tunjukkan satu telapak terbuka selama kurang dari satu detik untuk **Spasi** *(atau jempol ke bawah untuk **Hapus** satu huruf jika salah)* — bar indikator di kamera langsung mengonfirmasi aksinya."
>
> "**Langkah kedua, Kamus Gestur Kustom.** Misalkan loket sering memakai kata *TERIMA KASIH*. Saya klik **Tambah Kamus**, ketik *TERIMA KASIH*, lalu rekam 12 sampel... *(tunggu hitungan mundur & 12 sampel selesai)*. Begitu saya peragakan lagi, kata *TERIMA KASIH* langsung masuk utuh tanpa dieja."
>
> "**Langkah ketiga, sisi Petugas.** Petugas mengetik balasan *HALO BISA TERIMA KASIH* di sisi kanan, klik **Tampilkan sebagai isyarat** — perhatikan kata *HALO* dan *BISA* muncul sebagai urutan huruf BISINDO, sedangkan *TERIMA KASIH* langsung muncul sebagai **kartu gambar Kamus Kustom**."
>
> *(Kembali ke PowerPoint Slide 7)*

### Catatan Pemahaman & Persiapan Wajib Sebelum Demo
- **PENTING — Mode *Hands-Free*:** Di branch `main`, kontrol *hands-free* aktif otomatis (`🖐️` tahan 0,85 dtk = Spasi; `👎` tahan 0,90 dtk = Hapus; `🖐️🖐️` tahan 1,80 dtk = Reset; turun tangan 1,8 dtk = Auto-Space). Jika saat latihan dirasa terlalu sensitif di cahaya panggung, cukup **nonaktifkan checkbox kontrol *hands-free*** sebelum demo dan pakai tombol manual `Spasi/Hapus`.
- **Hindari huruf `D`, `J`, dan `Z` saat demo cepat:** `D` recall-nya 52%, sedangkan `J` dan `Z` bertanda **eksperimental**. Pakai huruf recall 100% (`A, B, C, E, H, I, L, M, N, O, S`).
- **Siapkan video cadangan 60 detik** di laptop kalau kamera/lampu panggung bermasalah.

---

## Slide 7 — Hasil Evaluasi (`6:50 – 8:00` | 1 menit 10 detik)
**Visual di layar:** Grafik *recall* 26 huruf pada `P01` + 3 KPI (`95,1%`, `0,947`, `21/26`).

### Naskah Bicara
> "Bagaimana progres performa model kami dari tahap **Proposal Penyisihan ADIKARA** menuju final?
> Kami tetap konsisten menghindari pembagian data acak agar tidak ada kebocoran data: seluruh rekaman webcam penutur **P01** dikeluarkan dari pelatihan, sehingga model dilatih murni dari **1.169 sampel foto publik** dan diuji pada **1.447 sampel webcam P01**.
> Pada proposal penyisihan, *baseline* kami berada di **88,4 persen** (16 huruf recall 100%, dengan huruf U masih 0 persen). Setelah kami menyaring **482 sampel data publik yang gagal mendeteksi tangan kedua** dan menambah augmentasi rotasi serta *jitter*, akurasi melonjak menjadi **95,1 persen** (+6,7 poin), **F1 makro 0,947**, **21 dari 26 huruf mencapai recall 100 persen**, dan recall huruf **U melompat dari 0 ke 93 persen**.
> Namun kami tetap jujur menampilkan 2 huruf yang masih di bawah target 70 persen: **D** di 52 persen dan **Z** di 38 persen — ini evaluasi klasifikator MLP murni tanpa penstabil maupun sensor lengan Z."

### Catatan Pemahaman Tim
- **Apa itu `P01`?** Kode anonim (*Penutur 01*) dari anggota tim (`afrzal1`) yang merekam 26 huruf A–Z lewat webcam pakai `src/collect_data.py` (1.458 sampel mentah, 1.447 bersih).
- **Apa itu *Recall* & *F1 Makro*?** *Recall* = persentase huruf benar yang berhasil ditebak tepat (`D = 52%` artinya 52% sampel `D` tepat, sisanya tertukar `P`/`S`). *F1 Makro* (`0,947`) = rata-rata gabungan ketepatan & kelengkapan untuk seluruh 26 huruf secara setara.
- **Reprodusibel:** Skrip `src/evaluasi_lintas_grup.py` dan hasilnya `reports/evaluasi_lintas_grup.json` ada di repositori untuk dicek ulang kapan saja.

---

## Slide 8 — Keterbatasan (`8:00 – 8:50` | 50 detik)
**Visual di layar:** 4 kartu keterbatasan + grafik akurasi 4 grup bergantian (`P01`, `Mendeley`, `Citra BISINDO + Mendeley lain`, `Kaggle`).

### Naskah Bicara
> "Kami ingin jujur tentang apa saja yang **belum terbukti** dari prototipe ini.
> Pertama, huruf **D** masih 52 persen karena sering tertukar dengan P dan S, dan huruf **Z** 38 persen karena tertukar O.
> Kedua, data webcam mandiri kami baru berasal dari **satu penutur (P01)** dengan frame yang berurutan — jadi angka 95 persen ini belum tentu sama ketika dipakai sepuluh orang baru dengan bentuk tangan berbeda.
> Ketiga, aplikasi ini **belum diuji langsung bersama penutur Tuli** maupun di loket layanan sungguhan.
> Keempat, huruf bergerak **J dan Z masih eksperimental** karena model MVP masih membaca pose diam, dan akurasi **Kamus Gestur Kustom** serta kontrol *hands-free* juga belum kami ukur secara kuantitatif di banyak penutur.
> Grafik di kanan menunjukkan uji bergantian pada empat sumber data yang kami punya — konsisten di 95 hingga 99,5 persen — tetapi variasi penuturnya memang masih terbatas."

### Catatan Pemahaman Tim
- **Arti 4 grup di grafik kanan:** `P01` (rekaman webcam 1 anggota tim), `Mendeley`, `Citra BISINDO + Mendeley lain`, dan `Kaggle` (3 kelompok foto publik). Tiap grup bergantian dikeluarkan dari data latih untuk menguji generalisasi.

---

## Slide 9 — Langkah Berikutnya (`8:50 – 9:40` | 50 detik)
**Visual di layar:** 3 langkah rencana validasi + strip keselarasan UU 8/2016, SDG 4/8/9, Asta Cita 4.

### Naskah Bicara
> "Karena keterbatasan tadi, kami belum mengklaim dampak besar sebelum melakukan tiga langkah validasi nyata.
> **Pertama, validasi komunitas:** kami ingin bekerja sama dengan penutur Tuli — misalnya lewat GERKATIN, PUSBISINDO, atau SLB terdekat — untuk memverifikasi gestur dan mengukur akurasi per penutur baru.
> **Kedua, pilot di satu loket nyata & uji SUS:** menguji langsung apakah SignDesk mempercepat dan mengurangi kesalahan ejaan nama dibandingkan kertas, serta mengukur **System Usability Scale (SUS)** dengan target minimal **68** sesuai proposal.
> **Ketiga, Fase 2:** memperluas dari alfabet ke kosakata layanan dan model sekuens untuk menangani huruf bergerak seperti J dan Z.
> Secara arah kebijakan, proyek ini selaras dengan amanat UU Nomor 8 Tahun 2016 Pasal 19 dan 24, mendukung SDG 4, 8, 9 (serta SDG 3 sebagai konteks layanan kesehatan pendukung) dan Asta Cita 4. Kami belum memiliki mitra resmi saat ini — dan validasi komunitas itulah langkah pertama kami."

### Catatan Pemahaman Tim
- **Kenapa jujur "belum ada mitra resmi"?** Agar tidak terkesan mengklaim nama GERKATIN/PUSBISINDO/SLB tanpa kerja sama tertulis.
- **Model sekuens (Fase 2):** Model seperti LSTM/GRU yang membaca **rangkaian gerakan antar-frame**, bukan hanya pose diam 1 frame.

---

## Slide 10 — Referensi & Penutup (`9:40 – 10:00` | 20 detik)
**Visual di layar:** Daftar 7 referensi resmi dan internal.

### Naskah Bicara
> "Seluruh data statistik, dasar hukum, rincian dataset di `data/README.md`, dan skrip pengukuran evaluasi tercantum pada halaman referensi ini dan dapat ditelusuri ulang di repositori kami.
> Sebagai penutup: **SignDesk tidak dimaksudkan menggantikan sekitar 500 Juru Bahasa Isyarat di Indonesia — melainkan hadir untuk menjembatani loket-loket harian yang belum terjangkau JBI.**
> Terima kasih Dewan Juri, kami siap menerima pertanyaan."

---

## Ringkasan Cepat Q&A (5 Pertanyaan Paling Sering Muncul dari Juri)

1. **"Kenapa hanya alfabet, padahal teman Tuli tidak berkomunikasi dengan mengeja huruf per huruf?"**
   - *Jawab:* "Betul, Bapak/Ibu. Alfabet bukan untuk percakapan penuh. Di loket pendaftaran, data yang paling rawan salah justru yang memang harus dieja — seperti nama lengkap, inisial, atau kode booking. Untuk kata yang sering diulang kami siapkan Kamus Gestur Kustom, sedangkan kosakata layanan penuh adalah target Fase 2."
2. **"Kenapa tidak pakai kamera + Deep Learning CNN langsung dari gambar?"**
   - *Jawab:* "Laptop loket umumnya tidak punya GPU. Dengan titik landmark MediaPipe + MLP, waktu proses hanya ~21,7 ms di CPU biasa, lebih tahan warna baju/latar belakang, dan kita tidak pernah menyimpan foto wajah pengguna."
3. **"Bagaimana kalau penuturnya kidal, kamera webcam-nya *mirror*, atau tangannya bergetar saat 2 tangan berdekatan?"**
   - *Jawab:* "Di `features.py`, kami tidak mengandalkan label Left/Right bawaan MediaPipe melainkan mengurutkan tangan dari posisi horizontal pergelangan di layar, menambah augmentasi cermin horizontal, serta memasang `PelacakTanganHalus` (*One Euro Filter* + *deadzone* + anti-blinking 2 frame) agar huruf 2-tangan dekat seperti `M`, `N`, dan `Y` tetap halus."
4. **"Apa maksud huruf J dan Z diberi tanda eksperimental?"**
   - *Jawab:* "Model MVP kami membaca pose diam per frame agar ringan di CPU, sedangkan J dan Z pada BISINDO melibatkan gerakan serta bentuk lengan utuh. Untuk Z kami sudah menambah sensor lengan *on-demand* (`PoseLandmarker`), tetapi keduanya tetap kami tandai eksperimental sampai Fase 2 memakai model sekuens."
5. **"Sudah pernah dicoba oleh teman Tuli asli?"**
   - *Jawab:* "Belum, Bapak/Ibu — uji kami baru pada dataset publik dan satu penutur webcam internal (`P01`). Karena itu di Slide 8 dan 9 kami menyatakannya secara terbuka dan menjadikan uji bersama komunitas Tuli sebagai prioritas pertama setelah tahap MVP ini."
