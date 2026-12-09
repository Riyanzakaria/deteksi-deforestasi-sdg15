---
title: "Deteksi Aktivitas Deforestasi Hutan Tropis melalui Klasifikasi Multi-Label Citra Satelit Berbasis Deep Learning"
subtitle: "Laporan Proyek Learning Problem"
author:
- "Kelompok 10"
- "Riyan Zakaria Zulkarnain (244311058)"
- "Andrian Maulana (244311036)"
- "Program Studi Teknologi Rekayasa Perangkat Lunak"
- "Politeknik Negeri Madiun"
date: "Desember 2026"
toc-title: "Daftar Isi"
---

# BAB I PENDAHULUAN

## 1.1 Latar Belakang

Hutan tropis penting bagi keanekaragaman hayati dan iklim, tetapi terus menyusut akibat tebang bakar, penebangan selektif, pertambangan, dan pembukaan lahan. Pemantauannya selama ini masih manual dan lambat, karena bergantung pada inspeksi lapangan dan pembacaan citra oleh analis. Hansen dkk. (2013) mencatat kehilangan hutan dunia sebesar 2,3 juta kilometer persegi pada tahun 2000 sampai 2012; pada kurun itu deforestasi di Brasil menurun, tetapi deforestasi di Indonesia justru meningkat. Citra satelit kini tersedia melimpah, jadi persoalannya bukan lagi ketersediaan data, melainkan cara memberi label pada citra itu secara otomatis. Proyek ini menjawab persoalan tersebut dengan membangun klasifikasi multi-label pada citra satelit hutan tropis, agar aktivitas penyebab deforestasi dapat dikenali oleh model dan area yang terindikasi gundul dapat lebih dulu diperiksa di lapangan.

## 1.2 Rumusan Masalah

1. Bagaimana mengklasifikasikan 17 label tutupan lahan dan aktivitas manusia pada satu citra satelit hutan tropis secara otomatis?
2. Bagaimana menangani label langka penyebab deforestasi, yang frekuensinya di bawah 1 sampai 7 persen, agar recall-nya tidak tertutup label dominan?
3. Seberapa besar kenaikan F2-score dari machine learning klasik ke CNN transfer learning?
4. Bagaimana penyetelan threshold per label memengaruhi keseimbangan recall dan precision?

## 1.3 Tujuan Penelitian

1. Membangun dan membandingkan tiga model, yaitu model baseline, model advanced, dan model deep learning, pada data yang sama.
2. Model deep learning mencapai F2-score minimal 0,87 pada data uji, dengan patokan hasil penelitian terbitan sebesar 0,89 sampai 0,93.
3. Recall label penyebab deforestasi naik dari model baseline, yang dibuktikan dari perbandingan hasil per label dan penyetelan threshold.
4. Tersedia analisis kesalahan dan catatan etika, termasuk batas generalisasi model dari hutan Amazon ke hutan Indonesia.

## 1.4 Pelaksanaan Pengajuan

Pengajuan ide proyek dilaksanakan pada 6 November 2026. Pada hari itu, kelompok mengumpulkan formulir pengajuan ide beserta proposal singkat yang memuat latar belakang, rumusan masalah, tujuan, keterkaitan dengan tujuan pembangunan berkelanjutan, dan rancangan metode. Repository GitHub proyek juga dibuat pada 6 November 2026 dan dapat diakses publik, sehingga seluruh berkas dan perkembangan pekerjaan proyek tersimpan di satu tempat. Tautan repository dan tautan dataset yang dipakai dicantumkan pada lampiran laporan ini.

# BAB II TINJAUAN PUSTAKA DAN KETERKAITAN SDG

## 2.1 Studi Literatur

Ji dkk. (2020), pada dataset yang sama, memodelkan kaitan antarlabel memakai CNN dan RNN (DenseNet121-BC, attention, dan LSTM); pembobotan loss tiap label menaikkan F2-score, terutama untuk label langka. Hansen dkk. (2013) memetakan perubahan tutupan hutan dunia dari citra satelit beresolusi 30 m dan menunjukkan skala kehilangan hutan global pada 2000 sampai 2012. Dua temuan itu menjadi pijakan proyek ini: persoalannya nyata dan terukur, dan cara menanganinya sudah mempunyai contoh pada dataset yang sama.

## 2.2 Keterkaitan dengan SDG

| Aspek | Isi |
| --- | --- |
| SDG | SDG 15 (Life on Land) |
| Target | 15.2 |
| Bunyi target | Pengelolaan hutan secara lestari, penghentian deforestasi, dan pemulihan hutan yang terdegradasi |
| Relevansi proyek | Model yang mampu menandai citra berisi aktivitas perusak hutan membantu pemantauan kawasan hutan dalam skala besar, yang merupakan langkah awal pengelolaan dan perlindungan hutan pada target tersebut |

Pemantauan adalah pintu masuknya: sebelum hutan bisa dikelola dan dilindungi, perubahan di dalamnya harus terlihat lebih dulu. Di situlah proyek ini berkontribusi pada target 15.2, yaitu menyediakan cara membaca citra satelit kawasan hutan secara otomatis dan dalam jumlah besar, sehingga tanda-tanda deforestasi bisa ditemukan lebih awal.

# BAB III METODE

## 3.1 Gambaran Pendekatan

Sebanyak 40.479 citra latih JPG berukuran 256 x 256 piksel dibagi menjadi data latih, validasi, dan uji. Model baseline dan advanced bekerja dari fitur warna dan tekstur yang diekstrak dari citra. Model deep learning memakai ResNet50 pretrained ImageNet dengan kepala klasifikasi multi-label. Penilaian memakai F2-score keseluruhan dan per label serta analisis kesalahan pada label langka. Pelatihan model deep learning dijalankan di Google Colab dengan GPU Tesla T4.

## 3.2 Tabel Learning Problem

Tabel 3.1 Learning Problem proyek deteksi deforestasi

| Komponen | Isian |
| --- | --- |
| Target | 17 label multi-label pada tiap citra: 4 label kondisi atmosfer, 6 label tutupan lahan umum, dan 7 label langka terkait aktivitas penyebab deforestasi; keluaran model berupa vektor biner 17 dimensi |
| Objective | F2-score (beta = 2) setinggi mungkin pada data uji, dengan penekanan pada recall label penyebab deforestasi; target nilai minimal 0,87 dan recall label langka di atas hasil baseline |
| Data | Citra satelit Planet: Understanding the Amazon from Space (Kaggle, 2017): 40.479 citra latih berukuran 256 x 256 piksel dengan 17 label; jenis data citra; akses legal dengan bergabung ke kompetisi secara gratis |

## 3.3 Protokol Evaluasi

Penilaian model memakai F2-score dengan beta 2 secara micro pada data uji sebagai metrik utama, dan metrik ini berlaku sama untuk ketiga model. Nilai beta 2 membuat recall lebih berbobot daripada precision, sesuai tujuan proyek yang menekankan penemuan label penyebab deforestasi. Selain nilai keseluruhan, hasil juga dibaca per label melalui F2-score dan recall tiap label, dengan sorotan khusus pada empat label penyebab deforestasi, yaitu slash_burn, selective_logging, artisinal_mine, dan conventional_mine. Model baseline dan model advanced memakai threshold tetap sebesar 0,5, sedangkan model deep learning memakai threshold yang disetel per label dan penyetelannya hanya dilakukan pada data validasi, tidak pernah pada data uji. Target yang ditetapkan adalah model deep learning mencapai F2-score minimal 0,87 pada data uji.

Tabel 3.2 Protokol evaluasi yang sudah dikunci

| Aspek | Ketentuan |
| --- | --- |
| Metrik utama | F2-score micro pada data uji, sama untuk ketiga model |
| Metrik tambahan | F2 dan recall tiap label, dengan sorotan pada label penyebab deforestasi (slash_burn, selective_logging, artisinal_mine, conventional_mine) |
| Data penyetelan | Data validasi, tidak pernah memakai data uji |
| Target keberhasilan | F2 minimal 0,87 pada data uji |

## 3.4 Rancangan Model

Ketiga model sengaja dibandingkan secara berjenjang. Baseline yang sederhana menjadi patokan awal, model advanced menunjukkan seberapa jauh fitur buatan tangan bisa didorong, dan deep learning membaca citranya langsung tanpa fitur buatan. Semuanya diuji pada data uji yang sama dengan protokol yang sama, jadi selisih hasilnya berasal dari modelnya, bukan dari cara mengujinya.

Tabel 3.3 Rancangan ketiga model

| Model | Masukan | Cara kerja | Threshold |
| --- | --- | --- | --- |
| Baseline: Logistic Regression | Fitur warna dan tekstur citra | Satu pengklasifikasi biner untuk tiap label | Tetap 0,5 |
| Advanced: Random Forest | Fitur warna dan tekstur yang sama | Hutan keputusan, 200 pohon untuk tiap label | Tetap 0,5 |
| Deep learning: ResNet50 | Citra asli yang diubah ukurannya ke 224 x 224 piksel | Transfer learning dari bobot ImageNet, backbone dibekukan pada tahap awal, sigmoid pada tiap label, loss binary cross-entropy | Disetel per label pada data validasi |

# BAB IV DATA UNDERSTANDING

## 4.1 Informasi Dataset

Dataset yang dipakai adalah data latih kompetisi Planet: Understanding the Amazon from Space yang diselenggarakan di Kaggle pada tahun 2017. Dataset ini berisi 40.479 citra satelit wilayah hutan Amazon, masing-masing berukuran 256 x 256 piksel dalam format JPG. Setiap citra diberi label secara multi-label, artinya satu citra dapat membawa beberapa label sekaligus dari 17 label yang tersedia.

Tabel 4.1 Informasi dataset

| Keterangan | Isi |
| --- | --- |
| Nama | Planet: Understanding the Amazon from Space |
| Sumber | Kompetisi Kaggle tahun 2017 |
| Citra latih berlabel | 40.479 citra |
| Citra uji tanpa label | Sekitar 40.668 citra (tidak dipakai pada proyek ini) |
| Ukuran citra | 256 x 256 piksel, format JPG 3 kanal (tersedia juga format TIF 4 kanal) |
| Akses | Bergabung ke kompetisi di Kaggle (gratis) |
| Berkas yang dipakai | train-jpg.tar.7z (629.296.207 byte) dan train_v2.csv (40.479 baris label) |
| Rata-rata label | 2,87 label per citra (paling sedikit 1, paling banyak 9) |

Citra berasal dari satelit Planet yang memotret kawasan hutan Amazon pada 2016 sampai awal 2017, dengan resolusi sekitar 3,7 m per piksel. Label pada tiap citra dibaca oleh manusia dari keadaan yang terlihat pada satu citra bertanggal, jadi label menyatakan keadaan dan jejak yang terlihat pada tanggal pemotretan, bukan perubahan hutan dari waktu ke waktu.

## 4.2 Deskripsi Fitur

Fitur pada proyek ini adalah 17 label yang menjadi target prediksi, terbagi menjadi tiga kelompok:

Tabel 4.2 Kelompok label

| Kelompok label | Label |
| --- | --- |
| Kondisi atmosfer (tepat satu pada tiap citra) | clear, partly_cloudy, haze, cloudy |
| Tutupan lahan umum | primary, water, habitation, agriculture, cultivation, road |
| Label langka terkait aktivitas manusia | bare_ground, blooming, blow_down, slash_burn, selective_logging, artisinal_mine, conventional_mine |

Tabel 4.3 Statistik kunci label

| Statistik kunci | Nilai |
| --- | --- |
| Label terbanyak | primary, 37.513 citra (92,68 persen) |
| Label terjarang | blow_down, 98 citra (0,24 persen) |
| Ketimpangan | Sekitar 383 banding 1 antara label terbanyak dan terjarang |

Dataset ini dipakai karena labelnya memang dirancang untuk membaca isi hutan dari citra satelit, dan persoalannya nyata: satu citra bisa berisi hutan primer, sungai, dan lahan garapan sekaligus, jadi tugasnya multi-label dan bukan klasifikasi satu label biasa. Tantangan utamanya juga terlihat sejak awal dari angka di atas, yaitu ketimpangan label yang ekstrem, dan tantangan itulah yang menentukan pilihan metrik serta rancangan model.

## 4.3 Analisis Kondisi Data

Seluruh 40.479 citra dibuka dan diperiksa satu per satu. Hasilnya: tidak ada citra rusak, tidak ada berkas yang hilang, dan tidak ada duplikat. Ditemukan 73 baris yang token labelnya tertulis dua kali pada berkas label mentah, sehingga penghitungan label memakai kehadiran label per citra, bukan jumlah token. Pemeriksaan aturan label cuaca menemukan satu baris tanpa label cuaca sama sekali, dan tidak ada baris dengan label cuaca lebih dari satu. Masalah terbesar data ini bukan kerusakan, melainkan ketimpangan label 383 banding 1 seperti pada subbab sebelumnya.

## 4.4 Eksplorasi Data dan Insight

Eksplorasi awal menunjukkan dataset ini adalah persoalan klasifikasi multi-label yang timpang. Setiap citra membawa rata-rata 2,87 label, dengan jumlah label paling sedikit 1 dan paling banyak 9 label pada satu citra. Label primary muncul pada 37.513 citra atau 92,68 persen dari seluruh data, sedangkan label paling jarang adalah blow_down yang hanya muncul pada 98 citra atau 0,24 persen, disusul conventional_mine dengan 100 citra atau 0,25 persen. Artinya, frekuensi label terbanyak dan terjarang berjarak sekitar 383 banding 1. Ketimpangan ini menjadi perhatian utama untuk pemodelan berikutnya, karena label penyebab deforestasi yang justru paling penting, seperti slash_burn dengan 209 citra, selective_logging dengan 340 citra, dan artisinal_mine dengan 339 citra, semuanya berada di kelompok label jarang. Untuk label cuaca, setiap citra memiliki tepat satu label cuaca dan tidak ditemukan citra yang membawa dua label cuaca sekaligus. Label cuaca terbanyak adalah clear dengan 28.431 citra atau 70,24 persen, diikuti partly_cloudy sebanyak 7.261 citra, haze sebanyak 2.697 citra, dan cloudy sebanyak 2.089 citra. Satu catatan soal penghitungan: pada berkas label asli terdapat 73 baris yang token labelnya tertulis ganda di dalam kolom tags, contohnya label cultivation yang tertulis dua kali pada satu baris yang sama. Karena itu, seluruh penghitungan distribusi label pada laporan ini memakai kehadiran label per citra, bukan jumlah kejadian token, agar satu citra tidak terhitung dua kali untuk label yang sama. Distribusi lengkap 17 label sebelum dan sesudah pembersihan disajikan pada Tabel 4.4 berikut.

Tabel 4.4 Distribusi 17 label sebelum dan sesudah pembersihan data

| Label | Sebelum pembersihan | Sesudah pembersihan | Persen sesudah pembersihan |
| --- | --- | --- | --- |
| agriculture | 12.315 | 12.315 | 30,42 |
| artisinal_mine | 339 | 339 | 0,84 |
| bare_ground | 862 | 862 | 2,13 |
| blooming | 332 | 332 | 0,82 |
| blow_down | 98 | 98 | 0,24 |
| clear | 28.431 | 28.431 | 70,24 |
| cloudy | 2.089 | 2.089 | 5,16 |
| conventional_mine | 100 | 100 | 0,25 |
| cultivation | 4.477 | 4.477 | 11,06 |
| habitation | 3.660 | 3.660 | 9,04 |
| haze | 2.697 | 2.697 | 6,66 |
| partly_cloudy | 7.261 | 7.261 | 17,94 |
| primary | 37.513 | 37.513 | 92,68 |
| road | 8.071 | 8.071 | 19,94 |
| selective_logging | 340 | 340 | 0,84 |
| slash_burn | 209 | 209 | 0,52 |
| water | 7.411 | 7.410 | 18,31 |

Eksplorasi dikerjakan pada notebook 01 dan diringkas menjadi beberapa temuan yang memengaruhi pemodelan:

- Label cultivation muncul pada 11,1 persen seluruh citra, tetapi pada citra berlabel agriculture kemunculannya naik menjadi 27,4 persen. Kedua label ini memang berkaitan, yaitu garapan di dalam kawasan pertanian.
- Label water muncul pada 18,3 persen seluruh citra, tetapi pada citra berlabel artisinal_mine kemunculannya 88,2 persen. Tambang rakyat pada data ini hampir selalu berada di dekat air, sesuai cara kerjanya yang memakai air sungai.
- Dari 862 citra berlabel bare_ground, hanya 70 yang juga memuat label inti aktivitas manusia dan 206 yang memuat water; 627 sisanya tidak memuat keduanya. Jadi bare_ground sebagian besar adalah lahan terbuka biasa, dan pada proyek ini ia diperlakukan sebagai label pendukung, bukan bukti deforestasi.
- Label cuaca selalu tepat satu pada tiap citra sesudah pembersihan, dan rata-rata citra memuat 2,87 label.

# BAB V DATA PREPARATION

## 5.1 Data Cleaning

Seluruh citra dan label diperiksa satu per satu sebelum data dipakai. Pemeriksaan citra dilakukan dengan membuka dan mendekode setiap berkas JPG untuk mendeteksi berkas yang rusak, sedangkan pemeriksaan label meliputi kesesuaian nama berkas pada berkas label dengan berkas di disk, ada tidaknya duplikasi nama berkas, dan aturan label cuaca. Pembersihan data mengikuti lima kebijakan tetap berikut ini.

1. Citra rusak atau berkasnya tidak ada di disk, baris dibuang.
2. Citra berlabel cloudy yang membawa label lain, label selain cuaca dihapus mengikuti aturan resmi dataset dan baris dipertahankan.
3. Citra dengan lebih dari satu label cuaca, baris dibuang dan dicatat terpisah.
4. Citra tanpa label cuaca, baris dibuang dan dicatat terpisah.
5. Nama berkas duplikat, kemunculan pertama disimpan.

Hasil penerapan kebijakan tersebut berdampak sangat kecil, karena data bawaan kompetisi ternyata sudah rapi. Tidak ditemukan citra rusak, nama berkas duplikat, ketidaksesuaian antara berkas label dan berkas di disk, citra cloudy yang membawa label lain, maupun citra dengan label cuaca ganda. Satu-satunya temuan adalah train_24448 yang tidak memiliki label cuaca sama sekali, sehingga barisnya dibuang sesuai kebijakan keempat. Baris tersebut membawa label water, sehingga jumlah label water turun dari 7.411 menjadi 7.410, dan perubahan itu adalah satu-satunya perbedaan distribusi label sebelum dan sesudah pembersihan. Rincian hasil pembersihan per kategori disajikan pada Tabel 5.1 berikut.

Tabel 5.1 Hasil pembersihan data per kategori

| Kategori | Jumlah |
| --- | --- |
| Baris awal | 40.479 |
| Duplikat nama berkas dibuang | 0 |
| Berkas pada berkas label tidak ada di disk | 0 |
| Berkas di disk tidak ada pada berkas label | 0 |
| Citra rusak | 0 |
| Citra cloudy dengan label lain yang dihapus | 0 |
| Baris dibuang karena label cuaca ganda | 0 |
| Baris dibuang karena tanpa label cuaca | 1 |
| Total data bersih | 40.478 |

## 5.2 Feature Engineering

Untuk dua model pertama, tiap citra diubah menjadi 9 angka fitur warna dan tekstur: rata-rata kanal merah, hijau, dan biru; simpangan baku ketiga kanal; kecerahan; kontras; dan rasio hijau. Fitur ini dipilih karena tutupan lahan pada citra satelit pertama-tama berbeda pada warna dan kekasaran teksturnya, dan 9 angka ini cukup ringan untuk dilatih berulang kali pada puluhan ribu citra. Keterbatasannya disadari sejak awal: pola halus seperti bekas bakar dan celah tebangan menyusut hilang pada ringkasan ini, dan keterbatasan itulah yang nanti dijawab model deep learning yang membaca piksel langsung.

## 5.3 Transformasi Data

Label pada berkas mentah berbentuk rangkaian kata yang dipisah spasi, dan diubah menjadi vektor biner 17 dimensi (multi-hot) sesuai urutan label tetap proyek. Untuk Logistic Regression, fitur dinormalisasi dengan StandardScaler yang di-fit hanya pada data latih, lalu dipakai mengubah data validasi dan uji, supaya tidak ada informasi dari luar data latih yang bocor ke pelatihan. Random Forest memakai fitur apa adanya karena model pohon tidak membutuhkan penskalaan. Transformasi citra untuk model deep learning (pengubahan ukuran ke 224 x 224, normalisasi ImageNet, dan augmentasi) dirinci pada subbab 6.3.3.

## 5.4 Splitting Data

Data bersih dibagi menjadi tiga bagian, yaitu data latih, data validasi, dan data uji, dengan perbandingan 70 persen, 15 persen, dan 15 persen. Pembagian memakai stratifikasi iteratif multi-label dua tahap yang disertai penyeimbangan tukar, agar proporsi setiap label pada tiap bagian sedekat mungkin dengan proporsi keseluruhan. Angka acuan atau seed yang dipakai adalah 42, agar pembagian dapat diulang dengan hasil yang sama. Deviasi proporsi label maksimum antara tiap bagian dan keseluruhan data hanya 0,0014, sehingga pembagian dinilai setia pada distribusi asli. Ketiga bagian sudah diverifikasi saling lepas, artinya tidak ada nama citra yang muncul pada dua bagian, dan gabungan ketiganya sama persis dengan data bersih. Ukuran ketiga bagian disajikan pada Tabel 5.2 berikut.

Tabel 5.2 Ukuran pembagian data latih, validasi, dan uji

| Bagian | Jumlah citra | Persen |
| --- | --- | --- |
| Latih | 28.335 | 70,00 |
| Validasi | 6.071 | 15,00 |
| Uji | 6.072 | 15,00 |

## 5.5 Data Balancing

Penyeimbangan tidak dilakukan dengan menambah atau mengurangi citra, karena menggandakan citra langka berisiko membuat model menghafal contoh yang sama. Ketimpangan ditangani pada sisi model dan metrik: pembobotan kelas pada kedua model machine learning, metrik F2 yang menekankan recall, dan penyetelan threshold per label yang disiapkan untuk model deep learning. Bila penyeimbangan data suatu saat dilakukan, ia hanya boleh diterapkan pada data latih.

## 5.6 Ringkasan Apa, Mengapa, Bagaimana

Tabel 5.3 Ringkasan langkah persiapan data

| Langkah | Apa | Mengapa | Bagaimana |
| --- | --- | --- | --- |
| Pembersihan | Membuang baris yang melanggar aturan label | Aturan label cuaca adalah bagian dari definisi data | Aturan tertulis dijalankan oleh skrip dan dicatat pada log pembersihan |
| Rekayasa fitur | Mengubah citra menjadi 9 fitur warna dan tekstur | Dua model pertama membutuhkan masukan angka yang ringkas | Statistik kanal dan tekstur dihitung dari piksel tiap citra |
| Transformasi | Multi-hot untuk label, penskalaan untuk model linear | Format label mentah tidak bisa dipakai model, dan skala fitur mengganggu model linear | Vektor biner 17 dimensi; scaler di-fit hanya pada data latih |
| Pembagian | Latih, validasi, dan uji 70/15/15 | Perlu data terpisah untuk penyetelan dan untuk penilaian akhir yang jujur | Stratifikasi iteratif multi-label dengan seed 42 |
| Penyeimbangan | Tanpa penambahan citra | Menghindari hafalan dari penggandaan contoh langka | Pembobotan kelas dan metrik F2 pada sisi model |

# BAB VI MODEL DESIGN

Semua skor pada bab ini dihitung pada data validasi (6.071 citra) dengan threshold 0,5, kecuali dinyatakan lain. Data uji tidak dipakai pada satu pun pekerjaan di bab ini.

## 6.1 Model Baseline: Logistic Regression

**Yang dikerjakan.** Model pertama adalah Logistic Regression dengan pola one-vs-rest, yaitu 17 pengklasifikasi biner yang masing-masing menjawab ada atau tidaknya satu label dari kombinasi linear 9 fitur, diubah menjadi peluang dengan fungsi sigmoid. Model ini dipilih sebagai baseline karena ia model terlatih paling sederhana yang wajar, cepat dilatih, dan perilakunya mudah dijelaskan dari koefisiennya. Hypothesis space-nya adalah semua fungsi sigmoid dari kombinasi linear fitur, sehingga batas keputusannya selalu lurus; inductive bias-nya adalah asumsi hubungan yang linear dan monoton antara fitur dan peluang label, yang membuatnya stabil tetapi berisiko underfitting pada pola melengkung. Pelatihan memakai hyperparameter C = 1,0, class_weight balanced, solver lbfgs, dan max_iter 1000, dengan fitur yang sudah diskalakan. Waktu latih tercatat 12,05 detik.

**Hasilnya.** Skor F2 micro 0,6954 (F2 macro 0,4539, recall micro 0,8213). Pola per labelnya khas model yang berani menebak: recall label langka penyebab deforestasi tinggi (conventional_mine 0,9333, artisinal_mine 0,9020, selective_logging 0,7255, slash_burn 0,7188, blow_down 0,7143), tetapi F2 label yang sama sangat rendah (blow_down 0,0206, slash_burn 0,0591, selective_logging 0,0706, conventional_mine 0,0860), artinya banyak tebakan positifnya meleset dan precision jeblok. Label umum dikerjakan dengan baik (clear 0,9094, primary 0,9027). Angka 0,6954 ini menjadi tolok ukur awal proyek: model berikutnya harus melampauinya agar dapat disebut lebih baik.

## 6.2 Model Advanced: Random Forest

**Yang dikerjakan.** Model kedua adalah Random Forest dengan pola one-vs-rest yang sama. Tiap pohon dilatih pada sampel bootstrap data latih dan pada tiap pemisahan hanya mempertimbangkan sebagian fitur, lalu keputusan diambil dari rata-rata peluang seluruh pohon. Model ini dipilih karena mampu menangkap hubungan non-linear dan interaksi antar fitur yang tidak bisa diwakili garis lurus baseline, misalnya label tambang yang berkaitan dengan gabungan kecerahan tinggi dan rasio hijau rendah sekaligus. Parameter awalnya: 200 pohon per label (total 3.400 pohon), kedalaman bebas, min_samples_leaf 1, dan class_weight balanced_subsample. Waktu latih tercatat 406,52 detik.

**Hasilnya.** Skor F2 micro naik menjadi 0,7758, lebih tinggi 0,0804 dari baseline (F2 macro 0,3560, recall micro 0,7544). Pada label umum model ini sangat kuat (primary 0,9841, clear 0,9490). Kelemahannya tajam dan menjadi temuan utama tahap ini: pada threshold 0,5 ada lima label yang skor F2-nya 0 karena tidak pernah terprediksi sama sekali, yaitu blooming, blow_down, conventional_mine, selective_logging, dan slash_burn. Sebabnya, peluang dari hutan adalah rata-rata suara pohon, dan untuk kelas yang sangat langka rata-rata itu hampir tidak pernah melewati 0,5. Recall artisinal_mine juga anjlok menjadi 0,2941, dan cultivation (0,1320) serta habitation (0,1317) lemah. Jadi model advanced lebih baik secara keseluruhan, tetapi justru kalah dari baseline pada label langka yang paling penting bagi proyek ini.

Perbandingan lengkap per label pada data validasi, sebelum tuning:

Tabel 6.1 Perbandingan baseline dan advanced per label (data validasi)

| Label | Jumlah positif | F2 baseline | Recall baseline | F2 advanced | Recall advanced |
| --- | --- | --- | --- | --- | --- |
| agriculture | 1.847 | 0,7134 | 0,7282 | 0,7194 | 0,7125 |
| artisinal_mine | 51 | 0,2659 | 0,9020 | 0,3319 | 0,2941 |
| bare_ground | 130 | 0,2703 | 0,7615 | 0,0379 | 0,0308 |
| blooming | 50 | 0,0787 | 0,8200 | 0,0000 | 0,0000 |
| blow_down | 14 | 0,0206 | 0,7143 | 0,0000 | 0,0000 |
| clear | 4.264 | 0,9094 | 0,9057 | 0,9490 | 0,9573 |
| cloudy | 314 | 0,7451 | 0,9459 | 0,6974 | 0,6752 |
| conventional_mine | 15 | 0,0860 | 0,9333 | 0,0000 | 0,0000 |
| cultivation | 672 | 0,4743 | 0,6280 | 0,1320 | 0,1116 |
| habitation | 549 | 0,5591 | 0,7741 | 0,1317 | 0,1111 |
| haze | 404 | 0,6447 | 0,8713 | 0,5591 | 0,5272 |
| partly_cloudy | 1.089 | 0,7162 | 0,7282 | 0,7224 | 0,6979 |
| primary | 5.618 | 0,9027 | 0,8838 | 0,9841 | 0,9877 |
| road | 1.211 | 0,6847 | 0,7547 | 0,5080 | 0,4831 |
| selective_logging | 51 | 0,0706 | 0,7255 | 0,0000 | 0,0000 |
| slash_burn | 32 | 0,0591 | 0,7188 | 0,0000 | 0,0000 |
| water | 1.111 | 0,5159 | 0,5968 | 0,2789 | 0,2439 |

### 6.2.4 Tuning Hyperparameter

**Yang dikerjakan.** Kedua model dicari parameter terbaiknya dengan cross-validation 3 lipatan (KFold acak, seed 42) yang hanya berjalan pada data latih, dengan skor tujuan F2 micro multi-label. Untuk Logistic Regression dipakai Grid Search atas 10 kombinasi: C pada 0,1; 0,5; 1; 5; 20 dan class_weight pada balanced atau tanpa pembobotan, dengan scaler di dalam Pipeline supaya tidak ada kebocoran antar lipatan. Untuk Random Forest dipakai pencarian acak 8 kandidat atas kedalaman maksimal, min_samples_leaf, max_features, dan class_weight; tahap pencarian memakai 40 pohon per label supaya waktu tetap wajar, lalu parameter terbaik dilatih ulang dengan 200 pohon. Skor sebelum dan sesudah tuning dibandingkan pada data validasi yang sama. Seluruh tuning berjalan sekitar 29,7 menit.

**Hasilnya.**

Tabel 6.2 Hasil tuning kedua model (data validasi)

| Model | F2 micro awal | F2 micro sesudah tuning | F2 macro awal | F2 macro sesudah tuning | Recall micro awal | Recall micro sesudah tuning |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0,6954 | 0,7158 | 0,4539 | 0,2762 | 0,8213 | 0,6867 |
| Random Forest | 0,7758 | 0,8160 | 0,3560 | 0,4933 | 0,7544 | 0,8316 |

Parameter terbaik Logistic Regression adalah C = 20 dengan class_weight tanpa pembobotan (skor cross-validation 0,7117). Skor F2 micro-nya naik, tetapi ada harga yang dicatat apa adanya: F2 macro turun dari 0,4539 menjadi 0,2762 dan recall micro turun, karena tanpa pembobotan kelas model lebih mengutamakan label umum dan makin jarang menebak label langka. Untuk tujuan proyek yang menekankan label langka, parameter awal yang seimbang sebenarnya lebih setia, jadi hasil tuning baseline ini dibaca sebagai perbaikan skor keseluruhan dengan pengorbanan di label langka.

Parameter terbaik Random Forest adalah kedalaman maksimal 30, min_samples_leaf 2, max_features log2, dan class_weight balanced (skor cross-validation 0,8135). Berbeda dengan baseline, di sini semua ukuran membaik bersamaan: F2 micro naik 0,0402, F2 macro naik dari 0,3560 menjadi 0,4933, dan recall micro naik menjadi 0,8316.

### 6.2.5 Kontrol Overfitting

Overfitting diperiksa dengan membandingkan skor data latih dan data validasi. Sebelum tuning, Random Forest menghafal data latih (skor latih 1,0000 berbanding validasi 0,7758, selisih 0,2242), sesuai sifat parameter awalnya yang kedalamannya bebas dan daunnya boleh berisi satu contoh. Sesudah tuning, skor latihnya 0,9760 dan validasi 0,8160, selisih menyempit menjadi 0,1600: pembatasan kedalaman dan syarat daun minimal membuat model kurang menghafal, dan skor validasinya justru naik, jadi tuning pada model ini berperan ganda. Logistic Regression sebaliknya tidak menunjukkan overfitting sama sekali (selisih hanya 0,0009 sebelum tuning dan minus 0,0039 sesudahnya); masalah model linear ini adalah underfitting, bukan menghafal.

### 6.3 Model Deep Learning: ResNet50

#### 6.3.1 Pilihan Model

Model ketiga adalah ResNet50 dengan transfer learning, diimplementasikan dengan PyTorch. Alasannya tiga. Pertama, data latih 28.335 citra tergolong kecil untuk melatih jaringan konvolusi dalam dari nol, apalagi dengan label yang sangat tidak seimbang, sehingga jaringan dari nol akan mudah overfit dan lama mencapai kualitas fitur yang sama. Kedua, fitur yang sudah dipelajari ResNet50 dari ImageNet (1,28 juta citra, 1.000 kelas) relevan untuk citra satelit: detektor tepi, tekstur, pola warna, dan bentuk bertingkatnya sejenis dengan pola tajuk pohon, petak lahan, garis jalan, dan permukaan air. Ketiga, koneksi residu membuat jaringan 50 lapis tetap dapat dilatih tanpa gradien menghilang. Alasan tambahannya adalah keterbatasan dua model sebelumnya: keduanya hanya menerima 9 angka ringkasan, sehingga pola halus hilang sebelum model bekerja, sedangkan model ini membaca piksel citra secara langsung.

#### 6.3.2 Arsitektur

Arsitekturnya tersusun dari backbone ResNet50 berbobot awal ImageNet (IMAGENET1K_V2) tanpa kepala klasifikasi aslinya, yang pada tahap awal seluruhnya dibekukan dan hanya berfungsi sebagai pengekstrak fitur tetap; Global Average Pooling yang merata-ratakan peta fitur terakhir menjadi vektor 2.048 dimensi; Dropout 0,3 sebagai regularisasi; dan lapisan Linear 17 unit, satu untuk tiap label, dengan sigmoid yang digabungkan di dalam fungsi loss BCEWithLogitsLoss. Inductive bias jaringan konvolusi yang dimanfaatkan adalah lokalitas pola, hierarki fitur dari tepi sampai susunan abstrak, invariansi terhadap pergeseran posisi, dan pembagian bobot antar posisi. Jumlah parameter terverifikasi dari model yang dibangun: total 23.542.865, dan yang dilatih pada tahap awal hanya kepala klasifikasi sebesar 34.833 parameter.

#### 6.3.3 Preprocessing Deep Learning

Citra diubah ukurannya dari 256 x 256 menjadi 224 x 224 piksel sesuai ukuran standar masukan ResNet50, lalu dinormalisasi dengan rata-rata dan simpangan baku ImageNet (rata-rata 0,485; 0,456; 0,406 dan simpangan baku 0,229; 0,224; 0,225), karena backbone pretrained mengharapkan masukan dengan statistik yang sama seperti saat ia dilatih. Augmentasi hanya diterapkan pada data latih: flip horizontal, flip vertikal (aman karena citra satelit tidak mempunyai arah atas yang baku), rotasi sampai 15 derajat, dan jitter warna ringan. Data validasi dan uji hanya diubah ukuran dan dinormalisasi, tanpa augmentasi.

#### 6.3.5 Training Awal (Sanity Check)

Sebelum pelatihan penuh, model dijalankan sebagai training awal di Google Colab dengan GPU Tesla T4 untuk memastikan seluruh pipa berjalan: data terbaca, model terbangun, dan loss bergerak turun. Pada subset 512 citra latih, 1 epoch, batch 32 (16 batch, sekitar 7 detik), loss turun dari 0,7013 pada batch pertama menjadi 0,2757 pada batch terakhir, tanpa kesalahan. Pemeriksaan ini dinyatakan lolos; pelatihan penuhnya adalah pekerjaan tahap berikutnya.

#### 6.3.6 Pelatihan Penuh dan Penyetelan Threshold

Pelatihan penuh dijalankan di Google Colab (Tesla T4) pada 7 Desember 2026, memakai data latih dan validasi saja. Jalannya dibagi tiga langkah. Pertama, fitur dari backbone yang dibekukan diekstrak sekali untuk seluruh citra (132,4 detik), lalu kepala klasifikasi dilatih di atas fitur itu selama 20 epoch. Kedua, kepala terbaik dipasang kembali ke model utuh dan blok terakhir backbone (layer4) dibuka untuk fine-tuning 3 epoch dengan laju belajar lebih kecil. Ketiga, threshold tiap label dicari satu per satu pada data validasi, dari 0,05 sampai 0,95, dan dipilih yang memberi F2 tertinggi untuk label itu. Threshold hasil pencarian ini dibekukan dan tidak diubah lagi sesudahnya.

Skornya naik di tiap langkah. Kepala di atas fitur beku mencapai F2 micro validasi terbaik 0,8539 pada epoch 16, sesudah itu bergerak datar di sekitar 0,85. Fine-tuning layer4 menaikkannya menjadi 0,8782. Penyetelan threshold memberi lompatan terakhir ke 0,9064 (F2 macro 0,6742). Angka itu sudah melewati target proyek 0,87, walaupun penetapan resminya tetap menunggu evaluasi pada data uji, karena threshold dicari dan dinilai pada data validasi yang sama. Skor tahap ketiga ini dibaca sebagai arah, bukan nilai akhir.

Yang paling terasa berubah adalah label inti. Artisinal_mine, yang pada Random Forest awal hampir tidak pernah terprediksi, di sini mendapat F2 0,9057 dengan recall 0,9412. Conventional_mine mencapai 0,6000, selective_logging 0,4299, dan slash_burn 0,2632 dengan recall 0,4688, dari hanya 32 contoh positif di validasi. Threshold slash_burn turun sampai 0,05, paling rendah di antara semua label, karena pada label ini kami memang lebih memilih model yang berani menebak daripada melewatkan bekas bakar yang sebenarnya ada. Satu label tetap gagal total, yaitu blow_down dengan F2 0. Label itu hanya punya 14 contoh positif di validasi dan pola visualnya paling sulit dipisahkan dari tutupan lahan di sekitarnya. Model terbaik beserta threshold beku dan peluang validasinya tersimpan, siap dipakai pada evaluasi akhir dan demo.

### 6.4 Evaluasi Akhir pada Data Uji

Data uji akhirnya dibuka pada 9 Desember 2026, satu kali, sesudah semua keputusan pemodelan selesai. Aturannya sama untuk ketiga model: yang dinilai adalah model hasil pekerjaan sebelumnya apa adanya, tanpa penyetelan baru. Dua model machine learning memakai threshold tetap 0,5, sedangkan ResNet50 memakai threshold per label yang dibekukan di Tahap 4.

Hasilnya, F2 micro pada 6.072 citra uji:

Tabel 6.3 Hasil akhir ketiga model pada data uji

| Model | F2 micro |
| --- | --- |
| Logistic Regression sesudah tuning | 0,7134 |
| Random Forest sesudah tuning | 0,8207 |
| ResNet50 dengan threshold beku | 0,9044 |

Dua model machine learning hasilnya dekat sekali dengan angka validasinya masing-masing, 0,7158 dan 0,8160, jadi tidak ada penurunan yang mengagetkan. ResNet50 mendapat 0,9044 dan melewati target proyek 0,87 pada penilaian resminya. Sebagai pembanding, dengan threshold seragam 0,5 skornya 0,8764, jadi sebagian keunggulan itu memang datang dari penyetelan threshold di Tahap 4, dan sebagian lagi dari modelnya sendiri yang sudah di atas dua model lain bahkan sebelum threshold disetel.

Rincian per labelnya sejalan dengan yang terlihat di validasi. Label inti terbagi dua: artisinal_mine 0,7854 dan conventional_mine 0,6944 cukup tertangkap, sedangkan selective_logging 0,3571 dan slash_burn 0,2465 tetap lemah. blow_down sekali lagi nol, dari 15 contoh positif tidak ada yang terdeteksi. Kelemahan itu bukan kejutan dari data uji, melainkan pola yang sama yang sudah muncul sejak validasi dan memang belum terpecahkan sampai akhir. Rincian lengkapnya ada pada notebook 06 dan berkas results/hasil_evaluasi_akhir_ml.json serta results/hasil_evaluasi_akhir_dl.json.

# BAB VII PENUTUP

## 7.1 Kesimpulan

Keempat rumusan masalah pada Bab 1 terjawab sebagai berikut.

1. Klasifikasi 17 label multi-label pada satu citra satelit hutan tropis dapat dilakukan secara otomatis. Ketiga model yang dibangun pada data yang sama semuanya bekerja, dan yang terbaik adalah ResNet50 dengan F2 micro 0,9044 pada data uji.
2. Label langka penyebab deforestasi dapat ditangani, tetapi tidak semuanya terpecahkan. Metrik F2 yang menekankan recall, pembobotan kelas, dan penyetelan threshold per label menaikkan recall label inti secara nyata dibanding baseline: artisinal_mine mencapai F2 0,7854 pada data uji (dari 0,2659 pada validasi baseline) dan conventional_mine 0,6944 (dari 0,0860). Namun selective_logging (0,3571) dan slash_burn (0,2465) tetap lemah, dan blow_down sama sekali tidak terdeteksi pada data uji.
3. Kenaikan F2-score dari machine learning klasik ke CNN transfer learning besar dan terukur: baseline Logistic Regression 0,7134, Random Forest 0,8207, dan ResNet50 0,9044 pada data uji yang sama. Selisih dari baseline ke deep learning adalah 0,1910.
4. Penyetelan threshold per label mengubah keseimbangan recall dan precision secara nyata. Pada ResNet50, threshold seragam 0,5 memberi F2 micro 0,8764 pada data uji, sedangkan threshold per label yang dibekukan dari validasi menaikkannya menjadi 0,9044. Harga yang dibayar adalah threshold yang sangat rendah pada label langka (misalnya slash_burn 0,05), yang artinya model sengaja dibuat lebih berani menebak agar bekas deforestasi tidak terlewat.

Target proyek tercapai: model deep learning melewati F2 minimal 0,87 pada data uji dengan nilai 0,9044. Data bersih berjumlah 40.478 citra, terbagi menjadi data latih 28.335, validasi 6.071, dan uji 6.072 dengan proporsi label yang terjaga.

## 7.2 Keterbatasan dan Pertimbangan Etika

Tabel 7.1 Risiko dan penanganan

| Risiko | Catatan dan penanganan |
| --- | --- |
| Label sangat timpang | Label primary muncul pada lebih dari 90 persen citra, sedangkan beberapa label langka kurang dari 1 persen. Ditangani dengan metrik F2, pembobotan kelas dan loss, dan penyetelan threshold per label |
| Bias geografis data | Data latih hanya dari hutan Amazon di Brasil, sehingga model belum tentu bekerja sebaik itu pada hutan Indonesia, misalnya Kalimantan dan Papua. Keterbatasan ini ditulis apa adanya sebagai batas penelitian, bukan disembunyikan |
| Privasi | Citra satelit beresolusi 3,7 m tidak memuat data pribadi, jadi risiko privasi kecil |
| Kebisingan label | Label dibuat manusia melalui CrowdFlower, jadi masih mungkin ada label yang keliru. Label juga dibaca dari satu citra bertanggal, sehingga yang terbaca adalah keadaan dan jejak yang terlihat pada tanggal itu, bukan perubahan hutan dari waktu ke waktu; penentuan deforestasi sebagai perubahan tetap memerlukan citra pembanding atau data temporal |

## 7.3 Saran

1. Label blow_down memerlukan penanganan khusus, karena tidak satu pun dari ketiga model berhasil mendeteksinya; pengumpulan contoh tambahan atau pendekatan yang memanfaatkan konteks spasial yang lebih luas layak dicoba.
2. Sebelum dipakai pada hutan Indonesia, model perlu diuji pada citra hutan Kalimantan atau Papua, karena seluruh data latih berasal dari Amazon.
3. Penentuan deforestasi sebagai perubahan sebaiknya memakai citra pembanding dari waktu yang berbeda, bukan satu citra bertanggal saja.
4. Kelengkapan reproduksi perlu ditutup: berkas hasil tuning dan skrip tuning model sebaiknya ditambahkan ke repository agar seluruh notebook dapat dijalankan ulang dari repository.

# DAFTAR PUSTAKA

Ji, J., Jing, W., Chen, G., Lin, J., & Song, H. (2020). Multi-label remote sensing image classification with latent semantic dependencies. *Remote Sensing*, *12*(7), 1110. https://doi.org/10.3390/rs12071110

Hansen, M. C., Potapov, P. V., Moore, R., Hancher, M., Turubanova, S. A., Tyukavina, A., Thau, D., Stehman, S. V., Goetz, S. J., Loveland, T. R., Kommareddy, A., Egorov, A., Chini, L., Justice, C. O., & Townshend, J. R. G. (2013). High-resolution global maps of 21st-century forest cover change. *Science*, *342*(6160), 850-853. https://doi.org/10.1126/science.1244693

# LAMPIRAN

Tautan repository proyek: https://github.com/Riyanzakaria/deteksi-deforestasi-sdg15

Tautan dataset pada Kaggle: https://www.kaggle.com/c/planet-understanding-the-amazon-from-space
