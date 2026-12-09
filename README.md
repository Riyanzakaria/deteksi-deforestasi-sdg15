# Deteksi Aktivitas Deforestasi Hutan Tropis melalui Klasifikasi Multi-Label Citra Satelit Berbasis Deep Learning

Repository proyek Learning Problem mata kuliah Praktisi Data Science. Proyek ini membangun model pembelajaran mesin yang membaca citra satelit hutan tropis Amazon dan menebak 17 label sekaligus pada setiap citra, termasuk aktivitas manusia penyebab deforestasi seperti tebang bakar, penebangan selektif, dan pertambangan, supaya area bermasalah bisa lebih cepat ditemukan dan diperiksa di lapangan.

Susunan README ini mengikuti susunan bab laporan proyek, dari Bab 1 sampai pekerjaan terakhir yang sudah selesai di Bab 6, supaya isi repository mudah diikuti mengikuti alur laporannya.

| Keterangan | Isi |
| --- | --- |
| Kelompok | Kelompok 10 |
| Anggota | Riyan Zakaria Zulkarnain (244311058) dan Andrian Maulana (244311036) |
| Kelas | 5B |
| Program studi | Teknologi Rekayasa Perangkat Lunak |
| Kampus | Politeknik Negeri Madiun |
| Jenis tugas | Klasifikasi multi-label citra satelit (supervised learning) |
| Metrik utama | F2-score (beta = 2), menekankan recall |
| Target | F2 minimal 0,87 pada data uji |

<a id="isi"></a>
**Isi:** [Bab 1 Pendahuluan](#bab-1-pendahuluan) · [Bab 2 Tinjauan Pustaka dan SDG](#bab-2-tinjauan-pustaka-dan-keterkaitan-sdg) · [Bab 3 Metode](#bab-3-metode) · [Bab 4 Data Understanding](#bab-4-data-understanding) · [Bab 5 Data Preparation](#bab-5-data-preparation) · [Bab 6 Model Design](#bab-6-model-design) · [Demo Model](#demo-model) · [Kemajuan Proyek](#kemajuan-proyek) · [Risiko dan Pertimbangan Etika](#risiko-dan-pertimbangan-etika) · [Struktur Repository](#struktur-repository) · [Menjalankan Ulang](#menjalankan-ulang) · [Referensi](#referensi)

<a id="bab-1-pendahuluan"></a>
## Bab 1 Pendahuluan

### 1.1 Latar Belakang

Hutan tropis terus menyusut, sedangkan pemantauannya masih banyak dikerjakan secara manual. Citra satelit tersedia dalam jumlah besar, tetapi memberi label tutupan lahan dan aktivitas manusia di dalamnya, seperti tebang bakar, penebangan selektif, dan pertambangan, lama bila dikerjakan orang satu per satu. Hansen dkk. (2013) mencatat 2,3 juta km² hutan hilang di seluruh dunia pada 2000 sampai 2012; pada periode yang sama deforestasi di Brasil menurun, tetapi kehilangan hutan di Indonesia dan beberapa negara tropis lain justru naik, sehingga cara otomatis membaca citra satelit layak dicoba untuk konteks Indonesia.

Proyek ini mencoba cara otomatis tersebut: satu citra diberi 17 label sekaligus karena satu wilayah bisa memuat banyak hal dalam waktu yang sama, misalnya hutan primer yang berawan sebagian dan dilalui jalan. Keberhasilan model diukur dengan F2-score yang memakai beta = 2, sehingga recall berbobot empat kali lipat dibanding precision; perhatian utama diberikan pada recall label penyebab deforestasi karena label-label itu tidak boleh terlewat. Hasil akhirnya adalah perbandingan tiga model dengan tingkat kerumitan berbeda pada data uji yang sama, supaya terlihat seberapa besar tambahan manfaat model yang lebih rumit untuk persoalan ini.

Kriteria pengajuan ide yang terpenuhi:

- Ide berasal dari mahasiswa dan tidak duplikat
- Selaras jelas dengan satu SDG dan targetnya
- Dapat dirumuskan sebagai masalah ML dengan target yang jelas
- Dataset tersedia, legal dan etis digunakan, dan cukup besar
- Layak untuk tiga model termasuk deep learning dalam 6 minggu

### 1.2 Rumusan Masalah

1. Bagaimana mengklasifikasikan 17 label tutupan lahan dan aktivitas manusia pada satu citra satelit hutan tropis secara otomatis?
2. Bagaimana menangani label langka penyebab deforestasi (di bawah 1 sampai 7 persen) agar recall-nya tidak tertutup label dominan?
3. Seberapa besar kenaikan F2-score dari machine learning klasik ke CNN transfer learning?
4. Bagaimana penyetelan threshold per label memengaruhi pertukaran recall dan precision?

### 1.3 Tujuan

1. Membangun dan membandingkan tiga model (baseline, advanced, deep learning) pada data yang sama.
2. Model deep learning mencapai F2-score minimal 0,87 pada data uji (hasil terbitan pada dataset ini berada di kisaran 0,89 sampai 0,93).
3. Recall label penyebab deforestasi naik dari baseline, terbukti dari perbandingan per label dan penyetelan threshold.
4. Tersedia analisis kesalahan dan catatan etika, termasuk batas generalisasi model dari Amazon ke hutan Indonesia.

<a id="bab-2-tinjauan-pustaka-dan-keterkaitan-sdg"></a>
## Bab 2 Tinjauan Pustaka dan Keterkaitan SDG

### 2.1 Studi Literatur

Ji dkk. (2020), pada dataset yang sama, memodelkan kaitan antarlabel memakai CNN dan RNN (DenseNet121-BC, attention, dan LSTM); pembobotan loss tiap label menaikkan F2-score, terutama untuk label langka. Hansen dkk. (2013) memetakan perubahan tutupan hutan dunia dari citra satelit beresolusi 30 m dan menunjukkan skala kehilangan hutan global pada 2000 sampai 2012. Dua temuan itu menjadi pijakan proyek ini: persoalannya nyata dan terukur, dan cara menanganinya sudah mempunyai contoh pada dataset yang sama.

### 2.2 Keterkaitan dengan SDG

| Aspek | Isi |
| --- | --- |
| SDG | SDG 15 (Life on Land) |
| Target | 15.2 |
| Bunyi target | Pengelolaan hutan secara lestari, penghentian deforestasi, dan pemulihan hutan yang terdegradasi |
| Relevansi proyek | Model yang mampu menandai citra berisi aktivitas perusak hutan membantu pemantauan kawasan hutan dalam skala besar, yang merupakan langkah awal pengelolaan dan perlindungan hutan pada target tersebut |

Pemantauan adalah pintu masuknya: sebelum hutan bisa dikelola dan dilindungi, perubahan di dalamnya harus terlihat lebih dulu. Di situlah proyek ini berkontribusi pada target 15.2, yaitu menyediakan cara membaca citra satelit kawasan hutan secara otomatis dan dalam jumlah besar, sehingga tanda-tanda deforestasi bisa ditemukan lebih awal.

<a id="bab-3-metode"></a>
## Bab 3 Metode

### 3.1 Gambaran Pendekatan

Sebanyak 40.479 citra latih JPG berukuran 256 x 256 piksel dibagi menjadi data latih, validasi, dan uji. Model baseline dan advanced bekerja dari fitur warna dan tekstur yang diekstrak dari citra. Model deep learning memakai ResNet50 pretrained ImageNet dengan kepala klasifikasi multi-label. Penilaian memakai F2-score keseluruhan dan per label serta analisis kesalahan pada label langka. Pelatihan model deep learning dijalankan di Google Colab dengan GPU Tesla T4.

### 3.2 Tabel Learning Problem

| Komponen | Isian |
| --- | --- |
| Target | 17 label multi-label pada tiap citra: 4 label kondisi atmosfer, 6 label tutupan lahan umum, dan 7 label langka terkait aktivitas penyebab deforestasi; keluaran model berupa vektor biner 17 dimensi |
| Objective | F2-score (beta = 2) setinggi mungkin pada data uji, dengan penekanan pada recall label penyebab deforestasi; target nilai minimal 0,87 dan recall label langka di atas hasil baseline |
| Data | Citra satelit Planet: Understanding the Amazon from Space (Kaggle, 2017): 40.479 citra latih berukuran 256 x 256 piksel dengan 17 label; jenis data citra; akses legal dengan bergabung ke kompetisi secara gratis |

Protokol evaluasi yang sudah dikunci:

| Aspek | Ketentuan |
| --- | --- |
| Metrik utama | F2-score micro pada data uji, sama untuk ketiga model |
| Metrik tambahan | F2 dan recall tiap label, dengan sorotan pada label penyebab deforestasi (slash_burn, selective_logging, artisinal_mine, conventional_mine) |
| Data penyetelan | Data validasi, tidak pernah memakai data uji |
| Target keberhasilan | F2 minimal 0,87 pada data uji |

Ketiga model sengaja dibandingkan secara berjenjang. Baseline yang sederhana menjadi patokan awal, model advanced menunjukkan seberapa jauh fitur buatan tangan bisa didorong, dan deep learning membaca citranya langsung tanpa fitur buatan. Semuanya diuji pada data uji yang sama dengan protokol yang sama, jadi selisih hasilnya berasal dari modelnya, bukan dari cara mengujinya. Rancangan ketiga model diringkas berikut ini, dan perancangannya dirinci pada Bab 6.

| Model | Masukan | Cara kerja | Threshold |
| --- | --- | --- | --- |
| Baseline: Logistic Regression | Fitur warna dan tekstur citra | Satu pengklasifikasi biner untuk tiap label | Tetap 0,5 |
| Advanced: Random Forest | Fitur warna dan tekstur yang sama | Hutan keputusan, 200 pohon untuk tiap label | Tetap 0,5 |
| Deep learning: ResNet50 | Citra asli yang diubah ukurannya ke 224 x 224 piksel | Transfer learning dari bobot ImageNet, backbone dibekukan pada tahap awal, sigmoid pada tiap label, loss binary cross-entropy | Disetel per label pada data validasi |

<a id="bab-4-data-understanding"></a>
## Bab 4 Data Understanding

### 4.1 Informasi Dataset

| Keterangan | Isi |
| --- | --- |
| Nama | Planet: Understanding the Amazon from Space |
| Sumber | Kompetisi Kaggle tahun 2017 |
| Tautan | https://www.kaggle.com/c/planet-understanding-the-amazon-from-space |
| Citra latih berlabel | 40.479 citra |
| Citra uji tanpa label | Sekitar 40.668 citra (tidak dipakai pada proyek ini) |
| Ukuran citra | 256 x 256 piksel, format JPG 3 kanal (tersedia juga format TIF 4 kanal) |
| Akses | Bergabung ke kompetisi di Kaggle (gratis) |
| Berkas yang dipakai | train-jpg.tar.7z (629.296.207 byte) dan train_v2.csv (40.479 baris label) |
| Rata-rata label | 2,87 label per citra (paling sedikit 1, paling banyak 9) |

Citra berasal dari satelit Planet yang memotret kawasan hutan Amazon pada 2016 sampai awal 2017, dengan resolusi sekitar 3,7 m per piksel. Label pada tiap citra dibaca oleh manusia dari keadaan yang terlihat pada satu citra bertanggal, jadi label menyatakan keadaan dan jejak yang terlihat pada tanggal pemotretan, bukan perubahan hutan dari waktu ke waktu. Konsekuensi dan cara proyek ini menyikapinya dibahas pada bagian Risiko dan Pertimbangan Etika.

### 4.2 Deskripsi Fitur

Fitur pada proyek ini adalah 17 label yang menjadi target prediksi, terbagi menjadi tiga kelompok:

| Kelompok label | Label |
| --- | --- |
| Kondisi atmosfer (tepat satu pada tiap citra) | clear, partly_cloudy, haze, cloudy |
| Tutupan lahan umum | primary, water, habitation, agriculture, cultivation, road |
| Label langka terkait aktivitas manusia | bare_ground, blooming, blow_down, slash_burn, selective_logging, artisinal_mine, conventional_mine |

| Statistik kunci | Nilai |
| --- | --- |
| Label terbanyak | primary, 37.513 citra (92,68 persen) |
| Label terjarang | blow_down, 98 citra (0,24 persen) |
| Ketimpangan | Sekitar 383 banding 1 antara label terbanyak dan terjarang |

Dataset ini kami pakai karena labelnya memang dirancang untuk membaca isi hutan dari citra satelit, dan persoalannya nyata: satu citra bisa berisi hutan primer, sungai, dan lahan garapan sekaligus, jadi tugasnya multi-label dan bukan klasifikasi satu label biasa. Tantangan utamanya juga terlihat sejak awal dari angka di atas, yaitu ketimpangan label yang ekstrem, dan tantangan itulah yang menentukan pilihan metrik serta rancangan model kami.

### 4.3 Analisis Kondisi Data

Seluruh 40.479 citra dibuka dan diperiksa satu per satu. Hasilnya: tidak ada citra rusak, tidak ada berkas yang hilang, dan tidak ada duplikat. Ditemukan 73 baris yang token labelnya tertulis dua kali pada berkas label mentah, sehingga penghitungan label memakai kehadiran label per citra, bukan jumlah token. Pemeriksaan aturan label cuaca menemukan satu baris tanpa label cuaca sama sekali, dan tidak ada baris dengan label cuaca lebih dari satu. Masalah terbesar data ini bukan kerusakan, melainkan ketimpangan label 383 banding 1 seperti pada subbab sebelumnya.

### 4.4 Eksplorasi Data dan Insight

Eksplorasi dikerjakan pada notebook 01 dan diringkas menjadi beberapa temuan yang memengaruhi pemodelan:

- Label cultivation muncul pada 11,1 persen seluruh citra, tetapi pada citra berlabel agriculture kemunculannya naik menjadi 27,4 persen. Kedua label ini memang berkaitan, yaitu garapan di dalam kawasan pertanian.
- Label water muncul pada 18,3 persen seluruh citra, tetapi pada citra berlabel artisinal_mine kemunculannya 88,2 persen. Tambang rakyat pada data ini hampir selalu berada di dekat air, sesuai cara kerjanya yang memakai air sungai.
- Dari 862 citra berlabel bare_ground, hanya 70 yang juga memuat label inti aktivitas manusia dan 206 yang memuat water; 627 sisanya tidak memuat keduanya. Jadi bare_ground sebagian besar adalah lahan terbuka biasa, dan pada proyek ini ia diperlakukan sebagai label pendukung, bukan bukti deforestasi.
- Label cuaca selalu tepat satu pada tiap citra sesudah pembersihan, dan rata-rata citra memuat 2,87 label.

<a id="bab-5-data-preparation"></a>
## Bab 5 Data Preparation

### 5.1 Data Cleaning

Pembersihan berjalan mengikuti aturan yang ditetapkan sebelum data disentuh: citra rusak atau hilang dibuang, baris duplikat menurut nama citra mempertahankan yang pertama, baris dengan label cloudy diturunkan menjadi hanya label cuaca, baris dengan lebih dari satu label cuaca dibuang, dan baris tanpa label cuaca dibuang. Hasil akhirnya, hanya 1 baris yang dibuang, yaitu train_24448 yang tidak mempunyai label cuaca, sehingga data bersih berjumlah 40.478 citra. Setiap tindakan pembersihan tercatat pada berkas cleaning_log.json.

### 5.2 Feature Engineering

Untuk dua model pertama, tiap citra diubah menjadi 9 angka fitur warna dan tekstur: rata-rata kanal merah, hijau, dan biru; simpangan baku ketiga kanal; kecerahan; kontras; dan rasio hijau. Fitur ini dipilih karena tutupan lahan pada citra satelit pertama-tama berbeda pada warna dan kekasaran teksturnya, dan 9 angka ini cukup ringan untuk dilatih berulang kali pada puluhan ribu citra. Keterbatasannya disadari sejak awal: pola halus seperti bekas bakar dan celah tebangan menyusut hilang pada ringkasan ini, dan keterbatasan itulah yang nanti dijawab model deep learning yang membaca piksel langsung.

### 5.3 Transformasi Data

Label pada berkas mentah berbentuk rangkaian kata yang dipisah spasi, dan diubah menjadi vektor biner 17 dimensi (multi-hot) sesuai urutan label tetap proyek. Untuk Logistic Regression, fitur dinormalisasi dengan StandardScaler yang di-fit hanya pada data latih, lalu dipakai mengubah data validasi dan uji, supaya tidak ada informasi dari luar data latih yang bocor ke pelatihan. Random Forest memakai fitur apa adanya karena model pohon tidak membutuhkan penskalaan. Transformasi citra untuk model deep learning (pengubahan ukuran ke 224 x 224, normalisasi ImageNet, dan augmentasi) dirinci pada subbab 6.3.3.

### 5.4 Splitting Data

Data bersih dibagi menjadi data latih 28.335 citra (70 persen), data validasi 6.071 citra (15 persen), dan data uji 6.072 citra (15 persen), dengan seed 42. Pembagian memakai stratifikasi iteratif untuk data multi-label, dilengkapi penyeimbangan dengan penukaran, dan hasilnya terverifikasi: proporsi tiap label pada ketiga bagian hampir sama (penyimpangan terbesar 0,0014) dan ketiganya saling lepas tanpa irisan. Data uji disimpan dan tidak pernah disentuh sampai evaluasi akhir.

### 5.5 Data Balancing

Penyeimbangan tidak dilakukan dengan menambah atau mengurangi citra, karena menggandakan citra langka berisiko membuat model menghafal contoh yang sama. Ketimpangan ditangani pada sisi model dan metrik: pembobotan kelas pada kedua model machine learning, metrik F2 yang menekankan recall, dan penyetelan threshold per label yang disiapkan untuk model deep learning. Bila penyeimbangan data suatu saat dilakukan, ia hanya boleh diterapkan pada data latih.

### 5.6 Ringkasan Apa, Mengapa, Bagaimana

| Langkah | Apa | Mengapa | Bagaimana |
| --- | --- | --- | --- |
| Pembersihan | Membuang baris yang melanggar aturan label | Aturan label cuaca adalah bagian dari definisi data | Aturan tertulis dijalankan oleh skrip dan dicatat pada log pembersihan |
| Rekayasa fitur | Mengubah citra menjadi 9 fitur warna dan tekstur | Dua model pertama membutuhkan masukan angka yang ringkas | Statistik kanal dan tekstur dihitung dari piksel tiap citra |
| Transformasi | Multi-hot untuk label, penskalaan untuk model linear | Format label mentah tidak bisa dipakai model, dan skala fitur mengganggu model linear | Vektor biner 17 dimensi; scaler di-fit hanya pada data latih |
| Pembagian | Latih, validasi, dan uji 70/15/15 | Perlu data terpisah untuk penyetelan dan untuk penilaian akhir yang jujur | Stratifikasi iteratif multi-label dengan seed 42 |
| Penyeimbangan | Tanpa penambahan citra | Menghindari hafalan dari penggandaan contoh langka | Pembobotan kelas dan metrik F2 pada sisi model |

<a id="bab-6-model-design"></a>
## Bab 6 Model Design

Semua skor pada bab ini dihitung pada data validasi (6.071 citra) dengan threshold 0,5, kecuali dinyatakan lain. Data uji tidak dipakai pada satu pun pekerjaan di bab ini.

### 6.1 Model Baseline: Logistic Regression

**Yang dikerjakan.** Model pertama adalah Logistic Regression dengan pola one-vs-rest, yaitu 17 pengklasifikasi biner yang masing-masing menjawab ada atau tidaknya satu label dari kombinasi linear 9 fitur, diubah menjadi peluang dengan fungsi sigmoid. Model ini dipilih sebagai baseline karena ia model terlatih paling sederhana yang wajar, cepat dilatih, dan perilakunya mudah dijelaskan dari koefisiennya. Hypothesis space-nya adalah semua fungsi sigmoid dari kombinasi linear fitur, sehingga batas keputusannya selalu lurus; inductive bias-nya adalah asumsi hubungan yang linear dan monoton antara fitur dan peluang label, yang membuatnya stabil tetapi berisiko underfitting pada pola melengkung. Pelatihan memakai hyperparameter C = 1,0, class_weight balanced, solver lbfgs, dan max_iter 1000, dengan fitur yang sudah diskalakan. Waktu latih tercatat 7,16 detik.

**Hasilnya.** Skor F2 micro 0,6954 (F2 macro 0,4539, recall micro 0,8213). Pola per labelnya khas model yang berani menebak: recall label langka penyebab deforestasi tinggi (conventional_mine 0,9333, artisinal_mine 0,9020, selective_logging 0,7255, slash_burn 0,7188, blow_down 0,7143), tetapi F2 label yang sama sangat rendah (blow_down 0,0206, slash_burn 0,0591, selective_logging 0,0706, conventional_mine 0,0860), artinya banyak tebakan positifnya meleset dan precision jeblok. Label umum dikerjakan dengan baik (clear 0,9094, primary 0,9027). Angka 0,6954 ini menjadi tolok ukur awal proyek: model berikutnya harus melampauinya agar dapat disebut lebih baik.

### 6.2 Model Advanced: Random Forest

**Yang dikerjakan.** Model kedua adalah Random Forest dengan pola one-vs-rest yang sama. Tiap pohon dilatih pada sampel bootstrap data latih dan pada tiap pemisahan hanya mempertimbangkan sebagian fitur, lalu keputusan diambil dari rata-rata peluang seluruh pohon. Model ini dipilih karena mampu menangkap hubungan non-linear dan interaksi antar fitur yang tidak bisa diwakili garis lurus baseline, misalnya label tambang yang berkaitan dengan gabungan kecerahan tinggi dan rasio hijau rendah sekaligus. Parameter awalnya: 200 pohon per label (total 3.400 pohon), kedalaman bebas, min_samples_leaf 1, dan class_weight balanced_subsample. Waktu latih tercatat 330,75 detik.

**Hasilnya.** Skor F2 micro naik menjadi 0,7758, lebih tinggi 0,0804 dari baseline (F2 macro 0,3560, recall micro 0,7544). Pada label umum model ini sangat kuat (primary 0,9841, clear 0,9490). Kelemahannya tajam dan menjadi temuan utama tahap ini: pada threshold 0,5 ada lima label yang skor F2-nya 0 karena tidak pernah terprediksi sama sekali, yaitu blooming, blow_down, conventional_mine, selective_logging, dan slash_burn. Sebabnya, peluang dari hutan adalah rata-rata suara pohon, dan untuk kelas yang sangat langka rata-rata itu hampir tidak pernah melewati 0,5. Recall artisinal_mine juga anjlok menjadi 0,2941, dan cultivation (0,1320) serta habitation (0,1317) lemah. Jadi model advanced lebih baik secara keseluruhan, tetapi justru kalah dari baseline pada label langka yang paling penting bagi proyek ini.

Perbandingan lengkap per label pada data validasi, sebelum tuning:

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

Sebelum pelatihan penuh, model dijalankan sebagai training awal di Google Colab dengan GPU Tesla T4 (PyTorch 2.14.1) untuk memastikan seluruh pipa berjalan: data terbaca, model terbangun, dan loss bergerak turun. Pada subset 512 citra latih, 1 epoch, batch 32 (16 batch, sekitar 7 detik), loss turun dari 0,7013 pada batch pertama menjadi 0,2757 pada batch terakhir, tanpa kesalahan. Pemeriksaan ini dinyatakan lolos; pelatihan penuhnya adalah pekerjaan tahap berikutnya.

#### 6.3.6 Pelatihan Penuh dan Penyetelan Threshold

Pelatihan penuh dijalankan di Google Colab (Tesla T4) pada 7 Desember 2026, memakai data latih dan validasi saja. Jalannya dibagi tiga langkah. Pertama, fitur dari backbone yang dibekukan diekstrak sekali untuk seluruh citra (132,4 detik), lalu kepala klasifikasi dilatih di atas fitur itu selama 20 epoch. Kedua, kepala terbaik dipasang kembali ke model utuh dan blok terakhir backbone (layer4) dibuka untuk fine-tuning 3 epoch dengan laju belajar lebih kecil. Ketiga, threshold tiap label dicari satu per satu pada data validasi, dari 0,05 sampai 0,95, dan dipilih yang memberi F2 tertinggi untuk label itu. Threshold hasil pencarian ini dibekukan dan tidak diubah lagi sesudahnya.

Skornya naik di tiap langkah. Kepala di atas fitur beku mencapai F2 micro validasi terbaik 0,8539 pada epoch 16, sesudah itu bergerak datar di sekitar 0,85. Fine-tuning layer4 menaikkannya menjadi 0,8782. Penyetelan threshold memberi lompatan terakhir ke 0,9064 (F2 macro 0,6742). Angka itu sudah melewati target proyek 0,87, walaupun penetapan resminya tetap menunggu evaluasi pada data uji, karena threshold dicari dan dinilai pada data validasi yang sama. Skor tahap ketiga ini kami baca sebagai arah, bukan nilai akhir.

Yang paling terasa berubah adalah label inti. Artisinal_mine, yang pada Random Forest awal hampir tidak pernah terprediksi, di sini mendapat F2 0,9057 dengan recall 0,9412. Conventional_mine mencapai 0,6000, selective_logging 0,4299, dan slash_burn 0,2632 dengan recall 0,4688, dari hanya 32 contoh positif di validasi. Threshold slash_burn turun sampai 0,05, paling rendah di antara semua label, karena pada label ini kami memang lebih memilih model yang berani menebak daripada melewatkan bekas bakar yang sebenarnya ada. Satu label tetap gagal total, yaitu blow_down dengan F2 0. Label itu hanya punya 14 contoh positif di validasi dan pola visualnya paling sulit dipisahkan dari tutupan lahan di sekitarnya. Model terbaik beserta threshold beku dan peluang validasinya tersimpan, siap dipakai pada evaluasi akhir dan demo.

<a id="64-evaluasi-akhir-pada-data-uji"></a>
### 6.4 Evaluasi Akhir pada Data Uji

Data uji akhirnya dibuka pada 9 Desember 2026, satu kali, sesudah semua keputusan pemodelan selesai. Aturannya sama untuk ketiga model: yang dinilai adalah model hasil pekerjaan sebelumnya apa adanya, tanpa penyetelan baru. Dua model machine learning memakai threshold tetap 0,5, sedangkan ResNet50 memakai threshold per label yang dibekukan di Tahap 4.

Hasilnya, F2 micro pada 6.072 citra uji:

| Model | F2 micro |
| --- | --- |
| Logistic Regression sesudah tuning | 0,7134 |
| Random Forest sesudah tuning | 0,8207 |
| ResNet50 dengan threshold beku | 0,9044 |

Dua model machine learning hasilnya dekat sekali dengan angka validasinya masing-masing, 0,7158 dan 0,8160, jadi tidak ada penurunan yang mengagetkan. ResNet50 mendapat 0,9044 dan melewati target proyek 0,87 pada penilaian resminya. Sebagai pembanding, dengan threshold seragam 0,5 skornya 0,8764, jadi sebagian keunggulan itu memang datang dari penyetelan threshold di Tahap 4, dan sebagian lagi dari modelnya sendiri yang sudah di atas dua model lain bahkan sebelum threshold disetel.

Rincian per labelnya sejalan dengan yang terlihat di validasi. Label inti terbagi dua: artisinal_mine 0,7854 dan conventional_mine 0,6944 cukup tertangkap, sedangkan selective_logging 0,3571 dan slash_burn 0,2465 tetap lemah. blow_down sekali lagi nol, dari 15 contoh positif tidak ada yang terdeteksi. Kelemahan itu bukan kejutan dari data uji, melainkan pola yang sama yang sudah muncul sejak validasi dan memang belum terpecahkan sampai akhir. Rincian lengkapnya ada pada notebook 06 dan berkas results/hasil_evaluasi_akhir_ml.json serta results/hasil_evaluasi_akhir_dl.json.

<a id="demo-model"></a>
## Demo Model

Model ResNet50 final dibungkus menjadi aplikasi demo berbasis Streamlit di folder `demo/`, supaya hasilnya bisa dicoba langsung tanpa membuka notebook. Satu citra dipilih atau diunggah, model membacanya, lalu halaman menampilkan label yang terdeteksi dalam bahasa Indonesia beserta keyakinannya dalam persen, seberapa kuat indikasi aktivitas manusianya, dan perbandingan dengan label sebenarnya bila citranya berasal dari dataset.

Sumber citra yang tersedia di dalam demo ada empat macam. Contoh dari data uji yang label sebenarnya diketahui, citra acak dari data uji, citra satelit Indonesia, dan unggahan citra sendiri. Untuk Indonesia, selain dua citra NASA berskala wilayah besar, demo ini juga memuat empat ubin Sentinel-2 di atas Kalimantan Tengah yang dipotong 256 x 256 piksel pada resolusi 10 meter per piksel, sebanding dengan ukuran citra latih Planet. Citra Indonesia tidak punya label sebenarnya, jadi hasil model di atasnya murni untuk mencoba dan tidak dinilai benar atau salahnya.

Aplikasi ini sudah diuji jalan di komputer lokal dengan model aslinya. Yang belum dikerjakan adalah menayangkannya ke Streamlit Community Cloud supaya bisa dibuka lewat tautan publik.

<a id="kemajuan-proyek"></a>
## Kemajuan Proyek

Ringkasan status seluruh pekerjaan, mengikuti urutan bab di atas:

| Pekerjaan | Status | Hasil atau keterangan |
| --- | --- | --- |
| Pengajuan ide dan proposal (Bab 1 sampai 3) | Selesai | Formulir pengajuan, Lampiran B, dan proposal terkumpul pada 6 November 2026. Repository ini dibuat dan terbuka untuk publik |
| Pengunduhan dataset | Selesai | Arsip citra dan berkas label terunduh utuh dan ukuran berkasnya terverifikasi sama dengan sumbernya |
| Data understanding (Bab 4) | Selesai | Kondisi data diperiksa seluruhnya dan eksplorasi menghasilkan temuan kaitan antar label yang memengaruhi pemodelan |
| Data preparation (Bab 5) | Selesai | Data bersih 40.478 citra, terbagi menjadi latih 28.335, validasi 6.071, dan uji 6.072 dengan proporsi label terjaga |
| Model baseline (Bab 6.1) | Selesai | Logistic Regression, F2 micro validasi 0,6954 |
| Model advanced (Bab 6.2) | Selesai | Random Forest, F2 micro validasi 0,7758 |
| Tuning hyperparameter (Bab 6.2.4 dan 6.2.5) | Selesai | Logistic Regression membaik ke 0,7158 dengan catatan trade-off pada label langka; Random Forest membaik ke 0,8160 dan overfitting-nya berkurang |
| Desain deep learning dan training awal (Bab 6.3) | Selesai | ResNet50 dirancang, parameter terverifikasi 23.542.865, dan training awal di Colab lolos dengan loss turun dari 0,7013 ke 0,2757 |
| Pelatihan penuh deep learning (Bab 6.3.6) | Selesai | ResNet50 dilatih penuh di Colab pada 7 Desember 2026. F2 micro validasi 0,8782 pada threshold 0,5 dan 0,9064 sesudah threshold per label disetel; rincian per tahap ada pada notebook 05 dan results/hasil_tahap4.json |
| Evaluasi akhir pada data uji (Bab 6.4) | Selesai | Ketiga model dibandingkan satu kali pada data uji 6.072 citra pada 9 Desember 2026. Logistic Regression 0,7134, Random Forest 0,8207, dan ResNet50 0,9044 dengan threshold beku, melewati target proyek 0,87 |
| Laporan akhir | Selesai | Laporan lengkap Bab 1 sampai Bab 7 dan daftar pustaka, selesai pada 9 Desember 2026 |
| Demo Streamlit | Selesai dibangun, belum ditayangkan | Aplikasi demo memakai model ResNet50 final dan sudah diuji lokal; penayangan ke Streamlit Community Cloud belum dikerjakan |
| Presentasi penutup | Berikutnya | Presentasi proyek akhir di Minggu 16 |

Posisi proyek saat ini: seluruh pemodelan, evaluasi, dan laporan akhir sudah tuntas, dan model terbaiknya jelas ResNet50. Demo Streamlit juga sudah jadi dan teruji di lokal. Yang tersisa tinggal menayangkan demo itu ke tautan publik dan presentasi penutup.

<a id="risiko-dan-pertimbangan-etika"></a>
## Risiko dan Pertimbangan Etika

Empat hal berikut kami sadari sejak pengajuan ide dan kami tulis terbuka, karena keempatnya memengaruhi cara hasil proyek ini harus dibaca.

| Risiko | Catatan dan penanganan |
| --- | --- |
| Label sangat timpang | Label primary muncul pada lebih dari 90 persen citra, sedangkan beberapa label langka kurang dari 1 persen. Ditangani dengan metrik F2, pembobotan kelas dan loss, dan penyetelan threshold per label |
| Bias geografis data | Data latih hanya dari hutan Amazon di Brasil, sehingga model belum tentu bekerja sebaik itu pada hutan Indonesia, misalnya Kalimantan dan Papua. Keterbatasan ini ditulis apa adanya sebagai batas penelitian, bukan disembunyikan |
| Privasi | Citra satelit beresolusi 3,7 m tidak memuat data pribadi, jadi risiko privasi kecil |
| Kebisingan label | Label dibuat manusia melalui CrowdFlower, jadi masih mungkin ada label yang keliru. Label juga dibaca dari satu citra bertanggal, sehingga yang terbaca adalah keadaan dan jejak yang terlihat pada tanggal itu, bukan perubahan hutan dari waktu ke waktu; penentuan deforestasi sebagai perubahan tetap memerlukan citra pembanding atau data temporal |

<a id="struktur-repository"></a>
## Struktur Repository

```
deteksi-deforestasi-sdg15/
├── README.md
├── data/
│   ├── raw/          # arsip dataset asli dari Kaggle (tidak diubah)
│   └── processed/    # data bersih, berkas pembagian, distribusi label, log pembersihan, fitur model machine learning
├── notebooks/
│   ├── 01_eda_dan_persiapan_data.ipynb   # eksplorasi data dan persiapan data
│   ├── 01_learning_problem_eda.ipynb     # eksplorasi data untuk pemahaman data (Bab 4)
│   ├── 02_data_preparation.ipynb         # persiapan data resmi (Bab 5)
│   ├── 03_model_design_baseline_ml.ipynb # desain dan pelatihan model baseline (Bab 6.1)
│   ├── 03_model_design_advanced_ml.ipynb # desain dan pelatihan model advanced (Bab 6.2)
│   ├── 04_tuning_baseline_ml.ipynb       # tuning hyperparameter model baseline (Bab 6.2.4)
│   ├── 04_tuning_advanced_ml.ipynb       # tuning model advanced dan kontrol overfitting (Bab 6.2.4 dan 6.2.5)
│   ├── 04_deep_learning_design.ipynb     # desain ResNet50 dan hasil training awal di Colab (Bab 6.3)
│   ├── 05_deep_learning_training.ipynb   # pelatihan penuh ResNet50 dan penyetelan threshold (Bab 6.3.6)
│   └── 06_evaluasi_akhir.ipynb           # evaluasi akhir ketiga model pada data uji (Bab 6.4)
├── scripts/
│   ├── persiapan_data.py                 # pipeline ekstrak, periksa, bersihkan, bagi data
│   ├── ekstrak_fitur.py                  # ekstraksi 9 fitur warna dan tekstur
│   ├── latih_model_ml.py                 # pelatihan model baseline dan advanced
│   ├── tuning_model_ml.py                # pencarian hyperparameter kedua model
│   └── evaluasi_akhir_ml.py              # evaluasi akhir dua model machine learning pada data uji
├── demo/
│   ├── app.py                            # aplikasi demo Streamlit untuk model ResNet50 final
│   ├── requirements.txt                  # kebutuhan paket aplikasi demo
│   ├── contoh/                           # citra contoh dari data uji beserta label sebenarnya
│   ├── contoh_acak/                      # kolam citra acak dari data uji
│   └── indonesia/                        # citra satelit Indonesia, termasuk ubin Sentinel-2 Kalimantan
└── results/
    ├── hasil_*.json                      # berkas hasil resmi tiap tahap pemodelan dan evaluasi
    └── LAPORAN-PERKEMBANGAN.md           # laporan perkembangan proyek
```

<a id="menjalankan-ulang"></a>
## Menjalankan Ulang

Seluruh pekerjaan bisa dicek dan dijalankan ulang dari folder proyek ini. Skripnya dibuat idempoten dengan seed terkunci, jadi hasil setiap larian sama.

```bash
python -m venv venv
venv\Scripts\activate        # Windows; di Linux/macOS: source venv/bin/activate
pip install pandas numpy Pillow scikit-learn py7zr jupyter
python scripts/persiapan_data.py
```

Keluaran skrip persiapan data: data bersih dan berkas pembagian di `data/processed/`, beserta `cleaning_log.json` yang mencatat setiap tindakan pembersihan. Sesudah itu, pemodelan machine learning dijalankan dengan `python scripts/ekstrak_fitur.py`, `python scripts/latih_model_ml.py`, dan `python scripts/tuning_model_ml.py`. Notebook pada folder `notebooks/` menyajikan tahapan yang sama secara visual sesuai urutan babnya. Notebook deep learning dijalankan di Google Colab dengan GPU, karena melatih jaringan konvolusi dengan CPU tidak realistis.

Aplikasi demo dijalankan dari folder proyek dengan perintah berikut. Berkas model `model_terbaik.pt` perlu ditaruh di dalam folder `demo/` terlebih dahulu, karena ukurannya sekitar 90 MB dan tidak disimpan di repository ini.

```bash
pip install -r demo/requirements.txt
streamlit run demo/app.py
```

<a id="referensi"></a>
## Referensi

Dua referensi berikut menjadi pijakan ilmiah proyek ini sejak pengajuan ide.

1. Ji, J., Jing, W., Chen, G., Lin, J., & Song, H. (2020). Multi-label remote sensing image classification with latent semantic dependencies. *Remote Sensing*, *12*(7), 1110. https://doi.org/10.3390/rs12071110 — memakai dataset yang sama (Planet) dengan DenseNet121-BC, attention, dan LSTM, serta loss berbobot untuk label langka.
2. Hansen, M. C., Potapov, P. V., Moore, R., Hancher, M., Turubanova, S. A., Tyukavina, A., Thau, D., Stehman, S. V., Goetz, S. J., Loveland, T. R., Kommareddy, A., Egorov, A., Chini, L., Justice, C. O., & Townshend, J. R. G. (2013). High-resolution global maps of 21st-century forest cover change. *Science*, *342*(6160), 850–853. https://doi.org/10.1126/science.1244693 — menunjukkan skala kehilangan hutan global dari citra satelit.
