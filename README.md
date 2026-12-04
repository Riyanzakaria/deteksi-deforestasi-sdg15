# Deteksi Aktivitas Deforestasi Hutan Tropis melalui Klasifikasi Multi-Label Citra Satelit Berbasis Deep Learning

Repository proyek Learning Problem mata kuliah Praktisi Data Science. Proyek ini membangun model pembelajaran mesin yang membaca citra satelit hutan tropis Amazon dan menebak 17 label sekaligus pada setiap citra, termasuk aktivitas manusia penyebab deforestasi seperti tebang bakar, penebangan selektif, dan pertambangan, supaya area bermasalah bisa lebih cepat ditemukan dan diperiksa di lapangan.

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
**Isi:** [Tentang Proyek](#tentang-proyek) · [Learning Problem](#learning-problem) · [Keterkaitan dengan SDG](#keterkaitan-dengan-sdg) · [Dataset](#dataset) · [Rancangan Tiga Model](#rancangan-tiga-model) · [Risiko dan Pertimbangan Etika](#risiko-dan-pertimbangan-etika) · [Kemajuan](#kemajuan) · [Rincian Model dan Tuning](#rincian-model-dan-tuning) · [Struktur Repository](#struktur-repository) · [Menjalankan Ulang Persiapan Data](#menjalankan-ulang-persiapan-data) · [Referensi](#referensi)

<a id="tentang-proyek"></a>
## Tentang Proyek

Hutan tropis terus menyusut, sedangkan pemantauannya masih banyak dikerjakan secara manual. Citra satelit tersedia dalam jumlah besar, tetapi memberi label tutupan lahan dan aktivitas manusia di dalamnya, seperti tebang bakar, penebangan selektif, dan pertambangan, lama bila dikerjakan orang satu per satu. Hansen dkk. (2013) mencatat 2,3 juta km² hutan hilang di seluruh dunia pada 2000 sampai 2012; pada periode yang sama deforestasi di Brasil menurun, tetapi kehilangan hutan di Indonesia dan beberapa negara tropis lain justru naik, sehingga cara otomatis membaca citra satelit layak dicoba untuk konteks Indonesia.

Proyek ini mencoba cara otomatis tersebut: satu citra diberi 17 label sekaligus karena satu wilayah bisa memuat banyak hal dalam waktu yang sama, misalnya hutan primer yang berawan sebagian dan dilalui jalan. Keberhasilan model diukur dengan F2-score yang memakai beta = 2, sehingga recall berbobot empat kali lipat dibanding precision; perhatian utama diberikan pada recall label penyebab deforestasi karena label-label itu tidak boleh terlewat. Hasil akhirnya adalah perbandingan tiga model dengan tingkat kerumitan berbeda pada data uji yang sama, supaya terlihat seberapa besar tambahan manfaat model yang lebih rumit untuk persoalan ini.

Kriteria pengajuan ide yang terpenuhi:

- Ide berasal dari mahasiswa dan tidak duplikat
- Selaras jelas dengan satu SDG dan targetnya
- Dapat dirumuskan sebagai masalah ML dengan target yang jelas
- Dataset tersedia, legal dan etis digunakan, dan cukup besar
- Layak untuk tiga model termasuk deep learning dalam 6 minggu

<a id="learning-problem"></a>
## Learning Problem

Rumusan persoalan pembelajaran mesin proyek ini diringkas dalam tabel berikut.

| Komponen | Isian |
| --- | --- |
| Target | 17 label multi-label pada tiap citra: 4 label kondisi atmosfer, 6 label tutupan lahan umum, dan 7 label langka terkait aktivitas penyebab deforestasi; keluaran model berupa vektor biner 17 dimensi |
| Objective | F2-score (beta = 2) setinggi mungkin pada data uji, dengan penekanan pada recall label penyebab deforestasi; target nilai minimal 0,87 dan recall label langka di atas hasil baseline |
| Data | Citra satelit Planet: Understanding the Amazon from Space (Kaggle, 2017): 40.479 citra latih berukuran 256 x 256 piksel dengan 17 label; jenis data citra; akses legal dengan bergabung ke kompetisi secara gratis |

<a id="keterkaitan-dengan-sdg"></a>
## Keterkaitan dengan SDG

| Aspek | Isi |
| --- | --- |
| SDG | SDG 15 (Life on Land) |
| Target | 15.2 |
| Bunyi target | Pengelolaan hutan secara lestari, penghentian deforestasi, dan pemulihan hutan yang terdegradasi |
| Relevansi proyek | Model yang mampu menandai citra berisi aktivitas perusak hutan membantu pemantauan kawasan hutan dalam skala besar, yang merupakan langkah awal pengelolaan dan perlindungan hutan pada target tersebut |

Pemantauan adalah pintu masuknya: sebelum hutan bisa dikelola dan dilindungi, perubahan di dalamnya harus terlihat lebih dulu. Di situlah proyek ini berkontribusi pada target 15.2, yaitu menyediakan cara membaca citra satelit kawasan hutan secara otomatis dan dalam jumlah besar, sehingga tanda-tanda deforestasi bisa ditemukan lebih awal.

<a id="dataset"></a>
## Dataset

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

Ke-17 label terbagi menjadi tiga kelompok:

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

<a id="rancangan-tiga-model"></a>
## Rancangan Tiga Model

| Model | Masukan | Cara kerja | Threshold |
| --- | --- | --- | --- |
| Baseline: Logistic Regression | Fitur warna dan tekstur citra | Satu pengklasifikasi biner untuk tiap label | Tetap 0,5 |
| Advanced: Random Forest | Fitur warna dan tekstur yang sama | Hutan keputusan, 200 pohon untuk tiap label | Tetap 0,5 |
| Deep learning: ResNet50 | Citra asli yang diubah ukurannya ke 224 x 224 piksel | Transfer learning dari bobot ImageNet, backbone dibekukan pada tahap awal, sigmoid pada tiap label, loss binary cross-entropy | Disetel per label pada data validasi |

Protokol evaluasi yang sudah dikunci:

| Aspek | Ketentuan |
| --- | --- |
| Metrik utama | F2-score micro pada data uji, sama untuk ketiga model |
| Metrik tambahan | F2 dan recall tiap label, dengan sorotan pada label penyebab deforestasi (slash_burn, selective_logging, artisinal_mine, conventional_mine) |
| Data penyetelan | Data validasi, tidak pernah memakai data uji |
| Target keberhasilan | F2 minimal 0,87 pada data uji |

Ketiga model sengaja dibandingkan secara berjenjang. Baseline yang sederhana menjadi patokan awal, model advanced menunjukkan seberapa jauh fitur buatan tangan bisa didorong, dan deep learning membaca citranya langsung tanpa fitur buatan. Semuanya diuji pada data uji yang sama dengan protokol yang sama, jadi selisih hasilnya berasal dari modelnya, bukan dari cara mengujinya.

<a id="risiko-dan-pertimbangan-etika"></a>
## Risiko dan Pertimbangan Etika

Empat hal berikut kami sadari sejak pengajuan ide dan kami tulis terbuka, karena keempatnya memengaruhi cara hasil proyek ini harus dibaca.

| Risiko | Catatan dan penanganan |
| --- | --- |
| Label sangat timpang | Label primary muncul pada lebih dari 90 persen citra, sedangkan beberapa label langka kurang dari 1 persen. Ditangani dengan metrik F2, pembobotan loss, dan penyetelan threshold per label |
| Bias geografis data | Data latih hanya dari hutan Amazon di Brasil, sehingga model belum tentu bekerja sebaik itu pada hutan Indonesia, misalnya Kalimantan dan Papua. Keterbatasan ini ditulis apa adanya sebagai batas penelitian, bukan disembunyikan |
| Privasi | Citra satelit beresolusi 3,7 m tidak memuat data pribadi, jadi risiko privasi kecil |
| Kebisingan label | Label dibuat manusia melalui CrowdFlower, jadi masih mungkin ada label yang keliru |

<a id="kemajuan"></a>
## Kemajuan

| Pekerjaan | Status | Hasil atau keterangan |
| --- | --- | --- |
| Pengajuan ide dan proposal | Selesai | Formulir pengajuan, Lampiran B, dan proposal terkumpul pada 6 November 2026. Repository ini dibuat dan terbuka untuk publik |
| Pengunduhan dataset | Selesai | Arsip citra dan berkas label terunduh utuh dan ukuran berkasnya terverifikasi sama dengan sumbernya |
| Eksplorasi data | Selesai | Label terbanyak primary 37.513 citra (92,68 persen), terjarang blow_down 98 citra (0,24 persen). Ditemukan 73 baris yang token labelnya tertulis ganda, sehingga penghitungan memakai kehadiran label per citra |
| Pemeriksaan dan pembersihan data | Selesai | Seluruh 40.479 citra dibuka dan diperiksa satu per satu: tidak ada citra rusak, tidak ada berkas hilang, tidak ada duplikat. Hanya 1 baris tanpa label cuaca (train_24448) yang dibuang |
| Pembagian data | Selesai | Data latih 28.335, validasi 6.071, uji 6.072. Pembagian menjaga proporsi tiap label (deviasi terbesar 0,0014) dan ketiganya saling lepas |
| Protokol evaluasi | Selesai | F2-score micro pada data uji untuk semua model, F2 dan recall per label, threshold 0,5 untuk dua model pertama dan threshold per label untuk model deep learning |
| Penyimpanan hasil di repository | Selesai | Notebook eksplorasi, persiapan data, desain model, tuning, dan desain deep learning yang sudah dijalankan tersimpan di repository ini, bersama skrip persiapan data, ekstraksi fitur, pelatihan, dan tuning |
| Model baseline | Selesai | Logistic Regression di atas 9 fitur warna dan tekstur. Skor F2 micro pada data validasi 0,6954. Recall label langka penyebab deforestasi tinggi (0,71 sampai 0,93), tetapi precision rendah |
| Model advanced | Selesai | Random Forest 200 pohon per label di atas fitur yang sama. Skor F2 micro pada data validasi 0,7758, lebih tinggi 0,0804 dari baseline, tetapi pada threshold 0,5 lima label langka tidak pernah terprediksi |
| Tuning hyperparameter | Selesai | Pencarian parameter dengan cross-validation 3 lipatan pada data latih saja. Logistic Regression membaik ke 0,7158 (C = 20, tanpa pembobotan kelas; F2 macro justru turun, dicatat apa adanya), Random Forest membaik ke 0,8160 (kedalaman maksimal 30, min_samples_leaf 2, max_features log2, class_weight balanced). Selisih skor latih dan validasi Random Forest menyempit dari 0,2242 menjadi 0,1600, jadi overfitting berkurang sambil skor validasi naik |
| Desain deep learning dan training awal | Selesai | ResNet50 transfer learning dirancang dan dihitung parameternya (total 23.542.865, yang dilatih 34.833 pada kepala klasifikasi). Training awal sebagai pemeriksaan di Google Colab dengan GPU Tesla T4 berjalan tanpa kesalahan: loss turun dari 0,7013 ke 0,2757 pada 512 citra contoh |
| Pelatihan penuh deep learning dan evaluasi akhir | Berikutnya | Melatih ResNet50 sampai selesai, menyetel threshold per label pada data validasi, lalu membandingkan ketiga model satu kali pada data uji yang sampai sekarang belum pernah dipakai, dilengkapi analisis kesalahan, laporan akhir, dan presentasi |

Hasil persiapan data dalam angka:

| Keterangan | Nilai |
| --- | --- |
| Data awal | 40.479 citra |
| Data bersih | 40.478 citra |
| Baris dibuang | 1 (train_24448, tanpa label cuaca) |
| Data latih | 28.335 citra |
| Data validasi | 6.071 citra |
| Data uji | 6.072 citra |

Hasil pemodelan pada data validasi (data uji belum dipakai sama sekali):

| Model | F2 micro awal | F2 micro sesudah tuning |
| --- | --- | --- |
| Logistic Regression (baseline) | 0,6954 | 0,7158 |
| Random Forest (advanced) | 0,7758 | 0,8160 |
| ResNet50 (deep learning) | Belum dilatih penuh | Training awal lolos, loss 0,7013 ke 0,2757 |

Posisi proyek saat ini: persiapan data, dua model pertama, tuning hyperparameter, dan desain deep learning sudah tuntas, dan hasilnya bisa diperiksa ulang di repository ini. Yang tersisa adalah pelatihan penuh ResNet50, evaluasi akhir ketiga model pada data uji, lalu laporan akhir dan presentasi penutup.

Rincian lengkap persiapan data tersedia pada laporan perkembangan di [results/LAPORAN-PERKEMBANGAN.md](results/LAPORAN-PERKEMBANGAN.md).

<a id="rincian-model-dan-tuning"></a>
## Rincian Pengerjaan Model dan Tuning

Bagian ini merinci pekerjaan pemodelan tahap demi tahap: apa yang dikerjakan pada tiap tahap, lalu apa hasilnya. Semua skor pada bagian ini dihitung pada data validasi (6.071 citra) dengan threshold 0,5. Data uji tidak dipakai pada satu pun tahap di bawah ini.

### 1. Model baseline: Logistic Regression

**Yang dikerjakan.** Setiap citra diubah menjadi 9 angka fitur warna dan tekstur (rata-rata dan simpangan baku kanal merah, hijau, dan biru, ditambah kecerahan, kontras, dan rasio hijau) dari data latih dan validasi saja. Fitur distandarkan dengan StandardScaler yang di-fit hanya pada data latih. Modelnya satu Logistic Regression untuk tiap label (17 pengklasifikasi biner, pola one-vs-rest) dengan C = 1,0, class_weight balanced supaya label langka mendapat bobot lebih besar, solver lbfgs, dan max_iter 1000. Model dilatih pada 28.335 citra latih, lalu dinilai pada data validasi.

**Hasilnya.** Skor F2 micro 0,6954 (F2 macro 0,4539, recall micro 0,8213) dengan waktu latih hanya 7,16 detik. Pola per labelnya khas model yang berani menebak: recall label langka penyebab deforestasi tinggi (conventional_mine 0,9333, artisinal_mine 0,9020, selective_logging 0,7255, slash_burn 0,7188, blow_down 0,7143), tetapi F2 label yang sama sangat rendah (blow_down 0,0206, slash_burn 0,0591, selective_logging 0,0706, conventional_mine 0,0860), artinya banyak tebakan positifnya meleset dan precision jeblok. Label umum dikerjakan dengan baik (clear 0,9094, primary 0,9027). Kesimpulannya, baseline ini menjadi patokan yang jujur: murah dan berani, tetapi tidak teliti.

### 2. Model advanced: Random Forest

**Yang dikerjakan.** Fitur 9 angka yang sama dipakai tanpa standardisasi, karena model pohon tidak membutuhkannya. Modelnya Random Forest untuk tiap label dengan parameter awal: 200 pohon per label (total 3.400 pohon), kedalaman bebas, min_samples_leaf 1, dan class_weight balanced_subsample. Threshold tetap 0,5, data latih dan validasi sama dengan baseline, supaya perbandingannya murni soal model.

**Hasilnya.** Skor F2 micro naik menjadi 0,7758, lebih tinggi 0,0804 dari baseline (F2 macro 0,3560, recall micro 0,7544), dengan waktu latih 330,75 detik atau sekitar 46 kali baseline. Pada label umum model ini sangat kuat (primary 0,9841, clear 0,9490). Kelemahannya tajam dan menjadi temuan utama tahap ini: pada threshold 0,5 ada lima label yang skor F2-nya 0 karena tidak pernah terprediksi sama sekali, yaitu blooming, blow_down, conventional_mine, selective_logging, dan slash_burn. Sebabnya, peluang dari hutan adalah rata-rata suara pohon, dan untuk kelas yang sangat langka rata-rata itu hampir tidak pernah melewati 0,5. Recall artisinal_mine juga anjlok menjadi 0,2941, dan cultivation (0,1320) serta habitation (0,1317) lemah. Jadi model advanced lebih baik secara keseluruhan, tetapi justru kalah dari baseline pada label langka yang paling penting bagi proyek ini.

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

### 3. Tuning hyperparameter

**Yang dikerjakan.** Kedua model dicari parameter terbaiknya dengan cross-validation 3 lipatan (KFold acak, seed 42) yang hanya berjalan pada data latih, dengan skor tujuan F2 micro multi-label. Untuk Logistic Regression dipakai Grid Search atas 10 kombinasi: C pada 0,1; 0,5; 1; 5; 20 dan class_weight pada balanced atau tanpa pembobotan. Untuk Random Forest dipakai pencarian acak 8 kandidat atas kedalaman maksimal, min_samples_leaf, max_features, dan class_weight; tahap pencarian memakai 40 pohon per label supaya waktu tetap wajar, lalu parameter terbaik dilatih ulang dengan 200 pohon. Skor sebelum dan sesudah tuning dibandingkan pada data validasi yang sama. Sebagai kontrol overfitting, skor data latih dan data validasi tiap model juga dibandingkan sebelum dan sesudah tuning. Seluruh tuning berjalan sekitar 29,7 menit.

**Hasilnya.**

| Model | F2 micro awal | F2 micro sesudah tuning | F2 macro awal | F2 macro sesudah tuning | Recall micro awal | Recall micro sesudah tuning |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0,6954 | 0,7158 | 0,4539 | 0,2762 | 0,8213 | 0,6867 |
| Random Forest | 0,7758 | 0,8160 | 0,3560 | 0,4933 | 0,7544 | 0,8316 |

Parameter terbaik Logistic Regression adalah C = 20 dengan class_weight tanpa pembobotan (skor cross-validation 0,7117). Skor F2 micro-nya naik, tetapi ada harga yang dicatat apa adanya: F2 macro turun dari 0,4539 menjadi 0,2762 dan recall micro turun, karena tanpa pembobotan kelas model lebih mengutamakan label umum dan makin jarang menebak label langka. Untuk tujuan proyek yang menekankan label langka, parameter awal yang seimbang sebenarnya lebih setia, jadi hasil tuning baseline ini dibaca sebagai perbaikan skor keseluruhan dengan pengorbanan di label langka.

Parameter terbaik Random Forest adalah kedalaman maksimal 30, min_samples_leaf 2, max_features log2, dan class_weight balanced (skor cross-validation 0,8135). Berbeda dengan baseline, di sini semua ukuran membaik bersamaan: F2 micro naik 0,0402, F2 macro naik dari 0,3560 menjadi 0,4933, dan recall micro naik menjadi 0,8316.

Kontrol overfitting menunjukkan hal yang sejalan. Sebelum tuning, Random Forest menghafal data latih (skor latih 1,0000 berbanding validasi 0,7758, selisih 0,2242). Sesudah tuning, skor latihnya 0,9760 dan validasi 0,8160, selisih menyempit menjadi 0,1600: pembatasan kedalaman dan syarat daun minimal membuat model kurang menghafal, dan skor validasinya justru naik. Logistic Regression sebaliknya tidak menunjukkan overfitting sama sekali (selisih latih dan validasi hanya 0,0009 sebelum tuning dan minus 0,0039 sesudahnya); masalah model linear ini adalah underfitting, bukan menghafal.

<a id="struktur-repository"></a>
## Struktur Repository

```
deteksi-deforestasi-sdg15/
├── README.md
├── data/
│   ├── raw/          # arsip dataset asli dari Kaggle (tidak diubah)
│   └── processed/    # data bersih, berkas pembagian, distribusi label, log pembersihan
├── notebooks/
│   ├── 01_eda_dan_persiapan_data.ipynb   # eksplorasi data dan persiapan data
│   ├── 01_learning_problem_eda.ipynb     # eksplorasi data untuk pemahaman data
│   ├── 02_data_preparation.ipynb         # persiapan data resmi
│   ├── 03_model_design_baseline_ml.ipynb # desain dan pelatihan model baseline
│   ├── 03_model_design_advanced_ml.ipynb # desain dan pelatihan model advanced
│   ├── 04_tuning_baseline_ml.ipynb       # tuning hyperparameter model baseline
│   ├── 04_tuning_advanced_ml.ipynb       # tuning hyperparameter model advanced dan kontrol overfitting
│   └── 04_deep_learning_design.ipynb     # desain ResNet50 dan hasil training awal di Colab
├── scripts/
│   ├── persiapan_data.py                 # pipeline ekstrak, periksa, bersihkan, bagi data
│   ├── ekstrak_fitur.py                  # ekstraksi 9 fitur warna dan tekstur
│   ├── latih_model_ml.py                 # pelatihan model baseline dan advanced
│   └── tuning_model_ml.py                # pencarian hyperparameter kedua model
└── results/
    └── LAPORAN-PERKEMBANGAN.md           # laporan perkembangan proyek
```

<a id="menjalankan-ulang-persiapan-data"></a>
## Menjalankan Ulang Persiapan Data

Seluruh pekerjaan persiapan data bisa dicek dan dijalankan ulang dari folder proyek ini. Skripnya dibuat idempoten dengan seed terkunci, jadi hasil setiap larian sama.

```bash
python -m venv venv
venv\Scripts\activate        # Windows; di Linux/macOS: source venv/bin/activate
pip install pandas numpy Pillow scikit-learn py7zr jupyter
python scripts/persiapan_data.py
```

Keluaran skrip: data bersih dan berkas pembagian di `data/processed/`, beserta `cleaning_log.json` yang mencatat setiap tindakan pembersihan. Notebook `notebooks/01_eda_dan_persiapan_data.ipynb` menyajikan tahapan yang sama secara visual, lengkap dengan grafik distribusi label dan contoh citra.

<a id="referensi"></a>
## Referensi

Dua referensi berikut menjadi pijakan ilmiah proyek ini sejak pengajuan ide.

1. Ji, J., Jing, W., Chen, G., Lin, J., & Song, H. (2020). Multi-label remote sensing image classification with latent semantic dependencies. *Remote Sensing*, *12*(7), 1110. https://doi.org/10.3390/rs12071110 — memakai dataset yang sama (Planet) dengan DenseNet121-BC, attention, dan LSTM, serta loss berbobot untuk label langka.
2. Hansen, M. C., Potapov, P. V., Moore, R., Hancher, M., Turubanova, S. A., Tyukavina, A., Thau, D., Stehman, S. V., Goetz, S. J., Loveland, T. R., Kommareddy, A., Egorov, A., Chini, L., Justice, C. O., & Townshend, J. R. G. (2013). High-resolution global maps of 21st-century forest cover change. *Science*, *342*(6160), 850–853. https://doi.org/10.1126/science.1244693 — menunjukkan skala kehilangan hutan global dari citra satelit.
