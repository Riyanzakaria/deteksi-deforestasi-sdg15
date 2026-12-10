# Deteksi Aktivitas Deforestasi Hutan Tropis melalui Klasifikasi Multi-Label Citra Satelit Berbasis Deep Learning

Repository proyek Learning Problem mata kuliah Praktisi Data Science. Proyek ini membangun model pembelajaran mesin yang membaca citra satelit hutan tropis Amazon dan menebak 17 label sekaligus pada setiap citra, termasuk aktivitas manusia penyebab deforestasi seperti tebang bakar, penebangan selektif, dan pertambangan, supaya area bermasalah bisa lebih cepat ditemukan dan diperiksa di lapangan.

Susunan README ini mengikuti susunan bab laporan proyek, dari Bab 1 sampai Bab 7, supaya isi repository mudah diikuti mengikuti alur laporannya.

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
**Isi:** [Abstrak](#abstrak) · [Bab 1 Pendahuluan](#bab-1-pendahuluan) · [Bab 2 Tinjauan Pustaka dan SDG](#bab-2-tinjauan-pustaka-dan-keterkaitan-sdg) · [Bab 3 Metode](#bab-3-metode) · [Bab 4 Data Understanding](#bab-4-data-understanding) · [Bab 5 Data Preparation](#bab-5-data-preparation) · [Bab 6 Model Design](#bab-6-model-design) · [Bab 7 Penutup](#bab-7-penutup) · [Demo Model](#demo-model) · [Kemajuan Proyek](#kemajuan-proyek) · [Risiko dan Pertimbangan Etika](#risiko-dan-pertimbangan-etika) · [Struktur Repository](#struktur-repository) · [Menjalankan Ulang](#menjalankan-ulang) · [Referensi](#referensi)

## Abstrak

Hutan tropis terus menyusut, sedangkan pemantauannya masih banyak dikerjakan secara manual. Penelitian ini mencoba cara yang lebih cepat, yaitu mengajari model pembelajaran mesin membaca citra satelit dan menebak 17 label sekaligus pada tiap citra, termasuk empat label aktivitas manusia penyebab deforestasi, yaitu tebang bakar, penebangan selektif, tambang rakyat, dan tambang konvensional. Data yang dipakai adalah dataset Planet: Understanding the Amazon from Space dari Kaggle, sebanyak 40.479 citra berlabel yang sesudah dibersihkan menjadi 40.478 citra, lalu dibagi menjadi data latih 28.335 citra, data validasi 6.071 citra, dan data uji 6.072 citra. Tiga model dibandingkan dengan protokol yang sama dan dinilai memakai F2-score yang menekankan recall. Model baseline Logistic Regression memperoleh F2 micro 0,7134 pada data uji, model advanced Random Forest memperoleh 0,8207, dan model deep learning ResNet50 dengan transfer learning memperoleh 0,9044 sehingga melewati target proyek sebesar 0,87. Pada label inti, recall ResNet50 mencapai 0,8039 untuk tambang rakyat dan 0,6667 untuk tambang konvensional, sedangkan tebang bakar dan penebangan selektif masih lemah, masing-masing 0,4516 dan 0,4118. Karena label dataset menyatakan keadaan dan jejak pada satu citra bertanggal, keluaran model ini diposisikan sebagai skrining awal untuk menandai citra yang patut diperiksa lebih lanjut, bukan sebagai penentuan akhir terjadinya deforestasi. Model terbaik juga sudah ditayangkan sebagai demo yang dapat dicoba langsung melalui peramban.

Kata kunci: klasifikasi multi-label, citra satelit, deforestasi, ResNet50, F2-score, SDG 15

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

Dataset yang digunakan pada penelitian ini adalah Planet: Understanding the Amazon from Space yang diterbitkan melalui kompetisi Kaggle pada tahun 2017. Citra pada dataset ini direkam oleh satelit Planet di wilayah cekungan Amazon pada rentang 1 Januari 2016 sampai 1 Februari 2017. Bagian dataset yang digunakan adalah set latih kompetisi, yang terdiri atas berkas citra train-jpg dan berkas label train\_v2.csv. Set uji resmi kompetisi tidak digunakan karena citra pada bagian itu memang tidak disertai label, sehingga tidak dapat dipakai untuk pembelajaran terawasi. Informasi umum dataset dirangkum pada Tabel 4.1.

**Tabel 4.1. Informasi dataset**

| **Aspek** | **Isi** |
| --- | --- |
| Nama dataset | Planet: Understanding the Amazon from Space |
| Sumber | Kaggle, kompetisi tahun 2017 |
| Wilayah dan waktu rekam | Cekungan Amazon, 1 Januari 2016 sampai 1 Februari 2017 |
| Jumlah baris label | 40.479 baris pada train\_v2.csv |
| Kolom | image\_name (nama citra) dan tags (daftar label dipisahkan spasi) |
| Berkas citra | JPG, 256 kali 256 piksel, 3 kanal warna RGB, resolusi 3,7 meter per piksel |
| Format alternatif | TIF 4 kanal termasuk inframerah dekat, tidak dipakai pada penelitian ini |
| Jumlah label | 17 label, satu citra dapat memiliki banyak label sekaligus |
| Ukuran berkas | train-jpg.tar.7z sekitar 629 MB dan train\_v2.csv sekitar 1 MB |

Setiap baris pada berkas label menyatakan satu citra beserta label yang menempel padanya. Dengan demikian data penelitian ini terdiri atas dua bagian yang saling melengkapi: berkas JPG sebagai data masukan dan berkas CSV sebagai jawaban acuan yang dibuat oleh para pelabel manusia melalui platform CrowdFlower.

### 4.2 Deskripsi Fitur

Fitur target pada dataset ini adalah 17 label yang terbagi menjadi tiga kelompok, yaitu kelompok cuaca, kelompok tutupan dan penggunaan lahan umum, dan kelompok label yang jarang muncul. Deskripsi tiap label beserta jumlah citra yang memilikinya disajikan pada Tabel 4.2. Jumlah dihitung berdasarkan kehadiran per citra, artinya satu citra dihitung satu kali untuk satu label walaupun kata labelnya tertulis lebih dari satu kali pada baris yang sama.

**Tabel 4.2. Deskripsi fitur (label) dan jumlah citra**

| **Label** | **Kelompok** | **Deskripsi** | **Jumlah citra** |
| --- | --- | --- | --- |
| clear | Cuaca | Cuaca cerah, citra jernih tanpa tutupan awan | 28.431 |
| partly\_cloudy | Cuaca | Sebagian wilayah citra tertutup awan | 7.261 |
| haze | Cuaca | Citra berkabut atau berasap tipis | 2.697 |
| cloudy | Cuaca | Seluruh citra tertutup awan | 2.089 |
| primary | Tutupan dan penggunaan lahan umum | Hutan primer atau hutan yang masih utuh | 37.513 |
| water | Tutupan dan penggunaan lahan umum | Badan air seperti sungai atau danau | 7.411 |
| habitation | Tutupan dan penggunaan lahan umum | Permukiman atau bangunan tempat tinggal | 3.660 |
| agriculture | Tutupan dan penggunaan lahan umum | Lahan pertanian atau perkebunan skala besar | 12.315 |
| cultivation | Tutupan dan penggunaan lahan umum | Lahan budidaya atau pengolahan lahan skala kecil | 4.477 |
| road | Tutupan dan penggunaan lahan umum | Jalan di dalam wilayah citra | 8.071 |
| bare\_ground | Jarang muncul | Tanah terbuka tanpa tutupan vegetasi | 862 |
| blooming | Jarang muncul | Tumbuhan berbunga musiman, gejala alam | 332 |
| blow\_down | Jarang muncul | Pohon tumbang karena angin, gejala alam | 98 |
| slash\_burn | Jarang muncul | Lahan bekas tebang bakar oleh manusia | 209 |
| selective\_logging | Jarang muncul | Penebangan selektif | 340 |
| artisinal\_mine | Jarang muncul | Pertambangan rakyat skala kecil | 339 |
| conventional\_mine | Jarang muncul | Pertambangan konvensional atau industri | 100 |

Tidak ada satu label pun yang bernama deforestasi pada dataset ini. Kedudukan deforestasi dibaca dari empat label aktivitas manusia yang menjadi penyebabnya, yaitu slash\_burn, selective\_logging, artisinal\_mine, dan conventional\_mine, dengan label pendukung seperti bare\_ground, agriculture, cultivation, dan road. Dua label, yaitu blooming dan blow\_down, adalah gejala alam dan tidak diperlakukan sebagai aktivitas perusakan.

### 4.3 Analisis Kondisi Data

Pemeriksaan kondisi data mencakup lima hal, yaitu nilai hilang, duplikat, outlier, ketidakseimbangan, dan noise. Dari sisi nilai hilang, tidak ditemukan nilai kosong pada kedua kolom berkas label dan tidak ada berkas citra yang hilang dari disk, sehingga jumlah nama pada berkas label dan jumlah berkas citra sama persis. Satu satunya kekurangan bersifat label, yaitu satu baris bernama train\_24448 yang tidak memiliki label cuaca.

Dari sisi duplikat, tidak ditemukan nama citra yang ganda. Ditemukan 73 baris yang token labelnya tertulis ganda di dalam satu baris tags, misalnya kata cultivation tertulis dua kali. Keadaan ini bukan duplikat data, melainkan cara penulisan, dan diatasi dengan menghitung label berdasarkan kehadiran per citra seperti yang dilakukan pada Tabel 4.2.

Pemeriksaan outlier pada data citra tidak dilakukan dengan cara yang sama seperti pada data tabel, karena tidak ada nilai numerik tunggal yang dapat menyimpang. Pemeriksaan yang relevan adalah sebaran jumlah label per citra dan integritas berkas citra. Jumlah label per citra berkisar dari 1 sampai 9 dengan rata rata 2,87 label, dan tidak ada citra yang tidak memiliki label sama sekali. Pemeriksaan integritas yang membuka seluruh citra satu per satu menemukan nol citra rusak, sebagaimana dilaporkan pada Bab 5.

Ketidakseimbangan label pada dataset ini sangat ekstrem. Label terbanyak adalah primary yang muncul pada 37.513 citra atau 92,68 persen dari seluruh citra, sedangkan label terjarang adalah blow\_down yang hanya muncul pada 98 citra atau 0,24 persen. Rasio keduanya sekitar 383 banding 1. Keempat label inti aktivitas manusia juga termasuk langka, semuanya di bawah 1 persen. Ketidakseimbangan ini berakibat langsung pada pilihan metrik dan metode pembagian data yang dijelaskan pada Bab 5.

Dari sisi noise, label dataset ini dibuat secara crowdsourcing oleh banyak pelabel manusia, sehingga sebagian label bersifat ambigu dan dapat keliru, terutama untuk pola yang halus seperti selective\_logging. Noise label ini diakui sebagai risiko kualitas data pada penelitian ini. Penanganannya bukan menghapus data secara sembarangan, melainkan melaporkan hasil model per label dan melakukan analisis kesalahan pada tahap evaluasi, di samping membatasi klaim penelitian pada keadaan dan jejak yang terlihat pada citra satu waktu.

### 4.4 Eksplorasi Data dan Insight

Eksplorasi data dilakukan pada notebook 01\_learning\_problem\_eda dengan empat visualisasi. Visualisasi pertama adalah distribusi 17 label, yang memperlihatkan ketidakseimbangan ekstrem sebagaimana dibahas pada subbab 4.3. Insight utamanya adalah akurasi tidak layak menjadi ukuran utama keberhasilan model, karena model yang selalu menebak label umum akan tampak berhasil padahal gagal pada label langka yang justru penting. Karena itu penelitian ini memakai F2-score dan recall per label sebagai ukuran.

Gambar 4.1 memperlihatkan sebaran jumlah citra untuk tiap label. Batang label umum jauh lebih panjang daripada batang label inti, yang hampir tidak terlihat pada skala yang sama.

![Gambar 4.1. Distribusi 17 label pada 40.479 citra berlabel, dihitung berdasarkan kehadiran per citra](results/gambar/distribusi-label.png)

Visualisasi kedua adalah sebaran jumlah label per citra. Rata rata 2,87 label per citra dan maksimum 9 label membuktikan bahwa tugas ini benar benar klasifikasi multi-label, sebab satu potret dapat berisi hutan, sungai, dan jalan sekaligus. Keluaran model karenanya berbentuk 17 keputusan ya atau tidak, bukan pemilihan satu kelas.

Sebaran jumlah label pada tiap citra ditunjukkan pada Gambar 4.2. Sebagian besar citra membawa dua sampai lima label sekaligus.

![Gambar 4.2. Sebaran jumlah label pada satu citra](results/gambar/sebaran-jumlah-label.png)

Visualisasi ketiga adalah ko-okurensi label cuaca. Pada data yang bersih setiap citra memiliki tepat satu label cuaca, dengan clear mendominasi sebanyak 28.431 citra dan cloudy paling sedikit sebanyak 2.089 citra. Dominasi cuaca cerah menguntungkan karena isi lahan terlihat jelas, tetapi model tetap harus menghadapi citra berawan dan berkabut yang lebih sulit dibaca.

Visualisasi keempat adalah contoh citra untuk label label penting. Dari pengamatan contoh citra, pola slash\_burn dan pertambangan relatif mudah dikenali mata karena bekas bakar yang gelap serta galian dan kolam tambang tampak kontras terhadap hutan hijau. Sebaliknya pola selective\_logging jauh lebih halus karena hutan masih tampak utuh dari atas. Perbedaan tingkat kesulitan ini menjadi dasar perkiraan bahwa selective\_logging akan menjadi label tersulit bagi model, dan menjadi alasan tambahan mengapa hasil evaluasi harus dilaporkan per label di samping angka global.

Contoh citranya dapat dilihat pada Gambar 4.3. Baris atas adalah hutan primer yang masih utuh, sedangkan dua baris di bawahnya memperlihatkan bekas tebang bakar dan galian tambang rakyat yang tampak kontras terhadap hutan di sekitarnya.

![Gambar 4.3. Contoh citra berlabel primary, slash_burn, dan artisinal_mine](results/gambar/contoh-citra-label.png)

<a id="bab-5-data-preparation"></a>
## Bab 5 Data Preparation

### 5.1 Data Cleaning

Data cleaning dijalankan oleh skrip persiapan data dengan mengikuti aturan resmi dataset. Langkahnya terdiri atas pemeriksaan integritas citra dan empat kebijakan label. Pemeriksaan integritas membuka setiap citra dengan Pillow dalam dua tahap, yaitu verify untuk memeriksa struktur berkas dan load untuk membuktikan data piksel terbaca tuntas, dan berjalan paralel karena jumlah citra mencapai 40.479 berkas. Empat kebijakan labelnya adalah: citra rusak atau berkasnya hilang dibuang; citra dengan label cuaca lebih dari satu dibuang karena anotasinya ambigu; citra tanpa label cuaca dibuang karena berada di luar skema dataset; dan citra cloudy yang membawa label lain dipangkas menjadi cloudy saja, karena awan menutup seluruh lahan sehingga label lahannya tidak dapat dipercaya, sedangkan citranya tetap merupakan contoh cuaca cloudy yang sah.

Hasil cleaning pada data asli ternyata sangat kecil dampaknya, sebagaimana dirangkum pada Tabel 5.1. Hanya satu baris yang dibuang, yaitu train\_24448 yang tidak memiliki label cuaca, sehingga data bersih berjumlah 40.478 citra. Hasil nol pada kategori lain adalah temuan tersendiri, yaitu berkas dataset yang terunduh utuh dan tidak ada citra yang rusak. Seluruh tindakan cleaning dicatat pada berkas cleaning\_log.json sehingga setiap angka pada bab ini dapat ditelusuri kembali.

**Tabel 5.1. Hasil data cleaning**

| **Kategori pemeriksaan** | **Jumlah** | **Keterangan** |
| --- | --- | --- |
| Baris awal | 40.479 | Seluruh baris pada train\_v2.csv |
| Duplikat image\_name dibuang | 0 | Tidak ditemukan nama ganda |
| File tidak ada di disk | 0 | Semua nama pada CSV memiliki berkas JPG |
| Citra rusak | 0 | Seluruh citra terbaca tuntas oleh Pillow |
| Cloudy, label lain dihapus | 0 | Tidak ada citra cloudy yang membawa label lain |
| Dibuang, label cuaca ganda | 0 | Tidak ada citra dengan dua label cuaca |
| Dibuang, tanpa label cuaca | 1 | train\_24448 |
| Total data bersih | 40.478 | Siap untuk feature engineering dan splitting |

### 5.2 Feature Engineering

Feature engineering pada penelitian ini menyiapkan dua bentuk fitur. Bentuk pertama adalah encoding label menjadi matriks biner, yaitu tabel angka dengan satu baris untuk satu citra dan satu kolom untuk satu label mengikuti urutan label baku, bernilai satu bila label itu ada pada citra dan nol bila tidak ada. Matriks ini berukuran 40.478 baris dan 17 kolom, dan merupakan bentuk target yang akan dipelajari model. Bentuk kedua adalah fitur warna dan tekstur yang dihitung dari citra, meliputi rata rata dan sebaran tiap kanal warna, kecerahan, kontras, dan rasio piksel dengan kanal hijau dominan.

Fitur warna dan tekstur diperlukan karena dua model pertama, yaitu Logistic Regression sebagai baseline dan Random Forest atau XGBoost sebagai model advanced, tidak dapat membaca piksel mentah dengan baik. Angka ringkasan tersebut menerjemahkan isi citra menjadi besaran yang bermakna: hutan sehat cenderung hijau dan bertekstur kasar, sedangkan lahan terbuka cenderung cerah dan rata. Pada notebook 02\_data\_preparation fitur ini dicontohkan perhitungannya pada 100 citra data latih, sedangkan ekstraksi penuh untuk seluruh data latih dilakukan pada tahap pemodelan. Model deep learning tidak memakai fitur ini karena ia belajar langsung dari piksel.

### 5.3 Transformasi Data

Transformasi data pada penelitian ini diputuskan sebagai berikut. Encoding sudah dilakukan sebagai matriks biner multi-label pada subbab 5.2, dan bentuk inilah encoding yang benar untuk tugas multi-label. Scaling atau penskalaan diterapkan pada nilai piksel, yaitu nilai 0 sampai 255 diubah menjadi 0 sampai 1 pada saat citra dibaca oleh model, sedangkan untuk fitur warna dan tekstur, penskalaan dilakukan dengan scaler yang di-fit hanya pada data training, sesuai kaidah agar tidak ada informasi dari data validasi dan data uji yang bocor ke pelatihan.

Tokenisasi tidak berlaku pada penelitian ini karena datanya berupa citra, bukan teks. Satu satunya data berbentuk teks adalah nama citra dan kata label, yang sudah ditangani melalui encoding. Augmentasi citra, seperti membalik horizontal, memutar, dan memotong acak, tidak dilakukan pada tahap persiapan. Bila digunakan, augmentasi hanya diterapkan pada data training saat pelatihan deep learning, dan tidak pernah pada data validasi dan data uji, supaya data penilaian tetap asli.

### 5.4 Splitting Data

Data bersih dibagi menjadi tiga bagian, yaitu data latih sebesar 70 persen, data validasi sebesar 15 persen, dan data uji sebesar 15 persen. Pembagiannya tidak dilakukan secara acak murni, melainkan memakai iterative stratification dengan seed tetap 42. Pada metode ini contoh dari label paling langka ditempatkan lebih dulu, lalu proporsi setiap label di tiap bagian dijaga sedekat mungkin dengan proporsi keseluruhan, dan hasilnya dirapikan lagi dengan penyeimbangan melalui penukaran posisi sampel antar bagian tanpa mengubah ukuran tiap bagian. Pembagiannya berjalan dua tahap: pertama 70 persen untuk data latih dan 30 persen sisa, lalu sisa itu dibagi dua sama besar menjadi validasi dan uji.

Alasan pemakaian stratifikasi adalah kelangkaan label. Dengan hanya 98 contoh, blow\_down dapat kosong pada data uji bila pembagiannya acak, sehingga label itu tidak dapat dinilai sama sekali. Keberhasilan pembagian ini terukur dari deviasi proporsi label maksimum, yaitu selisih proporsi label terbesar antara satu bagian dan keseluruhan data, yang nilainya hanya 0,001367. Jumlah sampel tiap bagian beserta jumlah label inti aktivitas manusia pada tiap bagian disajikan pada Tabel 5.2. Data uji tidak digunakan untuk penyetelan apa pun dan disimpan untuk penilaian akhir.

**Tabel 5.2. Jumlah sampel dan label inti pada tiap bagian data**

| **Bagian** | **Jumlah citra** | **slash\_burn** | **selective\_logging** | **artisinal\_mine** | **conventional\_mine** | **blow\_down** |
| --- | --- | --- | --- | --- | --- | --- |
| Latih | 28.335 | 146 | 238 | 237 | 70 | 69 |
| Validasi | 6.071 | 32 | 51 | 51 | 15 | 14 |
| Uji | 6.072 | 31 | 51 | 51 | 15 | 15 |

Metode stratifikasi ini ditulis sendiri sebagai pengganti karena pustaka skmultilearn tidak tersedia pada lingkungan pengerjaan. Prinsipnya sama dengan metode aslinya dan keterbatasan ini dicatat secara terbuka pada berkas log persiapan data.

### 5.5 Data Balancing

Keputusan pada penelitian ini adalah tidak melakukan penyeimbangan data, baik oversampling maupun undersampling, pada tahap persiapan. Pertimbangannya ada dua. Pertama, penyeimbangan pada tahap ini akan mengubah distribusi asli yang menjadi dasar evaluasi, sehingga angka hasil model tidak lagi menggambarkan keadaan data yang sebenarnya. Kedua, menggandakan contoh label langka tidak menambah informasi baru, karena contoh blow\_down tetap berasal dari 98 citra yang sama.

Ketidakseimbangan ditangani pada tahap pemodelan dengan cara yang tidak mengubah data penilaian, yaitu memakai metrik F2-score yang memprioritaskan recall, pembobotan kelas pada fungsi loss, dan threshold per label yang disetel pada data validasi. Apabila pada perkembangan berikutnya penyeimbangan diputuskan perlu, penyeimbangan hanya diterapkan pada data training, dan tidak pada data validasi dan data uji, sesuai kaidah yang berlaku.

### 5.6 Ringkasan Apa Mengapa Bagaimana

Seluruh langkah persiapan data pada penelitian ini dirangkum pada Tabel 5.3 dalam bentuk apa yang dilakukan, mengapa dilakukan, dan bagaimana cara melakukannya. Ringkasan ini sekaligus menjadi pernyataan bahwa setiap langkah preprocessing pada penelitian ini memiliki alasan tertulis.

**Tabel 5.3. Ringkasan apa mengapa bagaimana persiapan data**

| **Langkah** | **Apa** | **Mengapa** | **Bagaimana** |
| --- | --- | --- | --- |
| Cek integritas citra | Semua citra dibuka dan dibaca pikselnya | Berkas rusak menghentikan pelatihan di tengah jalan | Pillow verify lalu load, berjalan paralel, hasil nol rusak |
| Cleaning label | Empat kebijakan aturan dataset diterapkan | Menghapus anotasi ambigu dan di luar skema | Rusak dan hilang dibuang, cuaca ganda dibuang, tanpa cuaca dibuang, cloudy dipangkas |
| Encoding label | Tags menjadi matriks biner 17 kolom | Model bekerja dengan angka dan multi-label butuh banyak kolom | Satu berarti label hadir, mengikuti urutan label baku |
| Fitur warna tekstur | Angka ringkasan warna dan permukaan citra | Model klasik tidak membaca piksel mentah | Rata rata dan sebaran kanal, kecerahan, kontras, rasio hijau |
| Scaling | Piksel 0 sampai 255 menjadi 0 sampai 1 | Nilai besar memperlambat dan mengacaukan pelatihan | Pembagian 255 saat citra dibaca; scaler fitur di-fit hanya di data latih |
| Augmentasi | Tidak dilakukan pada persiapan | Data penilaian harus tetap asli | Nanti hanya pada data training saat pelatihan deep learning |
| Splitting | Latih 70, validasi 15, uji 15 persen | Penilaian akhir harus jujur dan label langka terwakili | Iterative stratification, seed 42, deviasi maksimum 0,001367 |
| Balancing | Tidak dilakukan pada persiapan | Distribusi asli adalah dasar evaluasi yang sah | Ditangani lewat F2, bobot kelas, dan threshold; bila dilakukan hanya di data training |

Dengan selesainya Bab 4 dan Bab 5 ini, data penelitian berada dalam keadaan bersih, terverifikasi, dan terbagi dengan benar tanpa kebocoran informasi. Data latih siap dipakai untuk pelatihan model baseline pada tahap berikutnya, data validasi siap untuk penyetelan, dan data uji tersimpan utuh untuk penilaian akhir.

<a id="bab-6-model-design"></a>
## Bab 6 Model Design

### 6.1 Model Baseline: Logistic Regression

#### 6.1.1 Pilihan model dan teori

Model pertama yang dilatih pada penelitian ini adalah Logistic Regression sebagai baseline. Untuk setiap label, model ini menghitung kombinasi linear dari fitur masukan, kemudian mengubahnya menjadi peluang antara 0 dan 1 dengan fungsi sigmoid. Label dinyatakan ada pada suatu citra bila peluangnya mencapai threshold 0,5. Karena tugas penelitian ini adalah klasifikasi multi-label dengan 17 label, model dilatih dengan pola one-vs-rest, yaitu 17 model biner yang berdiri sendiri dan digabungkan oleh MultiOutputClassifier, masing masing menjawab ada atau tidaknya satu label.

Logistic Regression dipilih sebagai baseline karena tiga sifatnya. Pertama, ia adalah model terlatih paling sederhana yang wajar untuk klasifikasi, sehingga model yang lebih rumit sesudahnya memiliki tolok ukur yang jelas. Kedua, ia cepat dilatih pada data latih yang berjumlah 28.335 contoh, sehingga seluruh pipa kerja dapat diperiksa ujung ke ujung dalam waktu singkat. Ketiga, perilakunya mudah dijelaskan karena arah dan besar pengaruh tiap fitur terhadap peluang label dapat dibaca dari koefisiennya.

#### 6.1.2 Alasan pemilihan, hypothesis space, dan inductive bias

Pemilihan model ini didasarkan pada karakteristik data penelitian. Fitur masukannya numerik dan sedikit, yaitu 9 fitur warna dan tekstur hasil ekstraksi, dan model linear memang dirancang untuk masukan numerik seperti itu. Tugasnya multi-label dengan rata rata 2,87 label per citra, sehingga diperlukan 17 keputusan biner yang dipenuhi langsung oleh pola one-vs-rest. Labelnya sangat tidak seimbang dengan rasio sekitar 383 banding 1, sehingga dipakai class\_weight balanced yang memberi bobot lebih besar pada kelas positif yang langka di tiap masalah biner. Fitur juga diskalakan dengan StandardScaler yang di-fit hanya pada data training, agar fitur berskala besar tidak mendominasi perhitungan.

Hypothesis space Logistic Regression adalah himpunan semua fungsi berbentuk sigmoid dari kombinasi linear fitur. Batas keputusan yang dihasilkannya selalu berupa garis lurus atau bidang datar di ruang fitur. Inductive bias model ini adalah asumsi bahwa hubungan antara fitur dan log-odds label bersifat linear dan monoton: bila nilai suatu fitur naik, peluang label berubah searah secara konsisten di seluruh rentang nilai. Bias yang kuat ini membuat model berisiko underfitting pada pola yang melengkung atau merupakan hasil interaksi antar fitur, misalnya label tambang yang baru muncul bila kecerahan tinggi dan rasio hijau rendah terjadi sekaligus. Sebagai gantinya variansnya rendah, sehingga hasil latihnya stabil.

#### 6.1.3 Pelatihan dan hyperparameter

Pelatihan dilakukan pada data latih sebanyak 28.335 citra dengan fitur yang sudah diskalakan. Hyperparameter yang digunakan adalah nilai baku yang wajar untuk baseline dan dicatat pada Tabel 6.1. Waktu latih yang tercatat adalah 7,16 detik. Sesudah dilatih, model dinilai pada data validasi sebanyak 6.071 citra yang tidak pernah dipakai selama pelatihan.

**Tabel 6.1. Hyperparameter model baseline**

| **Hyperparameter** | **Nilai** | **Keterangan** |
| --- | --- | --- |
| C | 1,0 | Kekuatan regularisasi, nilai baku |
| max\_iter | 1000 | Batas iterasi solver agar konvergen |
| class\_weight | balanced | Bobot kelas mengikuti kebalikan frekuensi kelas |
| solver | lbfgs | Algoritma optimasi nilai baku scikit-learn |
| threshold | 0,5 | Tetap, sesuai protokol tahap ini |
| scaler | StandardScaler | Di-fit hanya pada data training |

#### 6.1.4 Hasil pada validation set

Hasil baseline pada data validasi adalah F2 micro sebesar 0,6954, F2 macro sebesar 0,4539, dan recall micro sebesar 0,8213. Angka F2 micro ini menjadi tolok ukur awal proyek: model berikutnya harus melampauinya agar dapat disebut lebih baik. Hasil per label dirangkum bersama hasil model advanced pada Tabel 6.3 di subbab 6.2.3.

#### 6.1.5 Pembahasan hasil baseline

Pola hasil per label menunjukkan dua hal. Pada label yang umum dan berpola warna jelas, seperti clear dan primary, baseline sudah bekerja baik dengan F2 di atas 0,90. Pada label langka, pengaruh class\_weight balanced terlihat jelas: recall label inti aktivitas manusia tinggi, yaitu artisinal\_mine 0,9020, conventional\_mine 0,9333, selective\_logging 0,7255, slash\_burn 0,7188, dan blow\_down 0,7143, tetapi F2-nya rendah karena presisinya kecil, artinya model banyak menebak label langka pada citra yang sebenarnya tidak memilikinya. Dengan kata lain baseline berani menangkap label langka tetapi kurang tepat. Keadaan ini wajar untuk 9 fitur ringkasan: perbedaan kasar seperti lahan terbuka lawan hutan tertangkap, sedangkan pola halus sulit dipisahkan hanya dari ringkasan warna.

### 6.2 Model Advanced: Random Forest

#### 6.2.1 Pilihan model, teori, keunggulan, dan kelemahan

Model kedua yang dilatih adalah Random Forest sebagai model advanced. Model ini merupakan gabungan dari banyak pohon keputusan, yang masing masing dilatih pada sampel bootstrap dari data latih dan pada tiap pemisahan hanya mempertimbangkan sebagian fitur yang dipilih secara acak. Keputusan akhir diambil dari rata rata peluang seluruh pohon. Seperti baseline, model ini dilatih dengan pola one-vs-rest untuk 17 label.

Keunggulan Random Forest adalah kemampuannya menangkap hubungan non-linear dan interaksi antar fitur yang tidak dapat diwakili garis lurus, ketahanannya terhadap fitur yang berisik karena keputusan diambil oleh banyak pohon, tidak menuntut scaling fitur, dan tersedianya ukuran kepentingan fitur. Kelemahannya adalah waktu latih dan ukuran model yang jauh lebih besar daripada Logistic Regression, peluang keluaran yang berupa proporsi suara pohon sehingga kurang terkalibrasi, dan ketidakmampuannya mengekstrapolasi di luar rentang nilai fitur yang pernah dilihat saat pelatihan.

#### 6.2.2 Hypothesis space dan inductive bias

Hypothesis space Random Forest adalah himpunan fungsi yang dibentuk oleh gabungan banyak pohon keputusan: ruang fitur dipotong potong oleh ambang ambang pada fitur, tiap potongan diberi nilai peluang, dan hasil akhir adalah rata rata dari ratusan pohon. Bentuk fungsi yang dapat diwakili jauh lebih kaya daripada bidang datar baseline, termasuk batas keputusan yang melengkung dan berbelok mengikuti data. Inductive bias model ini adalah asumsi bahwa contoh yang jatuh pada wilayah ruang fitur yang sama cenderung memiliki label yang sama, dan bahwa keputusan yang baik dapat dibangun dari ambang ambang sederhana pada fitur tunggal yang digabungkan banyak kali. Biasnya jauh lebih lemah daripada Logistic Regression, sehingga model lebih fleksibel, sedangkan variansnya dikendalikan oleh rata rata banyak pohon.

Pemilihan model ini juga didasarkan pada karakteristik data. Hubungan fitur dan label pada data penelitian diduga kuat non-linear: label tambang berkaitan dengan gabungan kecerahan tinggi dan rasio hijau rendah sekaligus, bukan dengan satu fitur yang bergerak searah, dan label cuaca berkaitan dengan kecerahan dan kontras secara bersamaan. Karena jumlah fitur hanya 9 dan jumlah contoh 28.335, Random Forest dapat dilatih dengan biaya yang masih ringan, sementara sifat non-linearnya tepat untuk menguji kelemahan inductive bias baseline.

#### 6.2.3 Pelatihan dengan parameter awal, hasil, dan perbandingan awal

Random Forest dilatih dengan parameter awal sebagaimana dicatat pada Tabel 6.2, tanpa penyetelan, dengan class\_weight balanced\_subsample untuk menangani ketidakseimbangan di dalam tiap sampel bootstrap. Waktu latih yang tercatat adalah 330,75 detik. Hasilnya pada data validasi adalah F2 micro sebesar 0,7758, F2 macro sebesar 0,3560, dan recall micro sebesar 0,7544.

**Tabel 6.2. Parameter awal model advanced**

| **Parameter** | **Nilai** | **Keterangan** |
| --- | --- | --- |
| n\_estimators | 200 | Jumlah pohon pada tiap label |
| random\_state | 42 | Seed tetap agar hasil dapat diulang persis |
| class\_weight | balanced\_subsample | Bobot kelas seimbang di tiap sampel bootstrap |
| max\_depth | Tidak dibatasi | Pohon tumbuh sampai daun murni atau batas sampel |
| min\_samples\_leaf | 1 | Nilai baku |
| threshold | 0,5 | Tetap, sesuai protokol tahap ini |

Perbandingan awal kedua model pada data validasi dirangkum pada Tabel 6.3. Secara global model advanced lebih baik: F2 micro naik dari 0,6954 menjadi 0,7758, selisih 0,0804 poin. Kenaikan itu terutama datang dari label umum, misalnya primary naik dari 0,9027 menjadi 0,9841 dan clear dari 0,9094 menjadi 0,9490.

**Tabel 6.3. Perbandingan hasil baseline dan advanced per label pada validation set**

| **Label** | **Positif validasi** | **Baseline F2** | **Baseline recall** | **Advanced F2** | **Advanced recall** |
| --- | --- | --- | --- | --- | --- |
| agriculture | 1847 | 0,7134 | 0,7282 | 0,7194 | 0,7125 |
| artisinal\_mine | 51 | 0,2659 | 0,9020 | 0,3319 | 0,2941 |
| bare\_ground | 130 | 0,2703 | 0,7615 | 0,0379 | 0,0308 |
| blooming | 50 | 0,0787 | 0,8200 | 0,0000 | 0,0000 |
| blow\_down | 14 | 0,0206 | 0,7143 | 0,0000 | 0,0000 |
| clear | 4264 | 0,9094 | 0,9057 | 0,9490 | 0,9573 |
| cloudy | 314 | 0,7451 | 0,9459 | 0,6974 | 0,6752 |
| conventional\_mine | 15 | 0,0860 | 0,9333 | 0,0000 | 0,0000 |
| cultivation | 672 | 0,4743 | 0,6280 | 0,1320 | 0,1116 |
| habitation | 549 | 0,5591 | 0,7741 | 0,1317 | 0,1111 |
| haze | 404 | 0,6447 | 0,8713 | 0,5591 | 0,5272 |
| partly\_cloudy | 1089 | 0,7162 | 0,7282 | 0,7224 | 0,6979 |
| primary | 5618 | 0,9027 | 0,8838 | 0,9841 | 0,9877 |
| road | 1211 | 0,6847 | 0,7547 | 0,5080 | 0,4831 |
| selective\_logging | 51 | 0,0706 | 0,7255 | 0,0000 | 0,0000 |
| slash\_burn | 32 | 0,0591 | 0,7188 | 0,0000 | 0,0000 |
| water | 1111 | 0,5159 | 0,5968 | 0,2789 | 0,2439 |

Gambar 6.1 menyajikan perbandingan yang sama dalam bentuk grafik, sehingga label yang F2-nya jatuh ke nol pada model advanced mudah terlihat.

![Gambar 6.1. Perbandingan awal F2 baseline dan advanced per label pada data validasi](results/gambar/perbandingan-baseline-advanced.png)

Namun temuan terpenting dari perbandingan ini ada pada label langka. Pada threshold 0,5, F2 model advanced bernilai nol pada blow\_down, blooming, conventional\_mine, selective\_logging, dan slash\_burn, karena peluang kelas langka dari kumpulan pohon jarang melewati 0,5, dan recall artisinal\_mine turun dari 0,9020 menjadi 0,2941. Artinya model advanced lebih baik sebagai model keseluruhan, tetapi pada tahap ini baseline justru lebih dapat diandalkan untuk menangkap label inti aktivitas manusia yang menjadi fokus proyek. Perbandingan ini masih bersifat awal karena model advanced berjalan dengan parameter awal dan threshold kedua model sama sama tetap.

Kesimpulan tahap Model Design adalah kedua model pertama berhasil dilatih dan terdokumentasi beserta justifikasinya, dengan skor validasi baseline 0,6954 dan advanced 0,7758. Dua tuas perbaikan yang jelas untuk tahap berikutnya adalah threshold per label yang disetel pada data validasi dan fitur yang lebih kaya. Di atas keduanya, model deep learning yang membaca piksel secara langsung diharapkan membantu pola halus yang hilang dari 9 angka ringkasan warna dan tekstur. Data uji tetap belum disentuh dan disimpan untuk penilaian akhir.


#### 6.2.4 Tuning hyperparameter

Sesudah kedua model dilatih dengan parameter awal, tahap berikutnya adalah tuning hyperparameter, yaitu pencarian nilai hyperparameter yang lebih baik daripada nilai awal dengan cara yang sistematis. Protokol tuning pada penelitian ini dibuat ketat agar hasilnya dapat dipertanggungjawabkan. Pencarian hanya memakai data latih sebanyak 28.335 citra dengan cross-validation KFold 3 lipatan yang diacak memakai seed 42. Skor yang dioptimalkan adalah F2 micro multi-label, yaitu metrik utama proyek, yang dihitung dengan scorer khusus karena scikit-learn tidak menyediakannya langsung untuk keluaran multi-label. Model dengan parameter terbaik kemudian dilatih ulang pada seluruh data latih dan dinilai satu kali pada data validasi sebanyak 6.071 citra dengan threshold tetap 0,5, sama seperti penilaian parameter awal, sehingga perbandingan sebelum dan sesudah tuning bersifat setara. Data uji tidak dibaca sama sekali pada tahap ini. Seluruh pencarian dijalankan oleh skrip tuning\_model\_ml.py dan dirangkum pada notebook 04\_tuning\_baseline\_ml dan 04\_tuning\_advanced\_ml, dengan total waktu jalan 1.784,57 detik atau sekitar 29,7 menit.

Pada model baseline, pencarian dilakukan dengan GridSearchCV karena ruang pencariannya kecil: C dipilih dari 0,1; 0,5; 1,0; 5,0; dan 20,0, sedangkan class\_weight dipilih dari balanced dan tidak dipakai, sehingga ada 10 kombinasi yang semuanya dicoba. StandardScaler diletakkan di dalam Pipeline pencarian, sehingga scaler hanya di-fit pada bagian latih tiap lipatan dan tidak ada kebocoran informasi dari bagian validasi lipatan. Kombinasi terbaik adalah C sebesar 20,0 dengan class\_weight tidak dipakai, dengan skor cross-validation 0,7117. Waktu pencariannya 141,85 detik.

Pada model advanced, ruang pencariannya lebih besar sehingga dipakai pencarian acak. Delapan kandidat diambil dengan ParameterSampler memakai seed 42 dari ruang berikut: max\_depth dari tidak dibatasi, 10, 20, dan 30; min\_samples\_leaf dari 1, 2, dan 4; max\_features dari sqrt, log2, dan 1,0; serta class\_weight dari balanced\_subsample, balanced, dan tidak dipakai. Pada tahap pencarian, n\_estimators diturunkan menjadi 40 pohon dari 200 pohon, karena kalibrasi awal menunjukkan satu kali fit 50 pohon pada dua pertiga data latih membutuhkan 60 detik, sehingga pencarian dengan 200 pohon tidak akan selesai dalam waktu CPU yang wajar. Parameter terbaik dari tahap pencarian kemudian dilatih ulang dengan n\_estimators 200 pohon sebagai model final. Kandidat terbaik mempunyai skor cross-validation 0,8135, dengan waktu pencarian 984,49 detik dan waktu latih ulang 287,80 detik. Parameter terbaik kedua model dirangkum pada Tabel 6.4.

**Tabel 6.4. Parameter terbaik hasil tuning kedua model**

| **Model** | **Metode pencarian** | **Parameter terbaik** | **Skor CV (F2 micro)** |
| --- | --- | --- | --- |
| Logistic Regression | GridSearchCV, 10 kombinasi | C = 20,0; class\_weight = tidak dipakai (None) | 0,7117 |
| Random Forest | Pencarian acak, 8 kandidat | max\_depth = 30; min\_samples\_leaf = 2; max\_features = log2; class\_weight = balanced; n\_estimators final = 200 | 0,8135 |

Hasil penilaian pada data validasi sebelum dan sesudah tuning dirangkum pada Tabel 6.5.

Skor cross-validation kedelapan kandidat Random Forest ditunjukkan pada Gambar 6.2. Kandidat keenam yang terpilih unggul tipis dari kandidat kelima.

![Gambar 6.2. Skor cross-validation delapan kandidat Random Forest](results/gambar/cv-kandidat-random-forest.png) Model advanced membaik dengan jelas: F2 micro naik dari 0,7758 menjadi 0,8160, yaitu naik 0,0402 poin, dan kenaikan itu terjadi bersamaan pada F2 macro dan recall micro, sehingga perbaikan tidak hanya datang dari label yang umum. Model baseline juga naik pada metrik utama, dari 0,6954 menjadi 0,7158, tetapi pembacaan hasil baseline memerlukan catatan khusus yang ditulis pada paragraf sesudah tabel.

**Tabel 6.5. Skor data validasi sebelum dan sesudah tuning**

| **Model** | **F2 micro sebelum** | **F2 micro sesudah** | **F2 macro sebelum** | **F2 macro sesudah** | **Recall micro sebelum** | **Recall micro sesudah** |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0,6954 | 0,7158 | 0,4539 | 0,2762 | 0,8213 | 0,6867 |
| Random Forest | 0,7758 | 0,8160 | 0,3560 | 0,4933 | 0,7544 | 0,8316 |

Perubahan skor kedua model sebelum dan sesudah tuning divisualkan pada Gambar 6.3 dan Gambar 6.4. Pada baseline, kenaikan F2 micro berjalan berlawanan arah dengan penurunan F2 macro dan recall micro, sedangkan pada Random Forest ketiganya naik bersama.

![Gambar 6.3. Skor Logistic Regression pada data validasi sebelum dan sesudah tuning](results/gambar/tuning-baseline.png)

![Gambar 6.4. Skor Random Forest pada data validasi sebelum dan sesudah tuning](results/gambar/tuning-random-forest.png)

Catatan jujur untuk baseline adalah sebagai berikut. Parameter terbaik menurut skor cross-validation ternyata dicapai dengan melepas class\_weight balanced dan menaikkan C menjadi 20,0, yang berarti regularisasi diperlemah dan kelas mayoritas dibiarkan mendominasi. Akibatnya F2 micro memang naik, tetapi F2 macro turun tajam dari 0,4539 menjadi 0,2762 dan recall micro turun dari 0,8213 menjadi 0,6867. Penurunan F2 macro menunjukkan kinerja rata rata per label memburuk: model hasil tuning lebih jarang menebak label langka, sehingga ketepatannya pada label umum naik tetapi cakupannya pada label langka menyempit. Padahal label langka pada proyek ini justru memuat label inti aktivitas manusia seperti slash\_burn, selective\_logging, dan kedua label tambang, dan metrik F2 sendiri memberi bobot lebih besar pada recall. Dengan demikian hasil tuning baseline dibaca dua sisi: secara angka utama ia lebih baik daripada parameter awal, tetapi secara perilaku per label ia kurang setia pada tujuan proyek. Konfigurasi awal dengan class\_weight balanced tetap dipertahankan sebagai pembanding pada tahap evaluasi, dan temuan ini menjadi pelajaran bahwa fungsi skor tunggal pada pencarian hyperparameter dapat menggeser perilaku model ke arah yang tidak diinginkan bila tidak dibaca bersama metrik per label.

#### 6.2.5 Kontrol overfitting pada model advanced

Overfitting diperiksa dengan membandingkan skor F2 micro model pada data latih dengan skornya pada data validasi. Skor latih dihitung pada data yang dipakai melatih model yang sama, jadi angka itu tidak dibaca sebagai skor kinerja, melainkan hanya sebagai indikator selisih generalisasi: makin besar selisih antara skor latih dan skor validasi, makin kuat indikasi model menghafal data latih. Hasil perbandingan ini ditulis pada Tabel 6.6.

**Tabel 6.6. Perbandingan skor latih dan validasi untuk pemeriksaan overfitting**

| **Model** | **Keadaan** | **F2 micro latih** | **F2 micro validasi** | **Selisih** |
| --- | --- | --- | --- | --- |
| Random Forest | Sebelum tuning | 1,0000 | 0,7758 | 0,2242 |
| Random Forest | Sesudah tuning | 0,9760 | 0,8160 | 0,1600 |
| Logistic Regression | Sebelum tuning | 0,6963 | 0,6954 | 0,0009 |
| Logistic Regression | Sesudah tuning | 0,7120 | 0,7158 | -0,0039 |

Selisih skor latih dan validasi pada Random Forest sebelum dan sesudah tuning terlihat pada Gambar 6.5.

![Gambar 6.5. Kontrol overfitting Random Forest, skor data latih dibandingkan data validasi](results/gambar/kontrol-overfitting.png)

Random Forest dengan parameter awal menunjukkan overfitting yang nyata. Skor latihnya sempurna, yaitu 1,0000, sedangkan skor validasinya hanya 0,7758, sehingga selisihnya 0,2242. Keadaan ini sesuai dengan sifat parameter awalnya: kedalaman pohon tidak dibatasi dan min\_samples\_leaf bernilai 1, sehingga tiap pohon dapat tumbuh sampai menghafal contoh latihnya satu per satu. Sesudah tuning, skor latih turun menjadi 0,9760 dan skor validasi naik menjadi 0,8160, sehingga selisih menyempit menjadi 0,1600. Penyempitan ini datang dari parameter hasil pencarian itu sendiri, terutama max\_depth 30 yang membatasi kedalaman pohon dan min\_samples\_leaf 2 yang melarang daun berisi satu contoh, ditambah max\_features log2 yang memperkecil himpunan fitur pada tiap pemisahan. Artinya pada model ini tuning berperan ganda: menaikkan skor validasi sekaligus mengendalikan overfitting, tanpa perlu menambah data atau mengubah fitur.

Sebagai pembanding, Logistic Regression hampir tidak menunjukkan selisih pada kedua keadaan, yaitu 0,0009 sebelum tuning dan -0,0039 sesudah tuning, dengan tanda minus pada angka kedua yang berarti skor validasinya sedikit lebih tinggi daripada skor latihnya. Pola ini menegaskan perbedaan karakter kedua model: model linear mempunyai varians rendah dan masalah utamanya adalah underfitting, sedangkan Random Forest mempunyai kapasitas jauh lebih besar sehingga pengendalian kompleksitas menjadi bagian wajib dari pemakaiannya. Sisa selisih pada Random Forest hasil tuning masih tergolong besar dan dicatat apa adanya; penanganannya dilanjutkan pada model deep learning yang memang membaca masukan jauh lebih kaya, dengan regularisasi yang dirancang sejak awal sebagaimana ditulis pada subbab 6.3.

### 6.3 Model Deep Learning: ResNet50

#### 6.3.1 Pilihan model deep learning

Model ketiga yang dirancang pada penelitian ini adalah ResNet50 dengan transfer learning, diimplementasikan dengan PyTorch melalui pustaka torchvision. Pilihan ini diambil karena tiga alasan. Pertama, data latih proyek berjumlah 28.335 citra dari total 40.478 citra bersih, dan jumlah itu tergolong kecil untuk melatih jaringan konvolusi dalam dari nol, apalagi labelnya sangat tidak seimbang dengan label paling langka hanya muncul pada sekitar 0,24 persen citra. Jaringan yang dilatih dari nol pada keadaan seperti itu akan mudah overfit dan membutuhkan waktu latih jauh lebih lama untuk mencapai kualitas fitur yang sama. Kedua, fitur yang sudah dipelajari ResNet50 dari ImageNet, yaitu kumpulan 1,28 juta citra berlabel 1.000 kelas, relevan untuk citra satelit: detektor tepi, tekstur, pola warna, dan bentuk bertingkat yang dimilikinya sejenis dengan pola tekstur tajuk pohon, petak lahan, garis jalan, dan permukaan air, sehingga fitur tingkat rendah sampai menengah itu dapat dipakai ulang dan yang perlu dipelajari khusus hanyalah kepala klasifikasinya. Ketiga, koneksi residu pada ResNet memecahkan masalah gradien yang menghilang pada jaringan dalam melalui jalur pintas, sehingga jaringan 50 lapis tetap dapat dioptimasi dan menghasilkan hierarki fitur yang lebih kaya daripada jaringan konvolusi dangkal tanpa harus merancang arsitektur sendiri.

Dua alternatif dipertimbangkan dan tidak dipilih. Jaringan konvolusi kecil yang dirancang sendiri berisiko underfit pada pola tutupan lahan yang beragam dan tidak memanfaatkan pengetahuan visual yang sudah tersedia, sedangkan melatih ResNet50 dari nol tidak didukung oleh jumlah data dan waktu yang ada. Alasan lain yang tidak kalah penting adalah keterbatasan dua model sebelumnya: keduanya hanya menerima 9 angka ringkasan warna dan tekstur dari tiap citra, sehingga pola halus seperti bekas bakar dan celah tebangan hilang sebelum model bekerja. Model deep learning membaca piksel citra secara langsung, dan di situlah harapan perbaikan untuk label langka diletakkan.

#### 6.3.2 Arsitektur model

Arsitektur model tersusun dari empat bagian sebagaimana dirangkum pada Tabel 6.7. Bagian pertama adalah backbone ResNet50 berbobot awal IMAGENET1K\_V2 tanpa lapisan klasifikasi aslinya. Pada tahap awal seluruh backbone dibekukan, artinya parameternya tidak diperbarui selama training dan ia hanya berfungsi sebagai pengekstrak fitur tetap. Bagian kedua adalah Global Average Pooling yang sudah menjadi bagian ujung ResNet50, yang merata ratakan peta fitur terakhir menjadi satu vektor 2.048 dimensi untuk tiap citra tanpa menambah parameter. Bagian ketiga adalah Dropout dengan peluang 0,3 sebagai regularisasi ringan sebelum lapisan klasifikasi. Bagian keempat adalah lapisan Linear dengan 17 unit keluaran, satu unit untuk setiap label, yang menggantikan kepala klasifikasi ImageNet. Fungsi sigmoid tidak diletakkan sebagai lapisan tersendiri karena fungsi loss BCEWithLogitsLoss sudah menggabungkannya di dalam perhitungan loss dengan cara yang lebih stabil secara numerik, sedangkan pada saat prediksi sigmoid diterapkan secara eksplisit pada keluaran linear. Susunan ini sesuai dengan sifat tugas multi-label, di mana setiap label diputuskan ada atau tidak secara bebas dan bukan saling meniadakan seperti pada klasifikasi multi-kelas.

**Tabel 6.7. Susunan arsitektur dan jumlah parameter model deep learning**

| **Komponen** | **Bentuk atau nilai** | **Jumlah parameter** | **Keterangan** |
| --- | --- | --- | --- |
| Backbone ResNet50 | Bobot IMAGENET1K\_V2, tanpa kepala asli | 23.508.032 | Dibekukan pada tahap awal, tidak dilatih |
| Global Average Pooling | Vektor 2.048 dimensi | 0 | Merata ratakan peta fitur terakhir |
| Dropout | Peluang 0,3 | 0 | Regularisasi sebelum lapisan klasifikasi |
| Lapisan Linear (kepala baru) | 2.048 menuju 17 unit | 34.833 | Satu unit untuk setiap label |
| Total model | ResNet50 dengan kepala 17 label | 23.542.865 | Yang dilatih hanya kepala baru sebanyak 34.833 parameter |

Jumlah parameter pada tabel itu bukan sekadar hitungan di atas kertas. Kepala baru dihitung dari struktur lapisannya, yaitu 2.048 dikali 17 bobot ditambah 17 bias, yang menghasilkan 34.833 parameter, dan angka total model 23.542.865 diperoleh dari penjumlahan parameter backbone tanpa kepala dan kepala baru. Kedua angka ini kemudian diverifikasi dari model yang benar benar dibangun pada saat sanity check di Google Colab, dan hasilnya cocok persis, sebagaimana dilaporkan pada subbab 6.3.5.

Inductive bias jaringan konvolusi yang dimanfaatkan pada rancangan ini ada empat. Pertama lokalitas, yaitu filter kecil membaca pola pada lingkungan piksel terdekat, yang sesuai dengan sifat jejak aktivitas di permukaan lahan yang bersifat lokal seperti bekas bakar, petak terbuka, dan garis jalan. Kedua hierarki fitur, yaitu lapisan awal menangkap tepi dan tekstur sedangkan lapisan yang lebih dalam menangkap susunan yang lebih abstrak. Ketiga invariansi translasi, yaitu pola yang sama tetap dikenali di posisi mana pun pada citra karena filter yang sama digeser ke seluruh citra dan pooling merangkum hasilnya. Keempat pembagian bobot, yang membuat jumlah parameter jauh lebih kecil daripada jaringan terhubung penuh yang membaca piksel satu per satu.

#### 6.3.3 Preprocessing dan augmentasi untuk deep learning

Masukan model berukuran 224 kali 224 kali 3. Citra asli proyek berukuran 256 kali 256 piksel dalam format JPG tiga kanal, sehingga setiap citra diubah ukurannya menjadi 224 kali 224 piksel. Ukuran itu adalah ukuran standar masukan ResNet50 dari masa latihnya di ImageNet, sehingga bobot awal dipakai pada resolusi yang sesuai, dan pengecilan ukuran ini sekaligus mengurangi beban hitung. Sesudah diubah ukurannya, citra dinormalisasi dengan nilai mean dan standar deviasi ImageNet, yaitu mean 0,485; 0,456; dan 0,406 serta standar deviasi 0,229; 0,224; dan 0,225 untuk kanal merah, hijau, dan biru. Normalisasi ini wajib mengikuti statistik ImageNet karena backbone berbobot awal mengharapkan masukan yang diskalakan dengan cara yang sama seperti saat ia dilatih; pemakaian statistik lain akan menggeser distribusi masukan dan merusak fitur awal yang justru ingin dipakai ulang.

Augmentasi hanya diterapkan pada data latih. Bentuknya adalah flip horizontal, flip vertikal, rotasi acak sampai 15 derajat, dan color jitter ringan sebesar 0,2 untuk kecerahan, kontras, dan saturasi. Flip vertikal aman dipakai pada citra satelit karena citra tampak atas tidak mempunyai arah atas yang baku, berbeda dengan foto biasa. Augmentasi memperbanyak variasi citra latih tanpa mengumpulkan data baru dan merupakan salah satu pengendalian overfitting pada model ini, melengkapi pembekuan backbone dan Dropout. Data validasi dan data uji tidak diberi augmentasi sama sekali, hanya diubah ukurannya dan dinormalisasi, supaya skor penilaian mencerminkan kinerja pada citra asli. Label dibaca dari kolom tags pada berkas split dan diubah menjadi vektor multi-hot 17 dimensi mengikuti urutan label tetap proyek. Data uji tidak dibaca pada tahap perancangan dan pemeriksaan awal ini.

#### 6.3.5 Training awal sebagai sanity check

Sebelum training penuh dilakukan, rancangan model diperiksa melalui training awal berskala kecil yang disebut sanity check. Pemeriksaan ini dijalankan pada 3 Desember 2026 di Google Colab dengan runtime GPU Tesla T4, memakai PyTorch versi 2.14.1+cu130 dengan CUDA tersedia dan device yang terpakai adalah cuda. Notebook Colab yang dipakai dapat dibuka pada alamat https://colab.research.google.com/drive/1lkPV\_5Zg4Gxz2ZnPOFgFfpLLyN1M5tCV dan hasil lengkapnya tersimpan pada berkas hasil\_deep\_learning\_sanity.json, sedangkan rancangan dan sel kodenya berada pada notebook 04\_deep\_learning\_design. Konfigurasi pemeriksaannya adalah subset 512 citra latih, 1 epoch, ukuran batch 32 sehingga terdapat 16 batch, fungsi loss BCEWithLogitsLoss, dan optimizer Adam dengan learning rate 0,001. Seluruh rangkaian berjalan dalam waktu 7,0 detik tanpa error.

Dua hal dibuktikan oleh pemeriksaan ini. Pertama, jumlah parameter yang terbaca dari model yang dibangun adalah 23.542.865 parameter secara total dan 34.833 parameter yang terlatih, cocok persis dengan hitungan rancangan pada subbab 6.3.2, dan kesesuaian itu menegaskan bahwa backbone benar benar beku dan hanya kepala baru yang belajar. Kedua, nilai loss menurun selama training berjalan, dari 0,7013 pada batch pertama menjadi 0,2757 pada batch terakhir, sebagaimana dirinci pada Tabel 6.8. Loss tidak turun pada setiap langkah karena urutan batch diacak dan augmentasi aktif pada data latih, tetapi arah keseluruhannya menurun dengan jelas.

**Tabel 6.8. Nilai loss pada setiap batch dalam sanity check**

| **Batch** | **Loss** |
| --- | --- |
| Batch 1 | 0,7013 |
| Batch 2 | 0,6024 |
| Batch 3 | 0,5301 |
| Batch 4 | 0,4647 |
| Batch 5 | 0,3971 |
| Batch 6 | 0,3762 |
| Batch 7 | 0,3219 |
| Batch 8 | 0,3435 |
| Batch 9 | 0,3167 |
| Batch 10 | 0,3093 |
| Batch 11 | 0,3398 |
| Batch 12 | 0,2683 |
| Batch 13 | 0,2523 |
| Batch 14 | 0,2700 |
| Batch 15 | 0,3535 |
| Batch 16 | 0,2757 |

Kriteria kelulusan sanity check yang ditetapkan sejak awal ada dua, yaitu kode berjalan tanpa error dan loss pada batch terakhir lebih kecil daripada loss pada batch pertama. Kedua kriteria itu terpenuhi, sehingga rancangan model dinyatakan lolos pemeriksaan awal dan siap masuk training penuh. Skor F2 tidak dilaporkan dari pemeriksaan ini karena tujuannya hanya memeriksa kebenaran pipa training, bukan menilai kemampuan model; menilai model dari 512 citra yang dilatih satu epoch akan menghasilkan angka yang menyesatkan. Training penuh sendiri belum dijalankan pada tahap ini dan menjadi pekerjaan tahap optimasi berikutnya, dengan pola backbone tetap beku pada epoch awal lalu sebagian blok terakhir dibuka dengan learning rate lebih kecil, dipantau memakai F2 micro pada data validasi.

Dengan selesainya tahap ini, keadaan proyek adalah sebagai berikut. Model advanced hasil tuning mempunyai F2 micro validasi 0,8160 dan menjadi model klasik terbaik sementara, dengan overfitting yang sudah jauh berkurang dibandingkan parameter awalnya. Model baseline hasil tuning naik pada metrik utama tetapi membawa catatan perilaku per label yang harus dibaca pada tahap evaluasi. Model deep learning selesai dirancang dan lolos pemeriksaan awal di GPU. Data uji tetap belum disentuh dan tetap disimpan untuk penilaian akhir ketiga model secara bersamaan.

#### 6.3.6 Pelatihan penuh dan penyetelan threshold

Pelatihan penuh dijalankan di Google Colab pada 7 Desember 2026 memakai akun dengan GPU Tesla T4, dan rangkaiannya ditulis pada notebook 05_deep_learning_training. Berbeda dengan sanity check yang hanya memeriksa pipa, pelatihan ini memakai seluruh data latih dan berjalan dalam tiga langkah yang berurutan.

Langkah pertama melatih kepala klasifikasi saja dengan backbone tetap beku. Fitur dari backbone diekstrak satu kali untuk seluruh citra latih dan validasi, lalu kepala dilatih selama 20 epoch. Skor F2 micro validasi naik dari 0,7868 pada epoch pertama dan mencapai nilai terbaiknya 0,8539 pada epoch ke 16. Langkah kedua adalah fine-tuning, yaitu membuka blok terakhir backbone, yaitu layer4, beserta kepala klasifikasi, lalu melatih keduanya selama 3 epoch dengan learning rate yang jauh lebih kecil, 0,0001. Jumlah parameter yang dilatih pada langkah ini adalah 14.999.569. Skor validasi naik pada setiap epoch, dari 0,8670 menjadi 0,8766 dan berakhir pada 0,8782. Langkah ketiga menyetel threshold untuk tiap label secara terpisah pada data validasi, dengan menyapu nilai 0,05 sampai 0,95 dan mengambil nilai yang memberi F2 tertinggi untuk label tersebut. Dengan threshold yang disetel itu, F2 micro validasi menjadi 0,9064 dan F2 macro menjadi 0,6742.

Hasil per label pada langkah ketiga menunjukkan pola yang tidak rata. Label inti terbantu dengan jelas: artisinal_mine mencapai F2 0,9057 dan conventional_mine 0,6000. Selective_logging mencapai 0,4299 dan slash_burn 0,2632 dengan recall 0,4688, yang berarti sekitar 15 dari 32 contoh positifnya tertangkap, sesudah threshold-nya diturunkan sampai 0,05 karena kami memang lebih memilih model yang berani menebak pada label bekas bakar. Satu label gagal total, yaitu blow_down dengan F2 0, karena hanya ada 14 contoh positif di validasi dan polanya paling sulit dibedakan dari tutupan di sekitarnya. Perlu dicatat bahwa skor langkah ketiga ini disetel dan dinilai pada data validasi yang sama, jadi sifatnya adalah gambaran arah. Nilai yang sahih untuk model ini adalah nilai pada data uji dengan threshold yang sudah dibekukan, yang dilaporkan pada subbab 6.4.

<a id="64-evaluasi-akhir-pada-data-uji"></a>
### 6.4 Evaluasi akhir pada data uji

Data uji dibuka pertama kali pada 9 Desember 2026, sesudah seluruh keputusan pemodelan selesai diambil. Ketiga model dinilai satu kali pada 6.072 citra uji dengan aturan yang sudah dibekukan sebelumnya. Dua model machine learning dilatih ulang pada seluruh data latih memakai parameter terbaik hasil tuning, lalu dinilai dengan threshold tetap 0,5. ResNet50 dinilai di Google Colab memakai model terbaik hasil pelatihan penuh dan threshold per label dari Tahap 4, tanpa penyetelan apa pun pada data uji. Hasil globalnya dirangkum pada Tabel 6.9.

**Tabel 6.9. Hasil akhir ketiga model pada data uji**

| **Model** | **F2 micro** | **F2 macro** | **Recall micro** |
| --- | --- | --- | --- |
| Logistic Regression sesudah tuning | 0.7134 | 0.2725 | 0.6836 |
| Random Forest sesudah tuning | 0.8207 | 0.5055 | 0.8373 |
| ResNet50 dengan threshold beku | 0.9044 | 0.6596 | - |

Dua model machine learning memperoleh hasil yang sangat dekat dengan angka validasinya, yaitu 0,7158 untuk Logistic Regression dan 0,8160 untuk Random Forest, sehingga tidak ada penurunan yang mengagetkan ketika model berpindah ke data yang belum pernah dilihat. ResNet50 memperoleh F2 micro 0,9044 dan dengan itu melewati target proyek sebesar 0,87 pada penilaian resminya. Sebagai pembanding, bila threshold ResNet50 diseragamkan pada 0,5, skornya adalah 0,8764. Angka itu menunjukkan dua hal sekaligus: modelnya sendiri sudah berada di atas target dan di atas kedua model lain, dan penyetelan threshold per label memberi tambahan sekitar 0,028 poin di atasnya.

Perbandingan ketiga model terhadap target proyek ditunjukkan pada Gambar 6.6. Hanya ResNet50 yang melewati garis target 0,87.

![Gambar 6.6. Perbandingan F2 micro ketiga model pada data uji](results/gambar/perbandingan-f2-data-uji.png)

Hasil per label pada data uji disajikan pada Tabel 6.10. Polanya meneruskan apa yang terlihat pada validasi. Label yang umum dan berpola jelas, seperti primary, clear, dan partly_cloudy, hampir sempurna pada ResNet50. Pada label inti aktivitas manusia hasilnya terbagi dua. Artisinal_mine mencapai F2 0,7854 dengan recall 0,8039 dan conventional_mine mencapai 0,6944 dengan recall 0,6667, keduanya jauh di atas capaian dua model klasik pada label yang sama. Selective_logging dan slash_burn tetap lemah dengan F2 0,3571 dan 0,2465, walaupun recall slash_burn sebesar 0,4516 menunjukkan model masih menangkap hampir separuh contohnya. Blow_down kembali bernilai nol: dari 15 contoh positif pada data uji tidak ada satu pun yang terdeteksi, sama seperti pada validasi.

**Tabel 6.10. Hasil per label pada data uji**

| **Label** | **Positif uji** | **LR F2** | **RF F2** | **ResNet50 F2** | **ResNet50 recall** |
| --- | --- | --- | --- | --- | --- |
| agriculture | 1847 | 0.5387 | 0.7936 | 0.8839 | 0.9524 |
| artisinal_mine | 51 | 0.2511 | 0.5166 | 0.7854 | 0.8039 |
| bare_ground | 129 | 0.0000 | 0.2346 | 0.3913 | 0.4884 |
| blooming | 50 | 0.0000 | 0.1688 | 0.2830 | 0.3600 |
| blow_down | 15 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| clear | 4265 | 0.9452 | 0.9369 | 0.9758 | 0.9892 |
| cloudy | 313 | 0.6149 | 0.7683 | 0.8587 | 0.9201 |
| conventional_mine | 15 | 0.0820 | 0.2817 | 0.6944 | 0.6667 |
| cultivation | 671 | 0.0110 | 0.4477 | 0.6533 | 0.8420 |
| habitation | 549 | 0.0372 | 0.5081 | 0.7416 | 0.7705 |
| haze | 405 | 0.1097 | 0.7077 | 0.7626 | 0.8691 |
| partly_cloudy | 1089 | 0.5374 | 0.7968 | 0.9410 | 0.9725 |
| primary | 5633 | 0.9802 | 0.9678 | 0.9902 | 0.9964 |
| road | 1210 | 0.3398 | 0.6867 | 0.8545 | 0.9132 |
| selective_logging | 51 | 0.0000 | 0.1025 | 0.3571 | 0.4118 |
| slash_burn | 31 | 0.0000 | 0.1515 | 0.2465 | 0.4516 |
| water | 1112 | 0.1850 | 0.5240 | 0.7939 | 0.8327 |

Recall ResNet50 untuk seluruh label pada data uji disajikan pada Gambar 6.7, dengan label inti aktivitas manusia ditandai warna merah.

![Gambar 6.7. Recall ResNet50 per label pada data uji](results/gambar/recall-per-label-resnet50.png)

Kelemahan pada label langka itu bukan kejutan yang muncul di data uji, melainkan pola yang sama sejak validasi, dan penyebabnya dapat ditunjuk dengan cukup jelas. Contoh positifnya memang sangat sedikit, hanya 15 sampai 51 citra pada data uji untuk label inti dan blow_down, dan pola visualnya halus pada resolusi 3,7 meter per piksel: celah tebangan selektif dan bekas bakar kecil mudah tertutup oleh tutupan lahan di sekitarnya. Dengan keadaan itu, keluaran model pada penelitian ini memang paling tepat diposisikan sebagai skrining awal yang menandai citra yang patut diperiksa lebih lanjut, bukan sebagai penentuan akhir bahwa suatu aktivitas benar benar terjadi.

<a id="bab-7-penutup"></a>
## Bab 7 Penutup

### 7.1 Kesimpulan

Penelitian ini membangun dan membandingkan tiga model untuk mengklasifikasikan 17 label tutupan lahan dan aktivitas manusia pada citra satelit hutan tropis Amazon, dengan penekanan pada empat label inti penyebab deforestasi. Seluruh pekerjaan mengikuti satu protokol yang sama: data dibagi menjadi latih, validasi, dan uji dengan stratifikasi multi-label, penyetelan hanya memakai data validasi, dan data uji dibuka satu kali pada penilaian akhir.

Berdasarkan hasil pada data uji, kesimpulan yang dapat ditarik adalah sebagai berikut. Pertama, model deep learning ResNet50 dengan transfer learning adalah model terbaik pada penelitian ini dengan F2 micro 0,9044, melewati target proyek sebesar 0,87. Kedua, jenjang kerumitan model memang terbayar: Logistic Regression memperoleh 0,7134, Random Forest memperoleh 0,8207, dan ResNet50 memperoleh 0,9044 pada data dan protokol yang sama, sehingga membaca citra secara langsung memberi kenaikan yang jelas dibandingkan bekerja dari 9 fitur ringkasan warna dan tekstur. Ketiga, tuning hyperparameter membantu model advanced secara nyata, menaikkan F2 validasi Random Forest dari 0,7758 menjadi 0,8160 sekaligus mengurangi overfitting-nya, sedangkan pada baseline tuning menaikkan metrik utama tetapi mengorbankan cakupan label langka, yang menunjukkan skor tunggal tidak cukup untuk menilai hasil penyetelan. Keempat, penyetelan threshold per label pada data validasi memberi tambahan hasil yang nyata pada model deep learning, dari 0,8764 menjadi 0,9044 pada data uji. Kelima, label langka tetap menjadi titik lemah yang konsisten di semua model dan semua tahap: blow_down tidak terdeteksi sama sekali, sedangkan slash_burn dan selective_logging tertangkap sebagian saja, karena contohnya sedikit dan pola visualnya halus pada resolusi citra yang tersedia.

Satu batasan perlu dinyatakan dengan jelas. Label pada dataset ini menyatakan keadaan dan jejak yang terlihat pada satu citra bertanggal, bukan perubahan hutan dari waktu ke waktu. Karena itu keluaran model penelitian ini adalah skrining awal untuk menandai citra yang patut diperiksa, dan penentuan deforestasi yang sesungguhnya tetap memerlukan citra pembanding atau data temporal dari sumber seperti peta perubahan hutan tahunan.

### 7.2 Saran

Beberapa hal dapat dikerjakan untuk mengembangkan penelitian ini. Model terbaik yang dihasilkan sudah dipakai pada demo berbasis Streamlit, sehingga cara kerjanya dapat dicoba langsung dengan mengunggah citra satelit dan melihat label beserta peluangnya. Untuk menaikkan kinerja label langka, arah yang paling masuk akal adalah menambah contoh latih untuk label tersebut atau memakai pendekatan yang memang dirancang untuk ketidakseimbangan ekstrem, karena penyetelan threshold saja terbukti tidak cukup untuk label seperti blow_down. Penerapan pada hutan Indonesia memerlukan pelabelan data lokal terlebih dahulu, sebab model dilatih pada bentang Amazon dengan sensor dan resolusi tertentu, dan hasilnya pada wilayah lain tidak dapat diklaim tanpa pengujian berlabel di wilayah tersebut. Terakhir, penelitian lanjutan yang membandingkan dua waktu pemotretan pada lokasi yang sama akan menjawab pertanyaan yang tidak dapat dijawab penelitian ini, yaitu perubahan hutan yang sesungguhnya.

<a id="demo-model"></a>
## Demo Model

Model ResNet50 final dibungkus menjadi aplikasi demo berbasis Streamlit di folder `demo/`, supaya hasilnya bisa dicoba langsung tanpa membuka notebook. Satu citra dipilih atau diunggah, model membacanya, lalu halaman menampilkan label yang terdeteksi dalam bahasa Indonesia beserta keyakinannya dalam persen, seberapa kuat indikasi aktivitas manusianya, dan perbandingan dengan label sebenarnya bila citranya berasal dari dataset.

Sumber citra yang tersedia di dalam demo ada empat macam. Contoh dari data uji yang label sebenarnya diketahui, citra acak dari data uji, citra satelit Indonesia, dan unggahan citra sendiri. Untuk Indonesia, selain dua citra NASA berskala wilayah besar, demo ini juga memuat empat ubin Sentinel-2 di atas Kalimantan Tengah yang dipotong 256 x 256 piksel pada resolusi 10 meter per piksel, sebanding dengan ukuran citra latih Planet. Citra Indonesia tidak punya label sebenarnya, jadi hasil model di atasnya murni untuk mencoba dan tidak dinilai benar atau salahnya.

Aplikasi ini sudah tayang online dan bisa dibuka di https://deteksi-deforestasi-sdg15.streamlit.app. File modelnya tidak ikut di repository ini karena ukurannya sekitar 90 MB, jadi ditaruh di Hugging Face pada https://huggingface.co/cla1roo/deteksi-deforestasi-resnet50 dan aplikasi mengunduhnya otomatis saat pertama kali dibuka.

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
| Demo Streamlit | Selesai dan sudah tayang | Aplikasi demo memakai model ResNet50 final dan bisa dibuka di https://deteksi-deforestasi-sdg15.streamlit.app. File modelnya ditaruh di Hugging Face dan diunduh aplikasi saat pertama dibuka |
| Presentasi penutup | Berikutnya | Presentasi proyek akhir di Minggu 16 |

Posisi proyek saat ini: seluruh pemodelan, evaluasi, dan laporan akhir sudah tuntas, dan model terbaiknya jelas ResNet50. Demo Streamlit juga sudah tayang online. Yang tersisa tinggal video pembahasan dan presentasi penutup.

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
    ├── hasil_*.json                                          # berkas hasil resmi tiap tahap pemodelan dan evaluasi
    ├── Laporan_Akhir.md                                      # laporan akhir lengkap dalam format markdown
    └── Laporan_Akhir.pdf                                     # laporan akhir lengkap dalam format PDF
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

Hansen, M. C., Potapov, P. V., Moore, R., Hancher, M., Turubanova, S. A., Tyukavina, A., Thau, D., Stehman, S. V., Goetz, S. J., Loveland, T. R., Kommareddy, A., Egorov, A., Chini, L., Justice, C. O., dan Townshend, J. R. G. (2013). High-resolution global maps of 21st-century forest cover change. Science, 342(6160), 850-853. https://doi.org/10.1126/science.1244693

He, K., Zhang, X., Ren, S., dan Sun, J. (2016). Deep residual learning for image recognition. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 770-778.

Ji, J., Jing, W., Chen, G., Lin, J., dan Song, H. (2020). Multi-label remote sensing image classification with latent semantic dependencies. Remote Sensing, 12(7), 1110. https://doi.org/10.3390/rs12071110

Kaggle. (2017). Planet: Understanding the Amazon from Space. https://www.kaggle.com/c/planet-understanding-the-amazon-from-space

Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Kopf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., Bai, J., dan Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning library. Advances in Neural Information Processing Systems, 32.

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., dan Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825-2830.
