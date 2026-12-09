**BAB 6 MODEL DESIGN**

**6.1 Model Baseline: Logistic Regression**

**6.1.1 Pilihan model dan teori**

Model pertama yang dilatih pada penelitian ini adalah Logistic Regression sebagai baseline. Untuk setiap label, model ini menghitung kombinasi linear dari fitur masukan, kemudian mengubahnya menjadi peluang antara 0 dan 1 dengan fungsi sigmoid. Label dinyatakan ada pada suatu citra bila peluangnya mencapai threshold 0,5. Karena tugas penelitian ini adalah klasifikasi multi-label dengan 17 label, model dilatih dengan pola one-vs-rest, yaitu 17 model biner yang berdiri sendiri dan digabungkan oleh MultiOutputClassifier, masing masing menjawab ada atau tidaknya satu label.

Logistic Regression dipilih sebagai baseline karena tiga sifatnya. Pertama, ia adalah model terlatih paling sederhana yang wajar untuk klasifikasi, sehingga model yang lebih rumit sesudahnya memiliki tolok ukur yang jelas. Kedua, ia cepat dilatih pada data latih yang berjumlah 28.335 contoh, sehingga seluruh pipa kerja dapat diperiksa ujung ke ujung dalam waktu singkat. Ketiga, perilakunya mudah dijelaskan karena arah dan besar pengaruh tiap fitur terhadap peluang label dapat dibaca dari koefisiennya.

**6.1.2 Alasan pemilihan, hypothesis space, dan inductive bias**

Pemilihan model ini didasarkan pada karakteristik data penelitian. Fitur masukannya numerik dan sedikit, yaitu 9 fitur warna dan tekstur hasil ekstraksi, dan model linear memang dirancang untuk masukan numerik seperti itu. Tugasnya multi-label dengan rata rata 2,87 label per citra, sehingga diperlukan 17 keputusan biner yang dipenuhi langsung oleh pola one-vs-rest. Labelnya sangat tidak seimbang dengan rasio sekitar 383 banding 1, sehingga dipakai class\_weight balanced yang memberi bobot lebih besar pada kelas positif yang langka di tiap masalah biner. Fitur juga diskalakan dengan StandardScaler yang di-fit hanya pada data training, agar fitur berskala besar tidak mendominasi perhitungan.

Hypothesis space Logistic Regression adalah himpunan semua fungsi berbentuk sigmoid dari kombinasi linear fitur. Batas keputusan yang dihasilkannya selalu berupa garis lurus atau bidang datar di ruang fitur. Inductive bias model ini adalah asumsi bahwa hubungan antara fitur dan log-odds label bersifat linear dan monoton: bila nilai suatu fitur naik, peluang label berubah searah secara konsisten di seluruh rentang nilai. Bias yang kuat ini membuat model berisiko underfitting pada pola yang melengkung atau merupakan hasil interaksi antar fitur, misalnya label tambang yang baru muncul bila kecerahan tinggi dan rasio hijau rendah terjadi sekaligus. Sebagai gantinya variansnya rendah, sehingga hasil latihnya stabil.

**6.1.3 Pelatihan dan hyperparameter**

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

**6.1.4 Hasil pada validation set**

Hasil baseline pada data validasi adalah F2 micro sebesar 0,6954, F2 macro sebesar 0,4539, dan recall micro sebesar 0,8213. Angka F2 micro ini menjadi tolok ukur awal proyek: model berikutnya harus melampauinya agar dapat disebut lebih baik. Hasil per label dirangkum bersama hasil model advanced pada Tabel 6.3 di subbab 6.2.3.

**6.1.5 Pembahasan hasil baseline**

Pola hasil per label menunjukkan dua hal. Pada label yang umum dan berpola warna jelas, seperti clear dan primary, baseline sudah bekerja baik dengan F2 di atas 0,90. Pada label langka, pengaruh class\_weight balanced terlihat jelas: recall label inti aktivitas manusia tinggi, yaitu artisinal\_mine 0,9020, conventional\_mine 0,9333, selective\_logging 0,7255, slash\_burn 0,7188, dan blow\_down 0,7143, tetapi F2-nya rendah karena presisinya kecil, artinya model banyak menebak label langka pada citra yang sebenarnya tidak memilikinya. Dengan kata lain baseline berani menangkap label langka tetapi kurang tepat. Keadaan ini wajar untuk 9 fitur ringkasan: perbedaan kasar seperti lahan terbuka lawan hutan tertangkap, sedangkan pola halus sulit dipisahkan hanya dari ringkasan warna.

**6.2 Model Advanced: Random Forest**

**6.2.1 Pilihan model, teori, keunggulan, dan kelemahan**

Model kedua yang dilatih adalah Random Forest sebagai model advanced. Model ini merupakan gabungan dari banyak pohon keputusan, yang masing masing dilatih pada sampel bootstrap dari data latih dan pada tiap pemisahan hanya mempertimbangkan sebagian fitur yang dipilih secara acak. Keputusan akhir diambil dari rata rata peluang seluruh pohon. Seperti baseline, model ini dilatih dengan pola one-vs-rest untuk 17 label.

Keunggulan Random Forest adalah kemampuannya menangkap hubungan non-linear dan interaksi antar fitur yang tidak dapat diwakili garis lurus, ketahanannya terhadap fitur yang berisik karena keputusan diambil oleh banyak pohon, tidak menuntut scaling fitur, dan tersedianya ukuran kepentingan fitur. Kelemahannya adalah waktu latih dan ukuran model yang jauh lebih besar daripada Logistic Regression, peluang keluaran yang berupa proporsi suara pohon sehingga kurang terkalibrasi, dan ketidakmampuannya mengekstrapolasi di luar rentang nilai fitur yang pernah dilihat saat pelatihan.

**6.2.2 Hypothesis space dan inductive bias**

Hypothesis space Random Forest adalah himpunan fungsi yang dibentuk oleh gabungan banyak pohon keputusan: ruang fitur dipotong potong oleh ambang ambang pada fitur, tiap potongan diberi nilai peluang, dan hasil akhir adalah rata rata dari ratusan pohon. Bentuk fungsi yang dapat diwakili jauh lebih kaya daripada bidang datar baseline, termasuk batas keputusan yang melengkung dan berbelok mengikuti data. Inductive bias model ini adalah asumsi bahwa contoh yang jatuh pada wilayah ruang fitur yang sama cenderung memiliki label yang sama, dan bahwa keputusan yang baik dapat dibangun dari ambang ambang sederhana pada fitur tunggal yang digabungkan banyak kali. Biasnya jauh lebih lemah daripada Logistic Regression, sehingga model lebih fleksibel, sedangkan variansnya dikendalikan oleh rata rata banyak pohon.

Pemilihan model ini juga didasarkan pada karakteristik data. Hubungan fitur dan label pada data penelitian diduga kuat non-linear: label tambang berkaitan dengan gabungan kecerahan tinggi dan rasio hijau rendah sekaligus, bukan dengan satu fitur yang bergerak searah, dan label cuaca berkaitan dengan kecerahan dan kontras secara bersamaan. Karena jumlah fitur hanya 9 dan jumlah contoh 28.335, Random Forest dapat dilatih dengan biaya yang masih ringan, sementara sifat non-linearnya tepat untuk menguji kelemahan inductive bias baseline.

**6.2.3 Pelatihan dengan parameter awal, hasil, dan perbandingan awal**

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

Namun temuan terpenting dari perbandingan ini ada pada label langka. Pada threshold 0,5, F2 model advanced bernilai nol pada blow\_down, blooming, conventional\_mine, selective\_logging, dan slash\_burn, karena peluang kelas langka dari kumpulan pohon jarang melewati 0,5, dan recall artisinal\_mine turun dari 0,9020 menjadi 0,2941. Artinya model advanced lebih baik sebagai model keseluruhan, tetapi pada tahap ini baseline justru lebih dapat diandalkan untuk menangkap label inti aktivitas manusia yang menjadi fokus proyek. Perbandingan ini masih bersifat awal karena model advanced berjalan dengan parameter awal dan threshold kedua model sama sama tetap.

Kesimpulan tahap Model Design adalah kedua model pertama berhasil dilatih dan terdokumentasi beserta justifikasinya, dengan skor validasi baseline 0,6954 dan advanced 0,7758. Dua tuas perbaikan yang jelas untuk tahap berikutnya adalah threshold per label yang disetel pada data validasi dan fitur yang lebih kaya. Di atas keduanya, model deep learning yang membaca piksel secara langsung diharapkan membantu pola halus yang hilang dari 9 angka ringkasan warna dan tekstur. Data uji tetap belum disentuh dan disimpan untuk penilaian akhir.
