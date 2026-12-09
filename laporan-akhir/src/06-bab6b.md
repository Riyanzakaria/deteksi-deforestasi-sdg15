**BAB 6 MODEL DESIGN**

**6.2.4 Tuning hyperparameter**

Sesudah kedua model dilatih dengan parameter awal, tahap berikutnya adalah tuning hyperparameter, yaitu pencarian nilai hyperparameter yang lebih baik daripada nilai awal dengan cara yang sistematis. Protokol tuning pada penelitian ini dibuat ketat agar hasilnya dapat dipertanggungjawabkan. Pencarian hanya memakai data latih sebanyak 28.335 citra dengan cross-validation KFold 3 lipatan yang diacak memakai seed 42. Skor yang dioptimalkan adalah F2 micro multi-label, yaitu metrik utama proyek, yang dihitung dengan scorer khusus karena scikit-learn tidak menyediakannya langsung untuk keluaran multi-label. Model dengan parameter terbaik kemudian dilatih ulang pada seluruh data latih dan dinilai satu kali pada data validasi sebanyak 6.071 citra dengan threshold tetap 0,5, sama seperti penilaian parameter awal, sehingga perbandingan sebelum dan sesudah tuning bersifat setara. Data uji tidak dibaca sama sekali pada tahap ini. Seluruh pencarian dijalankan oleh skrip tuning\_model\_ml.py dan dirangkum pada notebook 04\_tuning\_baseline\_ml dan 04\_tuning\_advanced\_ml, dengan total waktu jalan 1.784,57 detik atau sekitar 29,7 menit.

Pada model baseline, pencarian dilakukan dengan GridSearchCV karena ruang pencariannya kecil: C dipilih dari 0,1; 0,5; 1,0; 5,0; dan 20,0, sedangkan class\_weight dipilih dari balanced dan tidak dipakai, sehingga ada 10 kombinasi yang semuanya dicoba. StandardScaler diletakkan di dalam Pipeline pencarian, sehingga scaler hanya di-fit pada bagian latih tiap lipatan dan tidak ada kebocoran informasi dari bagian validasi lipatan. Kombinasi terbaik adalah C sebesar 20,0 dengan class\_weight tidak dipakai, dengan skor cross-validation 0,7117. Waktu pencariannya 141,85 detik.

Pada model advanced, ruang pencariannya lebih besar sehingga dipakai pencarian acak. Delapan kandidat diambil dengan ParameterSampler memakai seed 42 dari ruang berikut: max\_depth dari tidak dibatasi, 10, 20, dan 30; min\_samples\_leaf dari 1, 2, dan 4; max\_features dari sqrt, log2, dan 1,0; serta class\_weight dari balanced\_subsample, balanced, dan tidak dipakai. Pada tahap pencarian, n\_estimators diturunkan menjadi 40 pohon dari 200 pohon, karena kalibrasi awal menunjukkan satu kali fit 50 pohon pada dua pertiga data latih membutuhkan 60 detik, sehingga pencarian dengan 200 pohon tidak akan selesai dalam waktu CPU yang wajar. Parameter terbaik dari tahap pencarian kemudian dilatih ulang dengan n\_estimators 200 pohon sebagai model final. Kandidat terbaik mempunyai skor cross-validation 0,8135, dengan waktu pencarian 984,49 detik dan waktu latih ulang 287,80 detik. Parameter terbaik kedua model dirangkum pada Tabel 6.4.

**Tabel 6.4. Parameter terbaik hasil tuning kedua model**

| **Model** | **Metode pencarian** | **Parameter terbaik** | **Skor CV (F2 micro)** |
| --- | --- | --- | --- |
| Logistic Regression | GridSearchCV, 10 kombinasi | C = 20,0; class\_weight = tidak dipakai (None) | 0,7117 |
| Random Forest | Pencarian acak, 8 kandidat | max\_depth = 30; min\_samples\_leaf = 2; max\_features = log2; class\_weight = balanced; n\_estimators final = 200 | 0,8135 |

Hasil penilaian pada data validasi sebelum dan sesudah tuning dirangkum pada Tabel 6.5. Model advanced membaik dengan jelas: F2 micro naik dari 0,7758 menjadi 0,8160, yaitu naik 0,0402 poin, dan kenaikan itu terjadi bersamaan pada F2 macro dan recall micro, sehingga perbaikan tidak hanya datang dari label yang umum. Model baseline juga naik pada metrik utama, dari 0,6954 menjadi 0,7158, tetapi pembacaan hasil baseline memerlukan catatan khusus yang ditulis pada paragraf sesudah tabel.

**Tabel 6.5. Skor data validasi sebelum dan sesudah tuning**

| **Model** | **F2 micro sebelum** | **F2 micro sesudah** | **F2 macro sebelum** | **F2 macro sesudah** | **Recall micro sebelum** | **Recall micro sesudah** |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0,6954 | 0,7158 | 0,4539 | 0,2762 | 0,8213 | 0,6867 |
| Random Forest | 0,7758 | 0,8160 | 0,3560 | 0,4933 | 0,7544 | 0,8316 |

Catatan jujur untuk baseline adalah sebagai berikut. Parameter terbaik menurut skor cross-validation ternyata dicapai dengan melepas class\_weight balanced dan menaikkan C menjadi 20,0, yang berarti regularisasi diperlemah dan kelas mayoritas dibiarkan mendominasi. Akibatnya F2 micro memang naik, tetapi F2 macro turun tajam dari 0,4539 menjadi 0,2762 dan recall micro turun dari 0,8213 menjadi 0,6867. Penurunan F2 macro menunjukkan kinerja rata rata per label memburuk: model hasil tuning lebih jarang menebak label langka, sehingga ketepatannya pada label umum naik tetapi cakupannya pada label langka menyempit. Padahal label langka pada proyek ini justru memuat label inti aktivitas manusia seperti slash\_burn, selective\_logging, dan kedua label tambang, dan metrik F2 sendiri memberi bobot lebih besar pada recall. Dengan demikian hasil tuning baseline dibaca dua sisi: secara angka utama ia lebih baik daripada parameter awal, tetapi secara perilaku per label ia kurang setia pada tujuan proyek. Konfigurasi awal dengan class\_weight balanced tetap dipertahankan sebagai pembanding pada tahap evaluasi, dan temuan ini menjadi pelajaran bahwa fungsi skor tunggal pada pencarian hyperparameter dapat menggeser perilaku model ke arah yang tidak diinginkan bila tidak dibaca bersama metrik per label.

**6.2.5 Kontrol overfitting pada model advanced**

Overfitting diperiksa dengan membandingkan skor F2 micro model pada data latih dengan skornya pada data validasi. Skor latih dihitung pada data yang dipakai melatih model yang sama, jadi angka itu tidak dibaca sebagai skor kinerja, melainkan hanya sebagai indikator selisih generalisasi: makin besar selisih antara skor latih dan skor validasi, makin kuat indikasi model menghafal data latih. Hasil perbandingan ini ditulis pada Tabel 6.6.

**Tabel 6.6. Perbandingan skor latih dan validasi untuk pemeriksaan overfitting**

| **Model** | **Keadaan** | **F2 micro latih** | **F2 micro validasi** | **Selisih** |
| --- | --- | --- | --- | --- |
| Random Forest | Sebelum tuning | 1,0000 | 0,7758 | 0,2242 |
| Random Forest | Sesudah tuning | 0,9760 | 0,8160 | 0,1600 |
| Logistic Regression | Sebelum tuning | 0,6963 | 0,6954 | 0,0009 |
| Logistic Regression | Sesudah tuning | 0,7120 | 0,7158 | -0,0039 |

Random Forest dengan parameter awal menunjukkan overfitting yang nyata. Skor latihnya sempurna, yaitu 1,0000, sedangkan skor validasinya hanya 0,7758, sehingga selisihnya 0,2242. Keadaan ini sesuai dengan sifat parameter awalnya: kedalaman pohon tidak dibatasi dan min\_samples\_leaf bernilai 1, sehingga tiap pohon dapat tumbuh sampai menghafal contoh latihnya satu per satu. Sesudah tuning, skor latih turun menjadi 0,9760 dan skor validasi naik menjadi 0,8160, sehingga selisih menyempit menjadi 0,1600. Penyempitan ini datang dari parameter hasil pencarian itu sendiri, terutama max\_depth 30 yang membatasi kedalaman pohon dan min\_samples\_leaf 2 yang melarang daun berisi satu contoh, ditambah max\_features log2 yang memperkecil himpunan fitur pada tiap pemisahan. Artinya pada model ini tuning berperan ganda: menaikkan skor validasi sekaligus mengendalikan overfitting, tanpa perlu menambah data atau mengubah fitur.

Sebagai pembanding, Logistic Regression hampir tidak menunjukkan selisih pada kedua keadaan, yaitu 0,0009 sebelum tuning dan -0,0039 sesudah tuning, dengan tanda minus pada angka kedua yang berarti skor validasinya sedikit lebih tinggi daripada skor latihnya. Pola ini menegaskan perbedaan karakter kedua model: model linear mempunyai varians rendah dan masalah utamanya adalah underfitting, sedangkan Random Forest mempunyai kapasitas jauh lebih besar sehingga pengendalian kompleksitas menjadi bagian wajib dari pemakaiannya. Sisa selisih pada Random Forest hasil tuning masih tergolong besar dan dicatat apa adanya; penanganannya dilanjutkan pada model deep learning yang memang membaca masukan jauh lebih kaya, dengan regularisasi yang dirancang sejak awal sebagaimana ditulis pada subbab 6.3.

**6.3 Model Deep Learning: ResNet50**

**6.3.1 Pilihan model deep learning**

Model ketiga yang dirancang pada penelitian ini adalah ResNet50 dengan transfer learning, diimplementasikan dengan PyTorch melalui pustaka torchvision. Pilihan ini diambil karena tiga alasan. Pertama, data latih proyek berjumlah 28.335 citra dari total 40.478 citra bersih, dan jumlah itu tergolong kecil untuk melatih jaringan konvolusi dalam dari nol, apalagi labelnya sangat tidak seimbang dengan label paling langka hanya muncul pada sekitar 0,24 persen citra. Jaringan yang dilatih dari nol pada keadaan seperti itu akan mudah overfit dan membutuhkan waktu latih jauh lebih lama untuk mencapai kualitas fitur yang sama. Kedua, fitur yang sudah dipelajari ResNet50 dari ImageNet, yaitu kumpulan 1,28 juta citra berlabel 1.000 kelas, relevan untuk citra satelit: detektor tepi, tekstur, pola warna, dan bentuk bertingkat yang dimilikinya sejenis dengan pola tekstur tajuk pohon, petak lahan, garis jalan, dan permukaan air, sehingga fitur tingkat rendah sampai menengah itu dapat dipakai ulang dan yang perlu dipelajari khusus hanyalah kepala klasifikasinya. Ketiga, koneksi residu pada ResNet memecahkan masalah gradien yang menghilang pada jaringan dalam melalui jalur pintas, sehingga jaringan 50 lapis tetap dapat dioptimasi dan menghasilkan hierarki fitur yang lebih kaya daripada jaringan konvolusi dangkal tanpa harus merancang arsitektur sendiri.

Dua alternatif dipertimbangkan dan tidak dipilih. Jaringan konvolusi kecil yang dirancang sendiri berisiko underfit pada pola tutupan lahan yang beragam dan tidak memanfaatkan pengetahuan visual yang sudah tersedia, sedangkan melatih ResNet50 dari nol tidak didukung oleh jumlah data dan waktu yang ada. Alasan lain yang tidak kalah penting adalah keterbatasan dua model sebelumnya: keduanya hanya menerima 9 angka ringkasan warna dan tekstur dari tiap citra, sehingga pola halus seperti bekas bakar dan celah tebangan hilang sebelum model bekerja. Model deep learning membaca piksel citra secara langsung, dan di situlah harapan perbaikan untuk label langka diletakkan.

**6.3.2 Arsitektur model**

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

**6.3.3 Preprocessing dan augmentasi untuk deep learning**

Masukan model berukuran 224 kali 224 kali 3. Citra asli proyek berukuran 256 kali 256 piksel dalam format JPG tiga kanal, sehingga setiap citra diubah ukurannya menjadi 224 kali 224 piksel. Ukuran itu adalah ukuran standar masukan ResNet50 dari masa latihnya di ImageNet, sehingga bobot awal dipakai pada resolusi yang sesuai, dan pengecilan ukuran ini sekaligus mengurangi beban hitung. Sesudah diubah ukurannya, citra dinormalisasi dengan nilai mean dan standar deviasi ImageNet, yaitu mean 0,485; 0,456; dan 0,406 serta standar deviasi 0,229; 0,224; dan 0,225 untuk kanal merah, hijau, dan biru. Normalisasi ini wajib mengikuti statistik ImageNet karena backbone berbobot awal mengharapkan masukan yang diskalakan dengan cara yang sama seperti saat ia dilatih; pemakaian statistik lain akan menggeser distribusi masukan dan merusak fitur awal yang justru ingin dipakai ulang.

Augmentasi hanya diterapkan pada data latih. Bentuknya adalah flip horizontal, flip vertikal, rotasi acak sampai 15 derajat, dan color jitter ringan sebesar 0,2 untuk kecerahan, kontras, dan saturasi. Flip vertikal aman dipakai pada citra satelit karena citra tampak atas tidak mempunyai arah atas yang baku, berbeda dengan foto biasa. Augmentasi memperbanyak variasi citra latih tanpa mengumpulkan data baru dan merupakan salah satu pengendalian overfitting pada model ini, melengkapi pembekuan backbone dan Dropout. Data validasi dan data uji tidak diberi augmentasi sama sekali, hanya diubah ukurannya dan dinormalisasi, supaya skor penilaian mencerminkan kinerja pada citra asli. Label dibaca dari kolom tags pada berkas split dan diubah menjadi vektor multi-hot 17 dimensi mengikuti urutan label tetap proyek. Data uji tidak dibaca pada tahap perancangan dan pemeriksaan awal ini.

**6.3.5 Training awal sebagai sanity check**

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
