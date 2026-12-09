**6.3.6 Pelatihan penuh dan penyetelan threshold**

Pelatihan penuh dijalankan di Google Colab pada 7 Desember 2026 memakai akun dengan GPU Tesla T4, dan rangkaiannya ditulis pada notebook 05_deep_learning_training. Berbeda dengan sanity check yang hanya memeriksa pipa, pelatihan ini memakai seluruh data latih dan berjalan dalam tiga langkah yang berurutan.

Langkah pertama melatih kepala klasifikasi saja dengan backbone tetap beku. Fitur dari backbone diekstrak satu kali untuk seluruh citra latih dan validasi, lalu kepala dilatih selama 20 epoch. Skor F2 micro validasi naik dari 0,7868 pada epoch pertama dan mencapai nilai terbaiknya 0,8539 pada epoch ke 16. Langkah kedua adalah fine-tuning, yaitu membuka blok terakhir backbone, yaitu layer4, beserta kepala klasifikasi, lalu melatih keduanya selama 3 epoch dengan learning rate yang jauh lebih kecil, 0,0001. Jumlah parameter yang dilatih pada langkah ini adalah 14.999.569. Skor validasi naik pada setiap epoch, dari 0,8670 menjadi 0,8766 dan berakhir pada 0,8782. Langkah ketiga menyetel threshold untuk tiap label secara terpisah pada data validasi, dengan menyapu nilai 0,05 sampai 0,95 dan mengambil nilai yang memberi F2 tertinggi untuk label tersebut. Dengan threshold yang disetel itu, F2 micro validasi menjadi 0,9064 dan F2 macro menjadi 0,6742.

Hasil per label pada langkah ketiga menunjukkan pola yang tidak rata. Label inti terbantu dengan jelas: artisinal_mine mencapai F2 0,9057 dan conventional_mine 0,6000. Selective_logging mencapai 0,4299 dan slash_burn 0,2632 dengan recall 0,4688, yang berarti sekitar 15 dari 32 contoh positifnya tertangkap, sesudah threshold-nya diturunkan sampai 0,05 karena kami memang lebih memilih model yang berani menebak pada label bekas bakar. Satu label gagal total, yaitu blow_down dengan F2 0, karena hanya ada 14 contoh positif di validasi dan polanya paling sulit dibedakan dari tutupan di sekitarnya. Perlu dicatat bahwa skor langkah ketiga ini disetel dan dinilai pada data validasi yang sama, jadi sifatnya adalah gambaran arah. Nilai yang sahih untuk model ini adalah nilai pada data uji dengan threshold yang sudah dibekukan, yang dilaporkan pada subbab 6.4.

**6.4 Evaluasi akhir pada data uji**

Data uji dibuka pertama kali pada 9 Desember 2026, sesudah seluruh keputusan pemodelan selesai diambil. Ketiga model dinilai satu kali pada 6.072 citra uji dengan aturan yang sudah dibekukan sebelumnya. Dua model machine learning dilatih ulang pada seluruh data latih memakai parameter terbaik hasil tuning, lalu dinilai dengan threshold tetap 0,5. ResNet50 dinilai di Google Colab memakai model terbaik hasil pelatihan penuh dan threshold per label dari Tahap 4, tanpa penyetelan apa pun pada data uji. Hasil globalnya dirangkum pada Tabel 6.9.

**Tabel 6.9. Hasil akhir ketiga model pada data uji**

| **Model** | **F2 micro** | **F2 macro** | **Recall micro** |
| --- | --- | --- | --- |
| Logistic Regression sesudah tuning | 0.7134 | 0.2725 | 0.6836 |
| Random Forest sesudah tuning | 0.8207 | 0.5055 | 0.8373 |
| ResNet50 dengan threshold beku | 0.9044 | 0.6596 | - |

Dua model machine learning memperoleh hasil yang sangat dekat dengan angka validasinya, yaitu 0,7158 untuk Logistic Regression dan 0,8160 untuk Random Forest, sehingga tidak ada penurunan yang mengagetkan ketika model berpindah ke data yang belum pernah dilihat. ResNet50 memperoleh F2 micro 0,9044 dan dengan itu melewati target proyek sebesar 0,87 pada penilaian resminya. Sebagai pembanding, bila threshold ResNet50 diseragamkan pada 0,5, skornya adalah 0,8764. Angka itu menunjukkan dua hal sekaligus: modelnya sendiri sudah berada di atas target dan di atas kedua model lain, dan penyetelan threshold per label memberi tambahan sekitar 0,028 poin di atasnya.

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

Kelemahan pada label langka itu bukan kejutan yang muncul di data uji, melainkan pola yang sama sejak validasi, dan penyebabnya dapat ditunjuk dengan cukup jelas. Contoh positifnya memang sangat sedikit, hanya 15 sampai 51 citra pada data uji untuk label inti dan blow_down, dan pola visualnya halus pada resolusi 3,7 meter per piksel: celah tebangan selektif dan bekas bakar kecil mudah tertutup oleh tutupan lahan di sekitarnya. Dengan keadaan itu, keluaran model pada penelitian ini memang paling tepat diposisikan sebagai skrining awal yang menandai citra yang patut diperiksa lebih lanjut, bukan sebagai penentuan akhir bahwa suatu aktivitas benar benar terjadi.
