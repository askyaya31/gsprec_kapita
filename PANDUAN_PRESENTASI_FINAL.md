# Panduan Presentasi Final Project GSPRec

Dokumen ini merangkum alur presentasi dan demo berdasarkan paper GSPRec, notebook eksperimen, serta prototype FastAPI.

## Alur presentasi yang disarankan

### 1. Tujuan project

Jelaskan bahwa project mengimplementasikan metode GSPRec sebagai sistem rekomendasi musik. Fokus final project bukan mengusulkan algoritma baru, tetapi menerapkan metode paper, menunjukkan perhitungannya, dan menyediakan prototype yang dapat dicoba.

### 2. Permasalahan dan gagasan paper

Metode collaborative filtering berbasis graf dapat lebih menonjolkan pola popularitas umum. GSPRec menambahkan kedekatan item yang diperoleh dari urutan interaksi, kemudian memadukannya dengan interaksi user-item. Pada tahap filtering, GSPRec menggabungkan band-pass untuk menangkap struktur preferensi kelompok dan low-pass untuk mempertahankan pola umum.

### 3. Dataset dan pembentukan matriks

Notebook menggunakan dataset Last.fm 1K yang telah memiliki pembagian train, validation, dan test. Setelah preprocessing, filtering minimal 10 pendengar unik, dan pembatasan 3.000 lagu, eksperimen menghasilkan:

| Informasi | Nilai |
|---|---:|
| User pada matriks training | 897 |
| Lagu yang dipakai | 3.000 |
| Baris interaksi training setelah filtering | 1.955.813 |
| Pasangan user-lagu unik pada matriks X | 324.939 |
| Density matriks X | 12,075% |
| Eigenpair yang dipertahankan | 64 |
| User evaluasi validation | 598 |
| User evaluasi test | 582 |

Bedakan jumlah baris interaksi dan jumlah pasangan unik. Matriks X bersifat biner, sehingga satu pasangan user-lagu hanya dihitung satu kali.

### 4. Implementasi metode

Tampilkan alur inti berikut, bukan semua kode sekaligus:

1. Interaksi train membentuk matriks user-item X.
2. Riwayat user diurutkan berdasarkan timestamp untuk membentuk transisi item-item.
3. Graf transisi disimetriskan, lalu diperluas dengan multi-hop diffusion menggunakan d = 2 dan alpha = 0,4.
4. Graf item-item hasil normalisasi digabung dengan X menjadi unified graph.
5. Normalized Laplacian dibentuk dan 64 eigenpair terkecil dihitung.
6. Sinyal diproses melalui band-pass dan low-pass, lalu kedua skor digabung.
7. Item yang sudah pernah didengarkan dikeluarkan dari kandidat dan skor sisanya diurutkan menjadi Top-N.

### 5. Pemilihan parameter

Jelaskan pemisahan proses offline dan online:

- c dan w dipilih melalui 2D grid search pada validation set.
- phi dipilih melalui tuning pada validation set.
- Konfigurasi terbaik yang digunakan prototype: c = 0,8; w = 0,2; phi = 0,3.
- Parameter model tidak diubah oleh pengguna aplikasi. Pengguna hanya memilih jumlah hasil Top-N.

Parameter pada case implementation kecil boleh berbeda karena contoh tersebut merupakan simulasi numerik terpisah untuk memperlihatkan langkah hitung. Tegaskan bahwa case implementation memakai 3 user dan 4 lagu, sedangkan prototype memakai dataset yang lebih besar.

### 6. Demo prototype

Urutan demo yang disarankan:

1. Cari satu atau beberapa lagu, misalnya lagu dari Arctic Monkeys.
2. Tambahkan lagu ke daftar pilihan.
3. Pilih Top-5 atau Top-10.
4. Jalankan rekomendasi.
5. Tunjukkan ranking dan skor akhir.
6. Buka detail perhitungan: sinyal input, koordinat spektral sebelum/sesudah band-pass, skor kemiripan fold-in low-pass, serta rincian BP, LP, dan skor fusi per rekomendasi.
7. Tunjukkan konfigurasi model tetap dan grafik respons Gaussian band-pass.

### 7. Peran urutan interaksi

Urutan timestamp dipakai ketika model dibangun secara offline untuk membentuk graf item-item. Dalam demo pengguna baru, pengguna memasukkan kumpulan lagu yang disukai sebagai sinyal input; aplikasi tidak meminta pengguna mengurutkan lagu. Backend menggunakan basis eigenvector yang sudah disimpan dan melakukan fold-in, sehingga eigen decomposition tidak dihitung ulang setiap ada pengguna baru.

### 8. Hasil evaluasi yang tersedia

| Metode | NDCG@10 | MRR@10 |
|---|---:|---:|
| Popularity | 0,0396 | 0,0917 |
| GSPRec | 0,0786 | 0,1560 |

Evaluasi dilakukan pada 582 user test. Pada NDCG@10, nilai GSPRec sekitar 1,99 kali nilai Popularity, atau peningkatan relatif sekitar 98,56% pada eksperimen project ini.

Jangan menyebut angka tersebut sebagai hasil paper. Itu merupakan hasil eksperimen notebook pada subset Last.fm yang digunakan project.

### 9. Ablation study

Notebook telah disiapkan untuk menghitung:

- LP-only (GSPRec-NB).
- BP-only (GSPRec-NL).
- Tanpa graf item-item dari urutan interaksi (GSPRec-NS, S-tilde = 0).
- Graf item-item langsung tanpa diffusion (GSPRec-SE, d = 1).
- GSPRec lengkap.

Angka ablation belum tersedia pada artifacts paket ini karena test target tidak disertakan di dalam ZIP. Jalankan bagian **Ablation Study pada Test Set** di notebook, lalu jalankan bagian export artifacts. Jangan memasukkan angka ablation ke slide sebelum sel tersebut selesai dan hasilnya diperiksa.

### 10. Batasan eksperimen

Sampaikan batasan secara proporsional:

- Model prototype menggunakan 3.000 lagu dan 897 user pada matriks training, bukan keseluruhan vocabulary Last.fm.
- Spektrum yang diproses aplikasi dibatasi pada 64 eigenpair terkecil.
- Parameter hasil tuning bergantung pada split dan subset data project.
- Grafik respons aplikasi memperlihatkan eigenvalue ternormalisasi dari eigenpair yang disimpan, bukan keseluruhan spektrum Laplacian [0, 2].
- Ablation harus dijalankan sebelum menyimpulkan seberapa besar kontribusi masing-masing komponen pada dataset project.

## Narasi singkat untuk demo

"Pada aplikasi ini, pengguna memilih beberapa lagu yang disukai. Pilihan tersebut dibentuk menjadi sinyal input. Sistem kemudian menghitung komponen band-pass dan low-pass menggunakan eigenvector yang sudah diperoleh saat proses pembangunan model. Skor dari kedua komponen digabungkan menggunakan nilai phi hasil tuning pada validation set. Lagu yang sudah dipilih dikeluarkan dari kandidat, lalu sistem mengurutkan skor lagu lain dan menampilkan Top-N. Detail perhitungannya dapat dibuka untuk melihat bagaimana setiap skor terbentuk."

## Pertanyaan yang mungkin diajukan dosen

**Mengapa pengguna tidak memasukkan urutan lagu?**

Urutan interaksi sudah dipakai pada tahap offline untuk membangun graf item-item. Input saat rekomendasi merupakan kumpulan lagu yang menjadi preferensi pengguna baru.

**Mengapa c, w, dan phi tidak bisa digeser pengguna?**

Ketiganya merupakan parameter model yang dipilih melalui validation set. Prototype menggunakan konfigurasi terpilih agar demo konsisten dengan eksperimen. Mengubah jumlah Top-N tidak mengubah parameter model.

**Apakah eigen decomposition dilakukan setiap kali pengguna meminta rekomendasi?**

Tidak. Eigenpair dihitung saat pembangunan model dan disimpan pada artifacts. Untuk pengguna baru, sistem melakukan fold-in dengan basis eigenvector tersebut.

**Apa bukti sistem benar-benar menghitung BP dan LP?**

Halaman detail menampilkan koefisien spektral sebelum/sesudah band-pass, kemiripan fold-in untuk low-pass, dan nilai BP, LP, serta skor fusi setiap rekomendasi.

**Apakah hasil project sama dengan hasil pada paper?**

Tidak harus sama. Dataset, jumlah user-item, preprocessing, dan split project berbeda. Paper menjadi dasar metode; hasil evaluasi project dihitung kembali pada subset Last.fm yang digunakan.
