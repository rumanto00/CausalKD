# Aturan pilih harga slot (ditulis sebelum run apa pun dijalankan)
Data: seed pengembangan 1-6, UMi dan Munich, 32 pengguna, separuhnya memakai metode yang diuji. Metode dan bobot tidak berubah.
Kandidat: harga 1,4; 1,8; 2,2; 2,6. Pembanding: BLER 10%, 15%, 20%.
Semua selisih berpasangan per seed, dalam poin persen terhadap semua OLLA 10%.

"BLER terbaik" = target dengan rata-rata throughput sel tertinggi di UMi. Sebuah harga LOLOS jika semua ini terpenuhi:
1. UMi, throughput sel: batas bawah selang 95% di atas 0, terhadap BLER terbaik dan terhadap BLER 20%.
2. UMi, rata-rata geometrik: rata-rata selisih >= 0, terhadap keduanya.
3. UMi, perubahan throughput pengguna OLLA: rata-rata selisih >= 0, terhadap keduanya.
4. Munich, throughput sel: rata-rata selisih terhadap BLER 10% >= -0,5 poin.
Jika beberapa lolos, ambil yang throughput sel UMi-nya tertinggi. Jika tidak ada, harga utama tetap 1,4 dan hasilnya ditulis sebagai pertukaran: total sel naik, keadilan turun.
Persentil ke-5 dilaporkan, tetapi bukan syarat. Pemilihan ini dilakukan satu kali. Tidak ada harga lain yang dicoba sesudahnya.
