# Kriteria uji akhir ns-3 LENA + Sionna RT (FINAL)

Dikunci 26 Desember 2026 sebelum run pertama; sha256 ada di `LOCK`. Disusun dari data pengembangan saja (UMi seed 1-6, Munich seed 1-6). San Francisco dan Florence belum pernah dibuka (`CITY_CHECK.txt`).

## 1. Istilah
- **All-OLLA 10%**: semua 32 pengguna memakai OLLA dengan target galat pengiriman pertama 10%. Ini acuan 0%.
- **Selisih**: perubahan throughput sel suatu metode terhadap acuan, dikurangi perubahan pembandingnya, pada seed yang sama. Satuannya poin persen.
- **Seed**: satu susunan posisi, arah gerak, dan kanal pengguna. Seed adalah satuan ulangan; 32 pengguna di dalamnya bukan ulangan.
- **Harga slot 1,4**: pengendali memilih MCS dengan nilai (byte terkirim - harga x slot terpakai) terbesar. Harganya 1,4 kali throughput sel per simbol yang diukur saat berjalan.

## 2. Lingkungan dan metode
| Lingkungan | Peran | Keadaan |
|---|---|---|
| UMi NLOS 3GPP, radius 250 m | kanal statistik, sinyal lemah | seed baru 11-27 |
| San Francisco, Sionna RT | kota baru 1 | belum pernah dibuka |
| Florence, Sionna RT | kota baru 2 | belum pernah dibuka |

32 pengguna, 30 km/jam. Pengguna bernomor genap memakai metode yang diuji, sisanya OLLA 10%. Di kota ada margin interferensi 15 dB. Simulasi 2,2 s, pengukuran sejak 0,6 s.

Metode utama: **CausalKD harga 1,4**, bobot `n7_student.net` (sha256 944c4f3a...), tidak dilatih ulang.
Pembanding: OLLA dengan target terbaik dari data pengembangan (UMi 15%, kota 7%); BLER 10%; BLER 20%; own-throughput; KD dari log yang dibatasi pada MCS yang didukung log (`logm`); student tanpa teacher (`nd`).
Tambahan, bukan penentu: CausalKD harga 1,8 (lihat bagian 2a). Harga 1,0 tidak diulang; hasil pengembangannya dilaporkan. KD dari log tanpa pembatas tidak diulang; di pengembangan ia sudah gagal (-65% di UMi).

**Seed baru.** Uji akhir hanya memakai seed 11 ke atas. Seed 1-6 (pemilihan harga dan target OLLA), 200-215, 1000-1079, dan 1100-1127 (label latih) tidak dipakai. Seed 11-27 belum pernah dijalankan di LENA untuk keperluan apa pun.

**Letak pemancar kota.** Seperti di Etoile, tiap seed mendapat letak pemancar sendiri di kota itu, selain posisi penggunanya. Di Munich letaknya selalu sama. Jadi variasi antar-seed di kota baru bisa lebih besar dari perkiraan bagian 4, dan dayanya lebih kecil.

## 2a. Mengapa harga 1,4
Aturan pilih ditulis sebelum run dijalankan (`ATURAN_HARGA_SLOT.md`). Harga 1,4; 1,8; 2,2; 2,6 diuji di 6 seed pengembangan. Syaratnya di UMi: total sel lebih tinggi dari BLER 20%, tanpa kalah di rata-rata geometrik dan dampak ke pengguna OLLA. **Tidak ada harga yang lolos**, karena semuanya kalah di rata-rata geometrik. Sesuai aturan, harga utama tetap 1,4 dan hasilnya ditulis sebagai pertukaran. Tidak ada harga lain yang akan dicoba.

Harga 1,8 dibawa sebagai pelengkap deskriptif. **Hasilnya tidak bisa menjadi klaim utama, sebagus apa pun.** Di UMi pengembangan, ia menghapus kerugian rata-rata pengguna OLLA (+0,4% dibanding -5,3%), dengan total sel +9,0%.

## 3. Hipotesis
Uji t berpasangan dua sisi, selang 95%, satuan ulangan seed. Bootstrap antar-seed dilaporkan sebagai pemeriksaan. Tiap lingkungan diuji berurutan H1 sampai H4; pengujian resmi berhenti pada kegagalan pertama, sisanya dilaporkan sebagai deskripsi. H5 diuji terpisah.

| | Pertanyaan | UMi | Tiap kota |
|---|---|---|---|
| H1 | Mengalahkan OLLA target terbaik | batas bawah > 0 | batas bawah > 0 |
| H2 | Dibanding aturan BLER terbaik | > 0 terhadap BLER 20% | **tidak lebih buruk dari 0,5 poin** terhadap BLER 10% |
| H3 | Label intervensi memberi total sel lebih tinggi dari label log | > 0 terhadap `logm` | > 0 terhadap `logm` |
| H4 | Harga slot memberi total sel lebih tinggi dari own-throughput | > 0 | > 0 |
| H5 | Throughput sel student setara dengan tanpa teacher | selang 90% di dalam +-1 poin | sama |

H1 sampai H5 hanya tentang **total throughput sel**. Tidak satu pun membuktikan keadilan yang lebih baik.

H2 di kota sengaja bukan "menang". Selisih di Munich hanya +0,27 poin dan butuh sekitar 59 seed untuk dibuktikan (122 dengan simpangan baku hati-hati).

## 4. Jumlah seed: 17 per lingkungan
Dasar: simpangan baku selisih antar-seed dari 6 seed pengembangan, daya 90%, alfa 5% dua sisi. "Hati-hati" memakai batas atas 80% dari simpangan baku, karena 6 seed hanya memberi perkiraan kasar.

| Pembanding | UMi: selisih, simpangan baku, seed (hati-hati) | Munich: selisih, simpangan baku, seed (hati-hati) |
|---|---|---|
| OLLA 10% | +13,30; 5,50; 5 (7) | +2,09; 0,60; 4 (5) |
| OLLA terbaik | +12,15; 4,62; 4 (6) | +2,02; 0,38; 3 (4) |
| BLER 10% | +8,37; 3,92; 5 (8) | +0,27; 0,62; 59 (122) |
| BLER 10%, tidak lebih buruk dari 0,5 poin | - | 9 (17) |
| BLER 20% | +5,74; 3,01; 6 (9) | +1,53; 0,54; 4 (6) |
| Own-throughput | +5,67; 1,56; 4 (5) | +2,64; 1,67; 7 (12) |
| KD log berpembatas | +4,70; 2,80; 6 (11) | +0,70; 0,47; 7 (13) |
| Tanpa teacher, setara +-1 poin | -0,30; 0,40; 5 (8) | +0,23; 0,41; 5 (7) |

Kebutuhan terbesar 17, dari batas 0,5 poin di kota. Dengan 17 seed, daya H2 di kota 91-100% jika selisih aslinya 0,27 poin, tetapi hanya 58-88% jika selisih aslinya nol. Simpangan baku kota baru belum diketahui; Munich dipakai sebagai perkiraan. Jumlah seed tidak ditambah setelah hasil dilihat.

## 5. Ukuran yang selalu dilaporkan, apa pun hasilnya
**Rata-rata geometrik, persentil ke-5, dan dampak ke pengguna OLLA selalu berada di tabel yang sama dengan total sel, dan disebut di abstrak.**

Throughput sel; persentil ke-5 throughput pengguna; rata-rata geometrik throughput pengguna (lantai 1 kB/s); untuk pengguna yang tetap di OLLA: perubahan throughput, persentil ke-5, proporsi yang turun >1% dan >10%; galat pengiriman pertama; blok hilang.

**Batas klaim keadilan.** Kalimat "tidak merugikan pengguna lain" hanya boleh ditulis untuk lingkungan yang batas bawah 95% perubahan throughput pengguna OLLA-nya di atas -1%. Di UMi ini diperkirakan **gagal** (-5,3% di pengembangan), dan kerugiannya ditulis di abstrak atau kesimpulan.

## 6. Klaim menurut hasil
"Menang" berarti H1 dan H2 terpenuhi. "Kota" menang hanya jika San Francisco **dan** Florence menang.

| UMi | Kota | Klaim yang diambil |
|---|---|---|
| Menang | Menang | Keuntungan terbukti di kanal statistik dan di dua kota yang tidak dipakai melatih. Besarnya dilaporkan terpisah: besar di sinyal lemah, kecil di kota. |
| Menang | Kalah | Keuntungan hanya untuk kanal NLOS bersinyal lemah seperti UMi. Tidak ada klaim untuk kota nyata maupun generalisasi. Kegagalan kota ditulis di abstrak dan pembatasan. |
| Kalah | Menang | Keuntungan hanya untuk kota hasil ray tracing dengan banyak pengguna LOS. Angka besar UMi dari pengembangan tidak dikutip sebagai bukti. |
| Kalah | Kalah | Tidak ada klaim keuntungan di LENA. Hasil negatif dilaporkan; hasil simulator sendiri (v5.1) tidak disebut terkonfirmasi. |
| apa pun | Satu kota menang, satu kalah | "Bergantung pada kota": kedua angka ditampilkan berdampingan, tanpa klaim umum untuk kota. |

Aturan tambahan:
- H2 di kota gagal: ditulis **"belum dapat disimpulkan"**, bukan "lebih buruk", kecuali seluruh selang 95% berada di bawah -0,5 poin.
- Semua hasil dilaporkan, termasuk yang kalah.
- H1 lolos tetapi H2 gagal: hanya boleh ditulis "lebih baik dari OLLA", bukan "lebih baik dari aturan BLER".
- H3 lolos: ditulis "total throughput sel lebih tinggi", bukan "lebih baik". Di UMi pengembangan, KD log berpembatas menang di persentil ke-5, rata-rata geometrik, dan dampak ke pengguna OLLA.
- UMi menang tetapi rata-rata geometriknya kalah dari BLER 20% (diperkirakan terjadi): abstrak menulis pertukaran itu, yaitu total sel naik dan keadilan turun, lengkap dengan angkanya.
- H3 gagal: tidak ada klaim bahwa label intervensi lebih baik dari log di lingkungan itu.
- H5 terpenuhi: boleh ditulis "setara dalam 1 poin". Jika tidak terpenuhi dan selisihnya tidak berbeda nyata, ditulis **"tidak ditemukan tambahan throughput dari teacher"**. Keuntungan dikaitkan dengan label intervensi dan harga slot, bukan dengan distilasi.

## 7. Aturan pelaksanaan
1. Saat dikunci: sha256 bobot, biner, skrip, dan berkas ini dicatat. Setelah itu tidak ada perubahan metode, target, atau kriteria.
2. Jejak kota dibuat setelah dikunci. Letak pemancar dan pengguna dipilih oleh aturan geometri yang sama seperti Etoile, tanpa melihat hasil pengendali.
3. Jika suatu seed gagal secara geometri (ada pengguna tanpa jalur sinyal), nomor berikutnya dipakai dan dicatat. Jika lebih dari separuh percobaan gagal, kota itu dinyatakan tidak dapat dipakai, tidak diganti, dan klaim "kota" tidak diambil.
4. Run pengendali yang gagal diulang dengan **seed yang sama**, tidak diganti. Penggantian nomor pada butir 3 hanya untuk jejak yang tidak dapat dibuat, dan diputuskan sebelum pengendali mana pun dijalankan.
5. Analisis memakai `final_analysis.py`, yang dikunci bersama berkas ini. Hasil baru dianalisis setelah semua run suatu lingkungan lengkap.
6. Kesalahan program yang ditemukan setelah dikunci diumumkan. Semua run yang terkena diulang untuk semua metode, dan versi lamanya disimpan.
7. Tiap run langsung ditulis ke berkas dan dapat dilanjutkan jika terputus.

## 8. Biaya
17 seed x 9 metode x 3 lingkungan = 459 run. Dari waktu terukur (dua run sekaligus; median UMi 88 s, Munich 145 s) kira-kira 2 jam UMi + 6 jam kota + 1 jam pembuatan jejak = **sekitar 9 jam**, dapat dipecah.

## 8a. Uji ketahanan 3 sel (terpisah, dijalankan setelah uji akhir)
16 pengguna per sel untuk semua metode, lalu 32 pengguna per sel untuk CausalKD 1,4, BLER 20%, dan OLLA 10%. Pada satu sel, kerugian pengguna OLLA baru besar di 32 pengguna (-5,3%, dibanding -1,1% pada 16). Dengan 10 seed: 90 run x sekitar 200 s dan 30 run x sekitar 720 s, dua sekaligus = kira-kira 2,5 + 3 jam. Hasilnya deskriptif.

## 9. Pengakuan
- Munich dipakai untuk menemukan dan memperbaiki kegagalan, jadi bukan bukti kota baru.
- Harga 1,4 dan target OLLA dipilih dari data pengembangan. Harga 1,8; 2,2; 2,6 dicoba dan tidak lolos aturan pilih.
- LENA diubah: retransmisi memakai sumber daya yang sama, penjadwal round robin adil antarslot, dan perbaikan model jejak SioLENA. Shadowing UMi dimatikan.
- Interferensi kota berupa margin tetap 15 dB; trafik selalu penuh.
