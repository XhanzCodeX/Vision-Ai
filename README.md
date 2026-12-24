# Vision AI – prototipe CNN

GitHub Actions melatih CNN kecil dari empat gambar referensi (kayu cokelat, marmer putih, kayu krem, oranye polos), mengekspor model TFLite, lalu membangun APK Android. Model berjalan offline. Tidak ada model terlatih di ZIP: model dibuat saat build.

Tiga kelas: kayu, marmer, polos. Pencocokan referensi dan warna rata-rata HEX dihitung terpisah. Skor softmax bukan akurasi; empat gambar tidak cukup untuk mengukur kemampuan generalisasi. Potongan gambar hasil augmentasi bukan data uji independen. Model dapat salah pada motif baru; belum ada penolakan motif tak dikenal yang tervalidasi. Tambahkan banyak foto independen per kelas dan data uji terpisah sebelum dipakai serius. Warna dipengaruhi pencahayaan. Tekstur yang dinilai hanya visual.

## Build
Push seluruh isi folder ini ke root repository GitHub, termasuk `.github`. Buka Actions → Build Vision AI APK → artifact Vision-AI-debug. Jika Actions tidak berjalan, aktifkan Actions di Settings atau jalankan workflow secara manual. Build belum diuji di GitHub. APK debug ditandatangani dengan kunci debug.

## Lokal
Python 3.11, tensorflow-cpu 2.16.1, numpy 1.26.4, pillow; jalankan `python training/train.py`. Kemudian JDK 17, Android SDK 35, Gradle 8.9: `gradle :app:assembleDebug`.
