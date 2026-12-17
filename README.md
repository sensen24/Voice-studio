# Suara Studio Gratis (OmniVoice di Railway)

Web clone suara + emosi, Bahasa Indonesia, teks tanpa batas, hasil WAV.
Mesin suara: [OmniVoice](https://github.com/k2-fsa/OmniVoice) (Apache-2.0). Tidak memakai API berbayar.

## Isi folder
```
app.py            server (FastAPI) + antrian pembuatan suara
static/index.html tampilan web
requirements.txt  paket Python
Dockerfile        resep server untuk Railway (PyTorch versi CPU + ffmpeg)
```

## Cara pasang

1. **GitHub**: buat repo baru, misalnya `suara-studio`. Upload semua file di atas, dan pastikan `index.html` ada di dalam folder `static/`.
2. **Railway** → New Project → Deploy from GitHub repo → pilih `suara-studio`. Railway otomatis memakai `Dockerfile`.
3. Di service itu → **Volumes** → Add Volume → Mount path: `/data`. Di sini disimpan bank suara, hasil, dan model, supaya tidak hilang saat restart.
4. **Variables** → tambah `APP_PASSWORD` = sandi pilihanmu. Wajib diisi, supaya orang lain tidak memakai servermu atau meng-clone suara.
5. **Settings → Networking → Generate Domain**. Buka alamatnya.
6. Saat pertama dibuka, server mengunduh model (bisa 5–10 menit). Titik di kanan atas berubah hijau ("Mesin suara siap").

## Cara pakai
1. Isi **Bank Suara** dengan nama tokoh dan emosi, lalu rekam atau unggah contoh 3–10 detik yang diucapkan dengan emosi itu, dan simpan. Minimal isi emosi **biasa**.
2. Tulis narasi, pilih karakter dan emosi, lalu tekan **Buat Suara**. Hasilnya bisa diputar dan diunduh sebagai WAV.
3. Tag ekspresi bisa diselipkan: `[laughter] [sigh] [surprise-ah] [surprise-wa] [question-ah] [dissatisfaction-hnn]`.

## Catatan penting
- Railway tidak punya GPU, jadi suara dibuat di CPU dan **lebih lambat** daripada Gemini. Pakai kualitas "Cepat" untuk teks panjang.
- Model memakai RAM sekitar beberapa GB. Railway menagih sesuai pemakaian CPU/RAM. Supaya hemat, aktifkan **Serverless / App Sleeping** di Settings: server tidur saat tidak dipakai, dan bangun lagi saat dibuka (pemuatan pertama jadi lebih lama).
- Hasil suara otomatis dihapus setelah 24 jam, sedangkan bank suara tetap tersimpan.
- Hanya clone suaramu sendiri atau suara orang yang sudah memberi izin.
