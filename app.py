"""Suara Studio Gratis - server web (FastAPI) untuk Railway.

Mesin suara: OmniVoice (k2-fsa, Apache-2.0) berjalan di CPU.
- Bank suara: contoh suara 3-10 detik per tokoh per emosi (clone suara + ekspresi).
- Buat suara: teks tanpa batas, dipecah per kalimat, disambung jadi satu WAV.
Data (bank suara, hasil, model) disimpan di Volume Railway yang dipasang di /data.
"""
import io
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import zipfile
import zlib
from queue import Queue

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel

DATA = os.environ.get("DATA_DIR", "/data")
BANK = os.environ.get("BANK_DIR") or os.path.join(DATA, "bank")
HASIL = os.path.join(DATA, "hasil")
os.environ.setdefault("HF_HOME", os.path.join(DATA, "hf"))  # di Colab di-set ke disk lokal       # model diunduh sekali, disimpan di Volume
for d in (BANK, HASIL):
    os.makedirs(d, exist_ok=True)

SANDI = os.environ.get("APP_PASSWORD", "")                      # wajib diisi supaya orang lain tidak bisa pakai
SR = 24000
EMOSI = ["biasa", "ceria", "sedih", "marah", "takut", "berbisik", "seram", "semangat", "puitis", "lucu"]
TEMPO_EMOSI = {"sedih": 0.9, "puitis": 0.88, "seram": 0.9, "berbisik": 0.95, "semangat": 1.08, "ceria": 1.05,
               "lucu": 1.06}

app = FastAPI(title="Suara Studio Gratis")

# ------------------------------------------------------------------ model (dimuat di latar belakang)
MODEL = {"obj": None, "status": "memuat", "galat": ""}


def _muat_model():
    try:
        import torch
        from omnivoice import OmniVoice
        if torch.cuda.is_available():                                  # Colab / server dengan GPU
            MODEL["obj"] = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda:0", dtype=torch.float16)
        else:                                                          # Railway (CPU)
            torch.set_num_threads(max(1, os.cpu_count() or 1))
            MODEL["obj"] = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cpu", dtype=torch.float32)
        MODEL["status"] = "siap"
        print("Model OmniVoice siap", flush=True)
    except Exception as e:  # noqa: BLE001
        MODEL["status"] = "gagal"
        MODEL["galat"] = f"{type(e).__name__}: {e}"
        print("Gagal memuat model:", MODEL["galat"], flush=True)


threading.Thread(target=_muat_model, daemon=True).start()


def cek_sandi(sandi):
    if SANDI and sandi != SANDI:
        raise HTTPException(401, "Sandi salah")


# ------------------------------------------------------------------ bank suara
def aman(nama):
    n = re.sub(r"[^\w\- ]", "", str(nama or ""), flags=re.UNICODE).strip()
    return n[:40]


def folder_tokoh(nama):
    n = aman(nama)
    if not n:
        raise HTTPException(400, "Nama tokoh kosong")
    return os.path.join(BANK, n)


def daftar_bank():
    hasil = {}
    for n in sorted(os.listdir(BANK)):
        f = os.path.join(BANK, n)
        if os.path.isdir(f):
            hasil[n] = sorted(x[:-4] for x in os.listdir(f) if x.endswith(".wav"))
    return {k: v for k, v in hasil.items() if v}


def ke_wav(src, dst, maks=12.0):
    """Ubah rekaman apa pun (webm/m4a/mp3/wav) jadi WAV mono 24 kHz, maksimal 12 detik."""
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-ac", "1", "-ar", str(SR), "-t", str(maks),
                        "-af", "silenceremove=start_periods=1:start_threshold=-45dB,loudnorm=I=-18:TP=-2", dst], capture_output=True, text=True)
    if r.returncode != 0:
        raise HTTPException(400, "File suara tidak bisa dibaca: " + r.stderr[-200:])
    return sf.info(dst).duration


# ------------------------------------------------------------------ antrian pembuatan suara (satu per satu)
TUGAS = {}
ANTRIAN = Queue()
_cache_prompt = {}


def pecah(teks, maks=220):
    teks = re.sub(r"\s+", " ", teks.replace("\r", "")).strip()
    kal = re.findall(r"[^.!?…]+[.!?…]*", teks) or [teks]
    hasil, buf = [], ""
    for k in kal:
        k = k.strip()
        if not k:
            continue
        while len(k) > maks:
            i = k.rfind(",", 0, maks)
            if i < 60:
                i = k.rfind(" ", 0, maks)
            if i < 1:
                i = maks
            if buf:
                hasil.append(buf)
                buf = ""
            hasil.append(k[: i + 1].strip())
            k = k[i + 1:].strip()
        if buf and len(buf) + len(k) + 1 > maks:
            hasil.append(buf)
            buf = k
        else:
            buf = (buf + " " + k).strip()
    if buf:
        hasil.append(buf)
    return hasil


def _contoh(nama, emosi):
    f = folder_tokoh(nama)
    ada = daftar_bank().get(aman(nama), [])
    if not ada:
        raise RuntimeError(f"Tokoh '{nama}' belum punya contoh suara.")
    pakai = emosi if emosi in ada else ("biasa" if "biasa" in ada else ada[0])
    txt = os.path.join(f, f"{pakai}.txt")
    teks = open(txt, encoding="utf-8").read().strip() if os.path.exists(txt) else ""
    return os.path.join(f, f"{pakai}.wav"), teks, pakai


def _prompt(model, ref, ref_teks, kunci):
    """Siapkan suara sekali saja (lebih cepat). Kalau versi OmniVoice tidak punya fungsi ini, pakai cara biasa."""
    stempel = os.path.getmtime(ref)
    if kunci in _cache_prompt and _cache_prompt[kunci][0] == stempel:
        return _cache_prompt[kunci][1]
    p = None
    try:
        p = model.create_voice_clone_prompt(ref_audio=ref, ref_text=ref_teks or None)
    except Exception as e:  # noqa: BLE001
        print("Info: create_voice_clone_prompt tidak dipakai:", e, flush=True)
    _cache_prompt[kunci] = (stempel, p)
    return p


def _kunci_acak(benih):
    import random
    random.seed(benih)
    np.random.seed(benih)
    try:
        import torch
        torch.manual_seed(benih)
    except Exception:  # noqa: BLE001
        pass


# ------------------------------------------------------------------ baca ekspresi otomatis dari naskah
KATA_EMOSI = {
    "marah": ["kurang ajar", "sialan", "brengsek", "keterlaluan", "beraninya", "awas kau", "awas kamu", "pergi kau",
              "diam kau", "dasar", "bodoh", "kesal", "marah", "geram", "bentak", "minggir", "jangan macam",
              "berhenti!", "keluar!", "heh!", "hei!", "woi"],
    "takut": ["takut", "tolong", "gemetar", "merinding", "lari", "siapa itu", "apa itu", "jangan mendekat",
              "ampun", "jangan ganggu", "aku mohon", "panik", "jantung berdebar", "keringat dingin"],
    "seram": ["hantu", "pocong", "kuntilanak", "genderuwo", "tuyul", "wewe", "setan", "arwah", "kuburan", "makam",
              "tengah malam", "gelap gulita", "sunyi", "darah", "mayat", "jeritan", "bayangan hitam", "misteri",
              "menyeramkan", "angker", "mencekam", "tiba-tiba lampu"],
    "sedih": ["sedih", "menangis", "nangis", "air mata", "meninggal", "wafat", "tiada", "rindu", "kangen",
              "kehilangan", "sendirian", "kesepian", "hancur", "kecewa", "maafkan", "selamat tinggal", "pilu",
              "duka", "terisak", "patah hati"],
    "ceria": ["senang", "bahagia", "gembira", "hore", "horee", "yey", "yeay", "asyik", "asik", "seru", "terima kasih",
              "makasih", "selamat ulang tahun", "senyum", "riang", "wah keren", "cantik sekali", "enak sekali"],
    "lucu": ["wkwk", "haha", "hihi", "hehe", "ngakak", "kocak", "konyol", "lucu", "lawak", "becanda", "bercanda",
             "kok bisa", "astaga naga", "lho kok"],
    "semangat": ["ayo", "semangat", "pasti bisa", "kita bisa", "berjuang", "maju", "jangan menyerah", "hebat",
                 "luar biasa", "gas", "mari kita", "siap", "juara", "menang"],
    "berbisik": ["berbisik", "bisik", "sst", "ssst", "pelan-pelan", "diam-diam", "jangan berisik", "pelankan suara",
                 "jangan keras"],
    "puitis": ["senja", "rembulan", "purnama", "bintang", "embun", "pelangi", "jiwa", "kalbu", "hening",
               "semilir", "angin malam", "fajar", "cakrawala", "dalam diam"],
}
POLA_PENANDA = re.compile(r"[\(\[]\s*(" + "|".join(EMOSI) + r")\s*[\)\]]", re.I)


def tebak_emosi(kal):
    k = " " + kal.lower() + " "
    skor = {e: sum(k.count(w) for w in ws) for e, ws in KATA_EMOSI.items()}
    seru = kal.count("!")
    if seru and (skor["marah"] or skor["semangat"]):
        skor["marah" if skor["marah"] >= skor["semangat"] else "semangat"] += seru
    if "?!" in kal or "!?" in kal:
        skor["takut"] += 1
    if kal.strip().endswith("...") or kal.strip().endswith("…"):
        skor["sedih"] += 0.5
        skor["seram"] += 0.5
    e, n = max(skor.items(), key=lambda x: x[1])
    return e if n >= 1 else "biasa"


def rapikan_tag(t):
    t = re.sub(r"\b(?:wk){2,}\w*|\b(?:ha){2,}\w*|\b(?:hi){2,}\w*|\b(?:he){2,}\w*", " [laughter] ", t, flags=re.I)
    t = re.sub(r"\bhu+f+t+\b", " [sigh] ", t, flags=re.I)
    return re.sub(r"\s+", " ", t).strip()


def rencana(teks, pilihan, rinci=False):
    """Pecah naskah per kalimat + tentukan emosi tiap kalimat.
    Penanda manual (sedih) / [marah] berlaku sampai penanda berikutnya atau ganti baris.
    Tiap kalimat dibuat terpisah supaya intonasi naik-turunnya utuh (tanya naik, seru tegas, titik turun)."""
    hasil = []
    for baris in teks.replace("\r", "").split("\n"):
        if not baris.strip():
            continue
        manual, isi_baris = None, []
        potongan = POLA_PENANDA.split(baris)               # [teks, emosi, teks, emosi, teks...]
        for i, isi in enumerate(potongan):
            if i % 2 == 1:
                manual = isi.lower()
                continue
            for kal in re.findall(r"[^.!?…]+[.!?…]*[\"']?", isi):
                kal = kal.strip()
                if not re.search(r"\w", kal):
                    continue
                e = manual or (tebak_emosi(kal) if pilihan == "otomatis" else pilihan)
                kal = rapikan_tag(kal)
                if isi_baris and isi_baris[-1][1] == e and len(isi_baris[-1][0]) < 14:   # "Halo." disambung ke berikutnya
                    isi_baris[-1][0] += " " + kal
                else:
                    isi_baris.append([kal, e])
        for j, (kal, e) in enumerate(isi_baris):
            pecahan = pecah(kal)
            for k, b in enumerate(pecahan):
                ujung = j == len(isi_baris) - 1 and k == len(pecahan) - 1
                hasil.append((b, e, ujung))
    return hasil if rinci else [(b, e) for b, e, _ in hasil]


# ------------------------------------------------------------------ nada & dinamika (naik-turun, keras-pelan, jeda)
NADA_EMOSI = {     # (geser nada semitone, kekerasan suara, pengali tempo, pengali jeda)
    "biasa": (0.0, 0.90, 1.00, 1.0), "ceria": (0.6, 0.95, 1.04, 0.85), "sedih": (-0.6, 0.78, 0.92, 1.4),
    "marah": (-0.3, 1.00, 1.04, 0.75), "takut": (0.5, 0.85, 1.07, 0.8), "berbisik": (0.0, 0.55, 0.95, 1.2),
    "seram": (-0.8, 0.75, 0.90, 1.5), "semangat": (0.4, 1.00, 1.06, 0.75), "puitis": (-0.3, 0.80, 0.88, 1.5),
    "lucu": (0.8, 0.95, 1.05, 0.8),
}


def _geser_nada(a, semi):
    if abs(semi) < 0.05:
        return a
    try:
        import librosa
        return librosa.effects.pitch_shift(a, sr=SR, n_steps=semi).astype(np.float32)
    except Exception:  # noqa: BLE001  (librosa tidak ada -> lewati, suara tetap jadi)
        return a


def _jeda_setelah(teks_b, emosi_b, ujung, dasar):
    t = teks_b.rstrip("\"' ")
    f = 1.8 if t.endswith(("…", "...")) else 1.15 if t.endswith(("?", "!")) else 1.0
    d = dasar * f * NADA_EMOSI.get(emosi_b, NADA_EMOSI["biasa"])[3]
    return d + (0.35 if ujung else 0.0)                     # ganti paragraf = napas lebih panjang


def _kerjakan(tid):
    t = TUGAS[tid]
    model = MODEL["obj"]
    try:
        bagian = rencana(t["teks"], t["emosi"], rinci=True)
        if not bagian:
            raise RuntimeError("Naskah kosong")
        hitung = {}
        for _, e, _u in bagian:
            hitung[e] = hitung.get(e, 0) + 1
        t.update(status="proses", total=len(bagian), selesai=0, emosi_naskah=hitung)
        potong, mulai, dipakai_semua = [], time.time(), set()
        nada = t.get("nada", True)
        for teks_b, emosi_b, ujung in bagian:
            if t.get("status") == "batal":
                return
            ref, ref_teks, dipakai = _contoh(t["nama"], emosi_b)
            dipakai_semua.add(dipakai)
            n_geser, n_keras, n_tempo, _ = NADA_EMOSI.get(emosi_b, NADA_EMOSI["biasa"])
            if dipakai != emosi_b:                           # tidak ada contoh emosi ini -> tiru lewat tempo
                faktor = TEMPO_EMOSI.get(emosi_b, n_tempo)
            else:                                            # sudah ada contoh -> cukup sentuhan halus
                faktor = 1 + (n_tempo - 1) * 0.5
            tempo = float(t["tempo"]) * (faktor if nada or dipakai != emosi_b else 1.0)
            prompt = _prompt(model, ref, ref_teks, (aman(t["nama"]), dipakai))
            t["sekarang"] = emosi_b
            # benih tetap per tokoh+emosi -> warna suara tokoh selalu sama di setiap video
            _kunci_acak(zlib.crc32(f"{aman(t['nama']).lower()}|{dipakai}".encode()) & 0x7FFFFFFF)
            arg = dict(text=teks_b, speed=tempo, num_step=int(t["langkah"]))
            if prompt is not None:
                arg["voice_clone_prompt"] = prompt
            else:
                arg["ref_audio"] = ref
                if ref_teks:
                    arg["ref_text"] = ref_teks
            a = np.asarray(model.generate(**arg)[0], dtype=np.float32)
            if nada:
                a = _geser_nada(a, n_geser if dipakai != emosi_b else n_geser * 0.5)
                a = a / (float(np.max(np.abs(a))) or 1.0) * n_keras      # keras-pelan sesuai emosi
            f = min(len(a) // 2, int(SR * 0.008))            # fade kecil supaya tidak ada bunyi klik
            if f:
                a[:f] *= np.linspace(0, 1, f)
                a[-f:] *= np.linspace(1, 0, f)
            jeda = _jeda_setelah(teks_b, emosi_b, ujung, float(t["jeda"])) if nada else float(t["jeda"])
            potong += [a, np.zeros(int(SR * jeda), dtype=np.float32)]
            t["selesai"] += 1
            t["detik_per_bagian"] = round((time.time() - mulai) / t["selesai"], 1)
        audio = np.concatenate(potong[:-1])
        audio = audio / (float(np.max(np.abs(audio))) or 1.0) * 0.95
        wav = os.path.join(HASIL, f"{tid}.wav")
        sf.write(wav, audio, SR, subtype="PCM_16")
        # versi MP3 kecil (±10x lebih ringan) supaya cepat diputar di HP
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", wav, "-codec:a", "libmp3lame", "-b:a", "128k",
                        os.path.join(HASIL, f"{tid}.mp3")], capture_output=True)
        t.update(status="selesai", durasi=round(len(audio) / SR, 1), proses=round(time.time() - mulai),
                 dipakai=", ".join(sorted(dipakai_semua)))
    except Exception as e:  # noqa: BLE001
        t.update(status="gagal", galat=f"{e}")
        print("Gagal membuat suara:", e, flush=True)


AKTIF = {"tid": None}


def _pekerja():
    while True:
        tid = ANTRIAN.get()
        try:
            t = TUGAS.get(tid)
            if not t or t.get("status") == "batal":
                continue
            while MODEL["status"] == "memuat":
                time.sleep(2)
            if MODEL["status"] != "siap":
                t.update(status="gagal", galat="Model gagal dimuat: " + MODEL["galat"])
            else:
                AKTIF["tid"] = tid
                _kerjakan(tid)
        except Exception as e:  # noqa: BLE001  (pekerja tidak boleh mati)
            print("Pekerja error:", e, flush=True)
        finally:
            AKTIF["tid"] = None
            try:
                _bersihkan()
            except Exception as e:  # noqa: BLE001
                print("Bersihkan error:", e, flush=True)


def _pastikan_pekerja():
    global PEKERJA
    if not PEKERJA.is_alive():
        print("Pekerja mati, dihidupkan ulang", flush=True)
        PEKERJA = threading.Thread(target=_pekerja, daemon=True)
        PEKERJA.start()


def _bersihkan():
    """Hapus hasil lebih dari 24 jam supaya Volume tidak penuh."""
    batas = time.time() - 86400
    for n in os.listdir(HASIL):
        p = os.path.join(HASIL, n)
        if os.path.getmtime(p) < batas:
            os.remove(p)
            TUGAS.pop(n.split(".")[0], None)


PEKERJA = threading.Thread(target=_pekerja, daemon=True)
PEKERJA.start()


# ------------------------------------------------------------------ API
@app.get("/", response_class=HTMLResponse)
def halaman():
    dasar = os.path.dirname(os.path.abspath(__file__))
    for p in (os.path.join(dasar, "static", "index.html"), os.path.join(dasar, "index.html"),
              os.path.join(os.getcwd(), "static", "index.html"), os.path.join(os.getcwd(), "index.html")):
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                return f.read()
    isi = ", ".join(sorted(os.listdir(dasar)))
    return HTMLResponse(
        "<h2>File index.html tidak ditemukan</h2><p>Upload index.html ke repo GitHub "
        "(boleh di folder <b>static/</b> atau langsung di luar). File yang ada sekarang: "
        f"{isi}</p>", status_code=500)


@app.get("/api/status")
def status(x_sandi: str = Header(default="")):
    _pastikan_pekerja()
    a = TUGAS.get(AKTIF["tid"] or "", {})
    sedang = {"selesai": a.get("selesai", 0), "total": a.get("total", 0),
              "detik_per_bagian": a.get("detik_per_bagian")} if a else None
    return {"sedang": sedang, "cpu": os.cpu_count(), "model": MODEL["status"], "galat": MODEL["galat"], "butuh_sandi": bool(SANDI),
            "sandi_ok": (not SANDI) or x_sandi == SANDI, "emosi": EMOSI, "antrian": ANTRIAN.qsize(),
            "permanen": os.path.ismount(DATA) or os.environ.get("SIMPAN_PERMANEN") == "1" or os.environ.get("RAILWAY_VOLUME_MOUNT_PATH") == DATA}


@app.get("/api/bank")
def bank(x_sandi: str = Header(default="")):
    cek_sandi(x_sandi)
    return daftar_bank()


@app.post("/api/contoh")
async def simpan_contoh(nama: str = Form(...), emosi: str = Form(...), transkrip: str = Form(""),
                        berkas: UploadFile = File(...), x_sandi: str = Header(default="")):
    cek_sandi(x_sandi)
    if emosi not in EMOSI:
        raise HTTPException(400, "Emosi tidak dikenal")
    f = folder_tokoh(nama)
    os.makedirs(f, exist_ok=True)
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(berkas.filename or "")[1] or ".bin") as tmp:
        shutil.copyfileobj(berkas.file, tmp)
    try:
        tujuan = os.path.join(f, f"{emosi}.wav")
        dur = ke_wav(tmp.name, tujuan + ".tmp.wav")
        if dur < 2.5:
            os.remove(tujuan + ".tmp.wav")
            raise HTTPException(400, f"Contoh terlalu pendek ({dur:.1f} detik). Minimal 3 detik.")
        os.replace(tujuan + ".tmp.wav", tujuan)
        with open(os.path.join(f, f"{emosi}.txt"), "w", encoding="utf-8") as fh:
            fh.write(transkrip.strip())
    finally:
        os.unlink(tmp.name)
    return {"ok": True, "durasi": round(dur, 1), "bank": daftar_bank()}


@app.delete("/api/contoh")
def hapus_contoh(nama: str, emosi: str, x_sandi: str = Header(default="")):
    cek_sandi(x_sandi)
    f = folder_tokoh(nama)
    for ext in (".wav", ".txt"):
        p = os.path.join(f, aman(emosi) + ext)
        if os.path.exists(p):
            os.remove(p)
    if os.path.isdir(f) and not os.listdir(f):
        os.rmdir(f)
    return {"ok": True, "bank": daftar_bank()}


@app.get("/api/contoh.wav")
def dengar_contoh(nama: str, emosi: str, sandi: str = ""):
    cek_sandi(sandi)
    p = os.path.join(folder_tokoh(nama), aman(emosi) + ".wav")
    if not os.path.exists(p):
        raise HTTPException(404, "Tidak ada")
    return FileResponse(p, media_type="audio/wav")


class Permintaan(BaseModel):
    nama: str
    emosi: str = "otomatis"
    teks: str
    tempo: float = 1.0
    jeda: float = 0.3
    kualitas: str = "cepat"
    nada: bool = True


@app.post("/api/buat")
def buat(p: Permintaan, x_sandi: str = Header(default="")):
    cek_sandi(x_sandi)
    if not p.teks.strip():
        raise HTTPException(400, "Narasi kosong")
    if aman(p.nama) not in daftar_bank():
        raise HTTPException(400, "Tokoh belum punya contoh suara")
    tid = uuid.uuid4().hex[:12]
    TUGAS[tid] = {"status": "antri", "nama": p.nama, "emosi": p.emosi, "teks": p.teks,
                  "tempo": min(1.4, max(0.6, p.tempo)), "jeda": min(1.0, max(0.0, p.jeda)),
                  "langkah": 32 if p.kualitas == "terbaik" else 16, "nada": p.nada, "dibuat": time.time()}
    ANTRIAN.put(tid)
    return {"id": tid, "posisi": ANTRIAN.qsize()}


@app.get("/api/tugas/{tid}")
def tugas(tid: str, x_sandi: str = Header(default="")):
    cek_sandi(x_sandi)
    t = TUGAS.get(tid)
    if not t:
        raise HTTPException(404, "Tugas tidak ditemukan (mungkin server baru restart)")
    hasil = {k: v for k, v in t.items() if k not in ("teks",)}
    if t["status"] == "antri":
        antre = [x for x in list(ANTRIAN.queue) if TUGAS.get(x, {}).get("status") == "antri"]
        hasil["posisi"] = antre.index(tid) + 1 if tid in antre else 1
    return hasil


@app.post("/api/batal/{tid}")
def batal(tid: str, x_sandi: str = Header(default="")):
    cek_sandi(x_sandi)
    t = TUGAS.get(tid)
    if t and t["status"] in ("antri", "proses"):
        t["status"] = "batal"
    return {"ok": True}


@app.post("/api/batal-semua")
def batal_semua(x_sandi: str = Header(default="")):
    cek_sandi(x_sandi)
    n = 0
    for t in TUGAS.values():
        if t["status"] in ("antri", "proses"):
            t["status"] = "batal"
            n += 1
    return {"ok": True, "dibatalkan": n}


@app.get("/api/hasil/{tid}.mp3")
def hasil_mp3(tid: str, sandi: str = "", nama: str = "suara", unduh: int = 0):
    cek_sandi(sandi)
    p = os.path.join(HASIL, re.sub(r"[^a-f0-9]", "", tid) + ".mp3")
    if not os.path.exists(p):
        raise HTTPException(404, "File tidak ada")
    if unduh:
        return FileResponse(p, media_type="audio/mpeg", filename=(aman(nama) or "suara") + ".mp3")
    return FileResponse(p, media_type="audio/mpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/hasil/{tid}.wav")
def hasil(tid: str, sandi: str = "", nama: str = "suara", unduh: int = 0):
    cek_sandi(sandi)
    p = os.path.join(HASIL, re.sub(r"[^a-f0-9]", "", tid) + ".wav")
    if not os.path.exists(p):
        raise HTTPException(404, "File tidak ada (lebih dari 24 jam dihapus)")
    if unduh:
        return FileResponse(p, media_type="audio/wav", filename=(aman(nama) or "suara") + ".wav")
    return FileResponse(p, media_type="audio/wav", headers={"Cache-Control": "no-store"})


# ------------------------------------------------------------------ cadangan bank suara
@app.get("/api/cadangan")
def cadangan(sandi: str = ""):
    cek_sandi(sandi)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for n, es in daftar_bank().items():
            for e in es:
                for ext in (".wav", ".txt"):
                    p = os.path.join(BANK, n, e + ext)
                    if os.path.exists(p):
                        z.write(p, f"{n}/{e}{ext}")
    buf.seek(0)
    nama = "cadangan-suara-" + time.strftime("%Y%m%d") + ".zip"
    return StreamingResponse(buf, media_type="application/zip",
                             headers={"Content-Disposition": f'attachment; filename="{nama}"'})


@app.post("/api/pulihkan")
async def pulihkan(berkas: UploadFile = File(...), x_sandi: str = Header(default="")):
    cek_sandi(x_sandi)
    data = await berkas.read()
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise HTTPException(400, "File bukan cadangan .zip")
    jumlah = 0
    for info in z.infolist():
        bagian = info.filename.replace("\\", "/").strip("/").split("/")
        if len(bagian) != 2 or info.file_size > 20_000_000:
            continue
        n, berkas_nama = aman(bagian[0]), bagian[1]
        e, ext = os.path.splitext(berkas_nama)
        if not n or e not in EMOSI or ext not in (".wav", ".txt"):
            continue
        os.makedirs(os.path.join(BANK, n), exist_ok=True)
        with open(os.path.join(BANK, n, e + ext), "wb") as fh:
            fh.write(z.read(info))
        jumlah += ext == ".wav"
    _cache_prompt.clear()
    return {"ok": True, "jumlah": jumlah, "bank": daftar_bank()}


class Naskah(BaseModel):
    teks: str
    emosi: str = "otomatis"


@app.post("/api/deteksi")
def deteksi(n: Naskah, x_sandi: str = Header(default="")):
    cek_sandi(x_sandi)
    return {"bagian": [{"teks": b, "emosi": e} for b, e in rencana(n.teks, n.emosi)]}
