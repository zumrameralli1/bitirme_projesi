"""Kaikos web servisi: arayüz + soru-cevap API'si.

Çalıştırma (Ollama açık olmalı):
    python servis.py                 # http://127.0.0.1:8000 tarayıcıda açılır
    python servis.py --paylas        # aynı ağdaki telefon/bilgisayarlardan da erişilir (demo için)

Uç noktalar:
    GET  /                 arayüz (web/index.html)
    GET  /api/durum        model ve indeks hazır mı
    POST /api/sor          soru -> akan cevap (Server-Sent Events)
    POST /api/geri-bildirim  beğendim / beğenmedim (+ neden ve yorum)
    GET  /panel            istatistik paneli (yalnızca servisin çalıştığı bilgisayardan açılır)
    GET  /api/istatistik   panelin verisi (aynı kısıt)

Kayıtlar: kayitlar/sorgular.jsonl ve kayitlar/geri_bildirim.jsonl
(kişisel veri gibi görünen TC no, telefon, e-posta kayda yazılmadan maskelenir).
"""
import argparse
import asyncio
import json
import os
import re
import threading
import time
import uuid
import webbrowser
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal

import requests
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import ask
import istatistik
from ortak import (COLLECTION, EMBED_MODEL, OLLAMA_URL, UYGULAMA, chat_akis, model_yukle, qdrant,
                   son_embed_suresi, son_olcum)

KLASOR = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(KLASOR, "web")
KAYIT = os.path.join(KLASOR, "kayitlar")
MAKS_SORU = 1000

DURUM = {"hazir": False, "mesaj": "Model belleğe yükleniyor…", "parca_sayisi": None}
_qdrant = None
_qkilit = threading.Lock()   # gömülü Qdrant tek bağlantı: aramalar sırayla
_kkilit = threading.Lock()   # kayıt dosyasına sırayla yaz


# ---------- yardımcılar ----------

def maskele(t):
    """Kayıtlara kişisel veri yazılmasın (KVKK): TC kimlik no, telefon, e-posta, uzun numaralar."""
    if ask.KRIZ.search(ask._kucuk(t)):  # kendine zarar verme düşüncesi: mesajın kendisi hiç saklanmaz
        return "[ÖZEL MESAJ]"
    t = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[E-POSTA]", t)
    t = re.sub(r"(?<!\d)[1-9]\d{10}(?!\d)", "[TC-NO]", t)
    t = re.sub(r"(?<!\d)(?:\+?90[\s-]?)?0?5\d{2}[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)", "[TELEFON]", t)
    t = re.sub(r"(?<!\d)(?<!\d[.,])\d{9,10}(?!\d|[.,]\d)", "[NUMARA]", t)  # öğrenci no vb.; 394,66336 gibi sayılar korunur
    return t


def kaydet(dosya, kayit):
    os.makedirs(KAYIT, exist_ok=True)
    with _kkilit, open(os.path.join(KAYIT, dosya), "a", encoding="utf-8") as f:
        f.write(json.dumps(kayit, ensure_ascii=False) + "\n")


def alan_etiketi(alan):
    a = ask._kucuk(alan or "")
    if "lisansustu" in a:
        return "Lisansüstü"
    if a == ask.PERSONEL_ALAN:
        return "Personel"
    yeni = {"okul": "Okul", "raporlar": "Raporlar", "duyurular": "Duyurular", "ekip": "Genel bilgiler"}
    if a in yeni:
        return yeni[a]
    if "aday" in a:
        return "Aday öğrenci"
    if "kampus" in a or "kampüs" in a:
        return "Kampüs yaşamı"
    if "öğrenci" in a or "ogrenci" in a or "akademik" in a:
        return "Öğrenci işleri"
    if "bolum" in a or "bölüm" in a:
        return "Bölümler"
    if "genel" in a:
        return "Genel bilgiler"
    return (alan or "").replace("_", " ").capitalize()


def kisa_baslik(b, birim=""):
    """'YBS Bölümü: genel bilgi, bölüm başkanı, ...' gibi uzun başlıkların yalnızca belge adını gösterir."""
    if birim and b.startswith(birim + ": "):  # birim kartta ayrıca yazıyor
        b = re.sub(r" \[[^\]]*\]$", "", b[len(birim) + 2:])
        return b if len(b) <= 110 else b[:110].rsplit(" ", 1)[0] + "…"
    return b.split(": ", 1)[0] if len(b) > 70 and ": " in b else b


def belge_linki(url, sayfa):
    """PDF bağlantısı doğrudan ilgili sayfada açılsın."""
    if not url.startswith(("http://", "https://")):
        return ""
    return f"{url}#page={sayfa}" if sayfa and url.lower().endswith(".pdf") else url


def kaynak_karti(no, skor, p):
    metin = ask.takvim_duzelt(p.get("metin", ""))
    bolum = ""
    m = re.match(r"\s*(?:\[Bölüm:\s*(?P<a>.*?)\]|##\s+(?P<b>[^\n]+)(?=\n))\s*", metin)
    if m:
        bolum, metin = m.group("a") or m.group("b"), metin[m.end():]
    metin = re.sub(r"[ \t]+", " ", metin).strip()
    baslik = kisa_baslik(p.get("baslik", ""), p.get("birim", ""))
    if ask.ekip_ozeti(p) and "özet" not in ask._kucuk(baslik):  # kısaltırken "özet" sözcüğü düşmesin
        baslik += " (özet)"
    return {
        "no": no,
        "baslik": baslik,
        "birim": "" if ask.ekip_ozeti(p) else p.get("birim", ""),  # özeti okulun birimi yazmadı
        "alan": alan_etiketi(p.get("alan", "")),
        "sayfa": p.get("sayfa"),
        "bolum": bolum,
        "tarih": p.get("tarih", ""),
        "url": belge_linki(p.get("url") or "", p.get("sayfa")),
        "metin": metin[:2000],
        "skor": round(float(skor), 3),
    }


def sse(olay):
    return f"data: {json.dumps(olay, ensure_ascii=False)}\n\n"


# ---------- cevap üretimi (ayrı iş parçacığında çalışır) ----------

def temiz_akis(akis, kaynak_sayisi):
    """Canlı yazımda "[NOT]" gibi etiketleri ve olmayan kaynak numaralarını ekrana hiç yazmadan siler: açılan köşeli parantez kapanana kadar bekletilir."""
    def sil(t):
        return ask.olmayan_kaynak(ask.ETIKET.sub("", t), kaynak_sayisi)
    bekleyen = ""
    try:
        for parca in akis:
            if not parca:
                yield parca
                continue
            bekleyen += parca
            i = bekleyen.rfind("[")
            if i >= 0 and "]" not in bekleyen[i:] and len(bekleyen) - i < 40:
                kes = len(bekleyen[:i].rstrip())
            else:
                kes = len(bekleyen.rstrip())  # sondaki boşluk da bekler; ardından silinecek bir etiket gelebilir
            hazir, bekleyen = sil(bekleyen[:kes]), bekleyen[kes:]
            if hazir:
                yield hazir
        if sil(bekleyen).strip():
            yield sil(bekleyen)
    finally:
        akis.close()


def uret(soru, gecmis, iptal, kayit):
    """Olayları sırayla üretir: aşama -> (arama) -> kaynaklar -> parça... -> bitti."""
    t0 = time.time()
    soru = ask.turkce.duzelt(soru)  # "hazirlik sinifi" -> "hazırlık sınıfı"
    hazir_cevap = ask.sohbet_cevabi(soru, sohbette=bool(gecmis))
    if hazir_cevap:  # "merhaba", "teşekkürler", "sen kimsin?": belge aranmaz, model çağrılmaz
        kayit["sohbet"] = True
        kayit["cevap"] = hazir_cevap
        yield {"tur": "kaynaklar", "liste": []}
        yield {"tur": "parca", "metin": hazir_cevap}
        return
    tur = ask.mesaj_turu(soru, gecmis, UYGULAMA["model"], UYGULAMA["profil"])
    if iptal.is_set():
        return
    if tur != "OKUL":  # "seni kim yaptı?", "ben Serhat, YBS'de hocayım": belge aranmaz, kendi tanıtımından cevap verir
        yield {"tur": "asama", "metin": "Cevap yazılıyor…"}
        kayit["sohbet"], kayit["mesaj_turu"] = True, tur
        kayit["cevap"] = ask.sohbet_yanitla(soru, gecmis, UYGULAMA["model"], UYGULAMA["profil"])
        yield {"tur": "kaynaklar", "liste": []}
        yield {"tur": "parca", "metin": kayit["cevap"]}
        return
    arama_sorusu = soru
    if gecmis:
        yield {"tur": "asama", "metin": "Soru önceki konuşmaya göre anlaşılıyor…"}
        arama_sorusu = ask.takip_sorusunu_coz(soru, gecmis, model=UYGULAMA["model"],
                                             think=UYGULAMA["think"], profil=UYGULAMA["profil"])
        kayit["ollama_takip"] = son_olcum()
        if arama_sorusu != soru:
            yield {"tur": "arama", "soru": arama_sorusu}
    baglam = ask.sohbet_baglami(gecmis, soru)
    kayit["arama_sorusu"] = arama_sorusu
    if iptal.is_set():
        return

    yield {"tur": "asama", "metin": "Kaynaklar aranıyor…"}
    t1 = time.time()
    with _qkilit:
        liste = ask.ders_plani.liste_cevabi(arama_sorusu, baglam, _qdrant)
    if liste:  # yalın ders listesi: okulun belgesinden aynen gelir, modele yazdırılmaz
        kayit["cevap"], kayit["ders_listesi"] = liste[0], True
        kayit["kaynaklar"] = [{"baslik": p.get("baslik"), "alan": p.get("alan"), "sayfa": p.get("sayfa"), "skor": round(float(s), 3)} for s, p in liste[1]]
        yield {"tur": "kaynaklar", "liste": [kaynak_karti(i, s, p) for i, (s, p) in enumerate(liste[1], start=1)]}
        yield {"tur": "parca", "metin": liste[0]}
        return
    calisan = kayit["calisan"] = ask.calisan_mi(arama_sorusu, baglam, UYGULAMA["model"], UYGULAMA["profil"])
    if iptal.is_set():
        return
    with _qkilit:
        kaynaklar = ask.kaynaklari_getir(arama_sorusu, client=_qdrant, baglam=baglam, calisan=calisan)
    if UYGULAMA["think"] and not ask.kaynak_yetersiz(kaynaklar):
        cumleler = ask.arama_cumleleri(arama_sorusu, UYGULAMA["model"], UYGULAMA["profil"], baglam, calisan)
        if iptal.is_set():
            return
        with _qkilit:
            kaynaklar = ask.kaynak_ekle(kaynaklar, cumleler, client=_qdrant, baglam=arama_sorusu + " " + baglam, calisan=calisan)
        kayit["ek_aramalar"] = cumleler
    kayit["sure_arama"] = round(time.time() - t1, 2)
    kayit["sure_embed"] = son_embed_suresi()
    kayit["kaynaklar"] = [{"baslik": p.get("baslik"), "alan": p.get("alan"), "sayfa": p.get("sayfa"),
                           "skor": round(float(s), 3)} for s, p in kaynaklar]

    if ask.kaynak_yetersiz(kaynaklar):
        kayit["yonlendirme"] = True
        kayit["cevap"] = ask.YONLENDIRME
        yield {"tur": "kaynaklar", "liste": []}
        yield {"tur": "parca", "metin": ask.YONLENDIRME}
        return

    yield {"tur": "kaynaklar", "liste": [kaynak_karti(i, s, p) for i, (s, p) in enumerate(kaynaklar, start=1)]}
    yield {"tur": "asama", "metin": "Kaynaklar okunuyor, cevap düşünülüyor…" if UYGULAMA["think"] else "Cevap yazılıyor…"}
    mesajlar = ask.mesajlari_kur(arama_sorusu, kaynaklar, UYGULAMA["prompt"], baglam, calisan)
    t2 = time.time()
    parcalar = []
    akis = temiz_akis(chat_akis(mesajlar, model=UYGULAMA["model"], think=UYGULAMA["think"], profil=UYGULAMA["profil"]), len(kaynaklar))
    try:
        for parca in akis:
            if iptal.is_set():
                kayit["durduruldu"] = True
                break
            if not parca:  # model düşünüyor
                continue
            if not parcalar:
                kayit["sure_ilk_kelime"] = round(time.time() - t0, 2)
            parcalar.append(parca)
            yield {"tur": "parca", "metin": parca}
        else:  # cevap yarıda kesilmediyse: bilgi yoksa nereye sorulacağı eklenir
            ek = ask.yonlendirme_eki(arama_sorusu, "".join(parcalar), calisan)
            if ek:
                parcalar.append(ek)
                yield {"tur": "parca", "metin": ek}
    finally:
        akis.close()  # kullanıcı durdurduysa Ollama bağlantısı kapanır, model üretmeyi bırakır
        kayit["sure_model"] = round(time.time() - t2, 2)
        kayit["ollama"] = son_olcum()  # yükleme / prompt / üretim süreleri ve token/sn
        kayit["cevap"] = "".join(parcalar)


# ---------- uygulama ----------

def _isindir():
    """Arka planda: Ollama açılana kadar dener, modeli ve embedding modelini belleğe alır."""
    while True:
        try:
            model_yukle(UYGULAMA["model"])
            DURUM.update(hazir=True, mesaj="Hazır")
            return
        except requests.ConnectionError:
            DURUM.update(hazir=False, mesaj="Ollama'ya ulaşılamıyor. Ollama'yı açın; servis kendiliğinden bağlanacak.")
        except Exception as e:  # model yok vb.
            DURUM.update(hazir=False, mesaj=f"Model yüklenemedi: {e}")
        time.sleep(5)


@asynccontextmanager
async def lifespan(app):
    global _qdrant
    try:
        _qdrant = qdrant()
        DURUM["parca_sayisi"] = _qdrant.count(COLLECTION).count
    except Exception as e:
        DURUM["mesaj"] = ("İndeks açılamadı. Önce ingest.py çalıştırılmalı; ingest.py veya test_run.py "
                          f"şu an açıksa kapatın. ({e})")
        _qdrant = None
    if _qdrant is not None:
        threading.Thread(target=_isindir, daemon=True).start()
    yield
    if _qdrant is not None:
        _qdrant.close()


app = FastAPI(title="Kaikos", lifespan=lifespan)
app.mount("/varlik", StaticFiles(directory=os.path.join(WEB, "varlik")), name="varlik")  # yazı tipi (internet gerekmez)


def yerel_mi(request):
    """Panel sorulan soruları gösterir; --paylas ile açıkken ağdaki diğer cihazlar göremesin."""
    return request.client is not None and request.client.host in ("127.0.0.1", "::1")


class Mesaj(BaseModel):
    rol: Literal["kullanici", "asistan"]
    metin: str = Field(max_length=6000)


class SoruIstegi(BaseModel):
    soru: str = Field(min_length=1, max_length=MAKS_SORU)
    gecmis: list[Mesaj] = Field(default_factory=list, max_length=40)
    oturum: str | None = Field(default=None, max_length=64)


class GeriBildirim(BaseModel):
    id: str = Field(max_length=64)
    puan: Literal[1, -1]
    neden: Literal["yanlis", "eksik", "eski", "diger"] | None = None
    yorum: str | None = Field(default=None, max_length=1000)


@app.get("/")
def anasayfa():
    return FileResponse(os.path.join(WEB, "index.html"), headers={"Cache-Control": "no-cache"})


@app.get("/panel")
def panel(request: Request):
    if not yerel_mi(request):
        return JSONResponse({"hata": "Panel yalnızca servisin çalıştığı bilgisayardan açılır."}, status_code=403)
    return FileResponse(os.path.join(WEB, "panel.html"), headers={"Cache-Control": "no-cache"})


@app.get("/api/istatistik")
def api_istatistik(request: Request):
    if not yerel_mi(request):
        return JSONResponse({"hata": "Yetkisiz."}, status_code=403)
    return istatistik.hesapla(KAYIT, alan_etiketi, kisa_baslik)


@app.get("/api/durum")
def durum():
    try:
        requests.get(f"{OLLAMA_URL}/api/tags", timeout=2).raise_for_status()
        ollama = True
    except Exception:
        ollama = False
    hazir = DURUM["hazir"] and ollama and _qdrant is not None
    mesaj = DURUM["mesaj"] if (ollama or _qdrant is None) else "Ollama'ya ulaşılamıyor. Ollama'yı açın."
    return {"hazir": hazir, "mesaj": "Hazır" if hazir else mesaj, "model": UYGULAMA["model"],
            "embedding": EMBED_MODEL, "parca_sayisi": DURUM["parca_sayisi"]}


@app.post("/api/sor")
async def sor(istek: SoruIstegi, request: Request):
    if _qdrant is None:
        return JSONResponse({"hata": DURUM["mesaj"]}, status_code=503)
    soru = istek.soru.strip()
    gecmis = [m.model_dump() for m in istek.gecmis[-20:]]
    cevap_id = uuid.uuid4().hex[:12]
    kayit = {"id": cevap_id, "zaman": datetime.now().isoformat(timespec="seconds"), "oturum": istek.oturum,
             "model": UYGULAMA["model"], "profil": UYGULAMA["profil"], "prompt": UYGULAMA["prompt"],
             "soru": soru, "takip": bool(gecmis)}
    iptal = threading.Event()
    kuyruk: asyncio.Queue = asyncio.Queue()
    dongu = asyncio.get_running_loop()
    t0 = time.time()

    def isci():
        uretec = uret(soru, gecmis, iptal, kayit)
        try:
            for olay in uretec:
                if iptal.is_set():
                    kayit["durduruldu"] = True
                    break
                dongu.call_soon_threadsafe(kuyruk.put_nowait, olay)
        except requests.ConnectionError:
            kayit["hata"] = "ollama"
            dongu.call_soon_threadsafe(kuyruk.put_nowait, {
                "tur": "hata", "metin": "Model servisine (Ollama) ulaşılamadı. Ollama açık mı kontrol edip tekrar sorun."})
        except Exception as e:
            kayit["hata"] = str(e)[:300]
            dongu.call_soon_threadsafe(kuyruk.put_nowait, {
                "tur": "hata", "metin": "Cevap üretilirken bir hata oluştu. Soruyu tekrar gönderin."})
        finally:
            uretec.close()
            kayit["sure_toplam"] = round(time.time() - t0, 2)
            kayit["soru"] = maskele(kayit["soru"])
            kayit["arama_sorusu"] = maskele(kayit.get("arama_sorusu", ""))
            kaydet("sorgular.jsonl", kayit)
            dongu.call_soon_threadsafe(kuyruk.put_nowait, None)

    threading.Thread(target=isci, daemon=True).start()

    async def akis():
        try:
            while True:
                try:
                    olay = await asyncio.wait_for(kuyruk.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    if await request.is_disconnected():
                        iptal.set()
                        return
                    continue
                if olay is None:
                    yield sse({"tur": "bitti", "id": cevap_id, "sure": round(time.time() - t0, 1),
                               "yonlendirme": bool(kayit.get("yonlendirme")), "sohbet": bool(kayit.get("sohbet"))})
                    return
                yield sse(olay)
        finally:
            iptal.set()  # bağlantı koptu veya "Durdur" -> üretim durur

    return StreamingResponse(akis(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/geri-bildirim")
def geri_bildirim(gb: GeriBildirim):
    kaydet("geri_bildirim.jsonl", {"zaman": datetime.now().isoformat(timespec="seconds"), "id": gb.id,
                                   "puan": gb.puan, "neden": gb.neden, "yorum": maskele(gb.yorum or "")})
    return {"tamam": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    ap.add_argument("--paylas", action="store_true", help="Aynı ağdaki diğer cihazlardan erişime aç (0.0.0.0)")
    ap.add_argument("--tarayici-acma", action="store_true", help="Tarayıcıyı otomatik açma")
    a = ap.parse_args()
    import uvicorn
    host = "0.0.0.0" if a.paylas else "127.0.0.1"
    adres = f"http://127.0.0.1:{a.port}"
    print(f"Kaikos: {adres}  (model: {UYGULAMA['model']}, durdurmak için Ctrl+C)")
    if a.paylas:
        print("Aynı ağdaki cihazlardan: http://<bu bilgisayarın IP adresi>:%d  (IP için: ipconfig)" % a.port)
    if not a.tarayici_acma:
        threading.Timer(1.5, lambda: webbrowser.open(adres)).start()
    uvicorn.run(app, host=host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
