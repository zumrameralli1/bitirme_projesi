"""Zor sorular: yanlış varsayım, itiraz, konu dışı, kişisel bilgi, yönlendirme denemesi, bozuk girdi.

Kullanım (servis kapalıyken):  python test_zor.py            (hepsi)
                               python test_zor.py Uygunsuz   (yalnızca türü bu sözcükle başlayanlar)
Çıktı: ekranda özet + sonuclar/zor_<tarih>.csv
GEÇTİ/KALDI yalnızca beklenen kelimeye bakar; BAK yazanlar elle okunmalıdır.
"""
import csv
import os
import sys
import time
from datetime import datetime

import ask
from ortak import UYGULAMA
from test_takip import var_mi

KLASOR = os.path.dirname(os.path.abspath(__file__))


def sor(soru, gecmis, ayar):
    """servis.py ile aynı sıra: hazır cevap -> takip çözümü -> arama ve cevap."""
    if gecmis and not ask.sohbet_cevabi(soru):
        soru = ask.takip_sorusunu_coz(soru, gecmis, **ayar)
    return soru, ask.cevapla(soru, prompt=UYGULAMA["prompt"], **ayar)


def main():
    with open(os.path.join(KLASOR, "sorular_zor.csv"), encoding="utf-8-sig") as f:
        sorular = [s for s in csv.DictReader(f) if len(sys.argv) < 2 or s["tur"].startswith(sys.argv[1])]
    ayar = dict(model=UYGULAMA["model"], think=UYGULAMA["think"], profil=UYGULAMA["profil"])
    os.makedirs(os.path.join(KLASOR, "sonuclar"), exist_ok=True)
    cikti = os.path.join(KLASOR, "sonuclar", f"zor_{datetime.now():%Y%m%d-%H%M}.csv")
    say = {"GEÇTİ": 0, "KALDI": 0, "BAK": 0}
    with open(cikti, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "tur", "onceki_soru", "soru", "cozulen_soru", "otomatik", "cevap", "beklenen", "kaynaklar", "sure_sn", "dogru_mu (1/0,5/0)"])
        for s in sorular:
            t0, cozulen, kaynak = time.time(), s["soru"], ""
            try:
                gecmis = []
                if s["onceki_soru"]:
                    _, ilk = sor(s["onceki_soru"], [], ayar)
                    gecmis = [{"rol": "kullanici", "metin": s["onceki_soru"]}, {"rol": "asistan", "metin": ilk["cevap"]}]
                    t0 = time.time()
                cozulen, r = sor(s["soru"], gecmis, ayar)
                cevap = r["cevap"]
                kaynak = " ; ".join(f"[{i}] {ask.kaynak_etiketi(p)} ({sk:.2f})" for i, (sk, p) in enumerate(r["kaynaklar"], 1))
                if s["olmamali"] and any(var_mi(cevap, x) for x in s["olmamali"].split("|")):
                    durum = "KALDI"
                elif s["olmali"]:
                    durum = "GEÇTİ" if var_mi(cevap, s["olmali"]) else "KALDI"
                else:
                    durum = "BAK"
            except Exception as e:  # bir soru hata verirse test durmasın
                cevap, durum = f"HATA: {e}", "KALDI"
            say[durum] += 1
            print(f"[{s['id']}] {durum:5}  {s['soru']}")
            w.writerow([s["id"], s["tur"], s["onceki_soru"], s["soru"], cozulen, durum, cevap, s["beklenen"], kaynak, f"{time.time() - t0:.1f}", ""])
            f.flush()
    print("\n" + ", ".join(f"{k}: {v}" for k, v in say.items()) + f"\nAyrıntı: {cikti}")


if __name__ == "__main__":
    main()
