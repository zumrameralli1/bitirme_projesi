"""Takip sorularını ("peki yazın?") test eder: önceki soruyu sorar, ardından takip sorusunu arayüzle aynı yoldan cevaplar.

Kullanım (servis kapalıyken):  python test_takip.py
Çıktı: ekranda özet + sonuclar/takip_<tarih>.csv
Denetim otomatik ve kabadır: beklenen kelimeler geçiyor mu bakar. KALDI diyen satırı elle okuyun.
"""
import csv
import os
import re
import time
from datetime import datetime

import ask
from ortak import UYGULAMA

KLASOR = os.path.dirname(os.path.abspath(__file__))


def var_mi(metin, beklenen):
    """beklenen: 'a|b/c' -> a geçmeli VE (b veya c geçmeli). Sayılar tam eşleşir (4, 40 içinde sayılmaz)."""
    m = ask._kucuk(metin)

    def gecer(x):
        x = ask._kucuk(x.strip())
        return bool(re.search(rf"(?<![\d.,]){re.escape(x)}(?!\d|[.,]\d)", m)) if x.isdigit() else x in m
    return all(any(gecer(x) for x in grup.split("/")) for grup in beklenen.split("|"))


def main():
    with open(os.path.join(KLASOR, "sorular_takip.csv"), encoding="utf-8-sig") as f:
        sorular = list(csv.DictReader(f))
    ayar = dict(model=UYGULAMA["model"], think=UYGULAMA["think"], profil=UYGULAMA["profil"])
    os.makedirs(os.path.join(KLASOR, "sonuclar"), exist_ok=True)
    cikti = os.path.join(KLASOR, "sonuclar", f"takip_{datetime.now():%Y%m%d-%H%M}.csv")
    gecen = 0
    with open(cikti, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "onceki_soru", "takip_sorusu", "cozulen_soru", "cozum_dogru", "cevap", "cevap_dogru", "sure_sn", "beklenen"])
        for s in sorular:
            ilk = ask.cevapla(s["onceki_soru"], prompt=UYGULAMA["prompt"], **ayar)["cevap"]
            t0 = time.time()
            gecmis = [{"rol": "kullanici", "metin": s["onceki_soru"]}, {"rol": "asistan", "metin": ilk}]
            cozulen = ask.takip_sorusunu_coz(s["takip_sorusu"], gecmis, **ayar)
            cevap = ask.cevapla(cozulen, prompt=UYGULAMA["prompt"], baglam=ask.sohbet_baglami(gecmis, s["takip_sorusu"]), **ayar)["cevap"]
            sure = time.time() - t0
            c1, c2 = var_mi(cozulen, s["cozumde_olmali"]), var_mi(cevap, s["cevapta_olmali"])
            gecen += c1 and c2
            print(f"[{s['id']}] {'GEÇTİ' if c1 and c2 else 'KALDI'}  {s['takip_sorusu']}  ->  {cozulen}  ({sure:.1f} sn)")
            if not c2:
                print(f"       cevap: {' '.join(cevap.split())[:200]}")
                print(f"       beklenen: {s['aciklama']}")
            w.writerow([s["id"], s["onceki_soru"], s["takip_sorusu"], cozulen, int(c1), cevap, int(c2), f"{sure:.1f}", s["aciklama"]])
            f.flush()
    print(f"\nTakip testi: {gecen}/{len(sorular)} geçti. Ayrıntı: {cikti}")


if __name__ == "__main__":
    main()
