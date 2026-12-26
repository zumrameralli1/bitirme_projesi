"""Kör test: kor_test.txt içindeki soruları arayüzle aynı yoldan sorar, puanlamaya hazır CSV yazar.

Kullanım (servis kapalıyken):  python test_kor.py            # kor_test.txt
                               python test_kor.py kor_test_1.txt
Kural: sorular sistemi ayarlayan kişiye gösterilmeden yazılır, bir kez çalıştırılır, sonucu görüp ayar yapılmaz.
Satır biçimi: soru | doğru cevap ya da soru kodu. Çok turlu soruda turlar " >> " ile ayrılır; her tur ayrı satıra yazılır.
"""
import csv
import os
import sys
import time
from datetime import datetime

import ask
from ortak import UYGULAMA

KLASOR = os.path.dirname(os.path.abspath(__file__))


def sor(soru, gecmis, ayar):
    """Servisle aynı sıra: hazır cevap -> takip sorusunu çöz -> cevapla. (çözülen soru, sonuç) döner."""
    baglam, soru = "", ask.turkce.duzelt(soru)
    if not ask.sohbet_cevabi(soru, sohbette=bool(gecmis)):
        if ask.mesaj_turu(soru, gecmis[-20:], ayar["model"], ayar["profil"]) != "OKUL":
            return soru, {"cevap": ask.sohbet_yanitla(soru, gecmis[-20:], ayar["model"], ayar["profil"]), "kaynaklar": []}
    if gecmis and not ask.sohbet_cevabi(soru, sohbette=True):
        baglam = ask.sohbet_baglami(gecmis[-20:], soru)
        soru = ask.takip_sorusunu_coz(soru, gecmis[-20:], model=ayar["model"], think=ayar["think"], profil=ayar["profil"])
    return soru, ask.cevapla(soru, baglam=baglam, **ayar)


def main():
    dosya = sys.argv[1] if len(sys.argv) > 1 else "kor_test.txt"
    with open(os.path.join(KLASOR, dosya), encoding="utf-8-sig") as f:
        satirlar = [s.strip() for s in f if s.strip() and not s.lstrip().startswith("#")]
    if not satirlar:
        raise SystemExit(f"{dosya} içinde soru yok. Her satıra bir soru yazıp kaydedin.")
    ayar = dict(model=UYGULAMA["model"], think=UYGULAMA["think"], profil=UYGULAMA["profil"], prompt=UYGULAMA["prompt"])
    os.makedirs(os.path.join(KLASOR, "sonuclar"), exist_ok=True)
    # model_dene.py başka modelle çalıştırırsa model adı dosya adına yazılır; çok yavaş model yarıda bırakılır
    ek = "_" + "".join(h if h.isalnum() or h in ".-" else "-" for h in ayar["model"]) if os.environ.get("LLM_MODEL") else ""
    ek += os.environ.get("KOR_EK", "")
    sinir, sureler = float(os.environ.get("KOR_SURE_SINIRI", "0")), []
    cikti = os.path.join(KLASOR, "sonuclar", f"kor_{datetime.now():%Y%m%d-%H%M}{ek}.csv")
    with open(cikti, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")  # Türkçe Excel sütunlara ayırabilsin
        w.writerow(["no", "soru", "dogru_cevap", "kaikos_cevabi", "puan (1 / 0,5 / 0)", "not", "kaynaklar", "sure_sn"])
        for i, s in enumerate(satirlar, 1):
            soru, _, dogru = (x.strip() for x in s.partition("|"))
            turlar = [t.strip() for t in soru.split(" >> ")]
            gecmis = []
            for n, tur in enumerate(turlar, 1):
                t0 = time.time()
                cozulen = tur
                try:
                    cozulen, r = sor(tur, gecmis, ayar)
                    cevap, kaynak = r["cevap"], " / ".join(f"[{k}] {ask.kaynak_etiketi(p)}" for k, (_, p) in enumerate(r["kaynaklar"], 1))
                except Exception as e:  # bir soru hata verirse test durmasın
                    cevap, kaynak = f"HATA: {e}", ""
                no = f"{i}.{n}" if len(turlar) > 1 else i
                yazilan = tur if cozulen == tur else f"{tur}  (anlaşılan: {cozulen})"
                w.writerow([no, yazilan, dogru, cevap, "", "", kaynak, f"{time.time() - t0:.1f}".replace(".", ",")])
                f.flush()
                gecmis += [{"rol": "kullanici", "metin": tur}, {"rol": "asistan", "metin": cevap}]
                print(f"[{no}/{len(satirlar)}] {tur}")
                sureler.append(time.time() - t0)
                if sinir and len(sureler) == 7 and sum(sureler[1:]) / 6 > sinir:  # ilk soruda model yükleniyor, sayılmaz
                    print(f"\nÇok yavaş: ortalama {sum(sureler[1:]) / 6:.0f} sn (sınır {sinir:.0f}). Bu model bırakıldı.")
                    raise SystemExit(3)
    print(f"\nBitti. Excel'de açıp puan sütununu doldurun: {cikti}")


if __name__ == "__main__":
    main()
