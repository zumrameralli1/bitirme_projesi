"""Test setindeki soruları sırayla sorar ve sonuçları puanlamaya hazır bir CSV'ye yazar.

Kullanım:
    python test_run.py                         # yalnızca Geliştirme setindeki sorular
    python test_run.py --set hepsi             # 20 sorunun tamamı
    python test_run.py --model qwen3.5:9b --profil qwen-instruct
    python test_run.py --model qwen3.5:9b --think on --profil qwen-thinking
    python test_run.py --alan kampus          # sadece o alanın soruları (sorular.csv'deki 'alan' sütunu)
Çıktı: sonuclar/<model>_<tarih>.csv  (Excel'de açılır; son 4 sütunu elle doldurun)
"""
import argparse
import csv
import os
import time
from datetime import datetime

from ask import PROMPTLAR, cevapla, kaynak_etiketi, think_arg
from ortak import LLM_MODEL, PROFILLER

KLASOR = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=LLM_MODEL)
    ap.add_argument("--think", choices=["on", "off", "yok"], default="yok")
    ap.add_argument("--set", choices=["gelistirme", "test", "hepsi"], default="gelistirme")
    ap.add_argument("--sorular", default=os.path.join(KLASOR, "sorular.csv"))
    ap.add_argument("--profil", choices=list(PROFILLER), default="varsayilan", help="Örnekleme ayarları profili")
    ap.add_argument("--prompt", choices=list(PROMPTLAR), default="ayrintili", help="Sistem promptu")
    ap.add_argument("--alan", default=None, help="Sadece bu alandaki sorular (sorular.csv 'alan' sütunu)")
    a = ap.parse_args()

    with open(a.sorular, encoding="utf-8-sig") as f:
        sorular = list(csv.DictReader(f))
    if a.set != "hepsi":
        hedef = "Geliştirme" if a.set == "gelistirme" else "Test"
        sorular = [s for s in sorular if s["set"].strip() == hedef]
    if a.alan:
        sorular = [s for s in sorular if s.get("alan", "").strip() == a.alan]
    if not sorular:
        raise SystemExit("Seçilen filtreyle soru bulunamadı.")

    os.makedirs(os.path.join(KLASOR, "sonuclar"), exist_ok=True)
    ad = a.model.replace(":", "-").replace("/", "-")
    etiket = f"{a.set}" + (f"-{a.alan}" if a.alan else "")
    cikti = os.path.join(KLASOR, "sonuclar", f"{ad}_think-{a.think}_{a.profil}_{a.prompt}_{etiket}_{datetime.now():%Y%m%d-%H%M}.csv")

    alanlar = ["id", "alan", "soru", "tur", "beklenen_cevap", "model_cevabi", "getirilen_kaynaklar", "en_iyi_skor",
               "llm_cagrildi", "sure_sn",
               "dogru_mu (1/0,5/0)", "kaynaga_sadik_mi (1/0)", "cevapsizda_dogru_red (1/0/-)", "turkce_duzgun_mu (1/0)"]
    toplam = time.time()
    with open(cikti, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=alanlar)
        w.writeheader()
        for s in sorular:
            print(f"[{s['id']}] {s['soru']}")
            try:
                r = cevapla(s["soru"], model=a.model, think=think_arg(a.think), profil=a.profil, prompt=a.prompt)
                kaynak = " ; ".join(f"[{i}] [{p.get('alan', '')}] {kaynak_etiketi(p)} ({sk:.2f})" for i, (sk, p) in enumerate(r["kaynaklar"], 1))
                satir = {"model_cevabi": r["cevap"], "getirilen_kaynaklar": kaynak,
                         "en_iyi_skor": f"{r['kaynaklar'][0][0]:.3f}" if r["kaynaklar"] else "",
                         "llm_cagrildi": "evet" if r["llm_cagrildi"] else "hayır",
                         "sure_sn": f"{r['sure_retrieval'] + r['sure_llm']:.1f}"}
            except Exception as e:  # bir soru hata verirse test durmasın
                satir = {"model_cevabi": f"HATA: {e}"}
            w.writerow({"id": s["id"], "alan": s.get("alan", ""), "soru": s["soru"], "tur": s["tur"], "beklenen_cevap": s["beklenen_cevap"], **satir})
            f.flush()
            print(f"    -> {satir.get('sure_sn', '?')} sn")
    print(f"\n{len(sorular)} soru, toplam {time.time() - toplam:.0f} sn. Sonuç: {cikti}")


if __name__ == "__main__":
    main()
