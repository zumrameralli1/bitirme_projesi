"""kayitlar/ klasöründeki soru ve geri bildirim kayıtlarından panel istatistiklerini hesaplar.

Kayıtlar servis.py tarafından kişisel veriler maskelenerek yazılır; burada yalnızca okunur.
"""
import json
import os
import re
import statistics
from collections import Counter
from datetime import date, timedelta

# Cevabın başında "bilgi yok" deniyorsa cevapsız sayılır (tahmini ölçü; model başka türlü ifade edebilir)
BILGI_YOK = re.compile(r"(bulunmamakta|bulunmuyor|yer almamakta|yer almıyor|belirtilmemekte|bilgi yok|bilgi içermemekte|bulamadım)", re.I)
NEDENLER = {"yanlis": "Yanlış", "eksik": "Eksik", "eski": "Eski bilgi", "diger": "Diğer"}


def _oku(yol):
    if not os.path.exists(yol):
        return []
    satirlar = []
    with open(yol, encoding="utf-8") as f:
        for s in f:
            try:
                satirlar.append(json.loads(s))
            except ValueError:  # yarım yazılmış satır paneli bozmasın
                continue
    return satirlar


def cevapsiz_mi(k):
    return bool(k.get("yonlendirme") or BILGI_YOK.search((k.get("cevap") or "")[:250]))


def hesapla(klasor, etiket=lambda a: a or "", baslik=lambda b: b, gun_sayisi=14, bugun=None):
    tum = _oku(os.path.join(klasor, "sorgular.jsonl"))
    sorular = [k for k in tum if not k.get("sohbet")]
    biten = [k for k in sorular if not k.get("hata") and not k.get("durduruldu")]
    # Aynı cevap için birden fazla kayıt olabilir (önce beğenmedi, sonra neden yazdı): sonuncusu geçerli
    oylar = {g["id"]: g for g in _oku(os.path.join(klasor, "geri_bildirim.jsonl")) if g.get("id")}
    soru_bul = {k.get("id"): k for k in tum}
    begeni = sum(g.get("puan") == 1 for g in oylar.values())
    sureler = [k["sure_toplam"] for k in biten if k.get("sure_toplam") is not None]
    cevapsiz = [k for k in biten if cevapsiz_mi(k)]

    bugun = bugun or date.today()
    gunler = [(bugun - timedelta(days=i)).isoformat() for i in range(gun_sayisi - 1, -1, -1)]
    gunluk = Counter((k.get("zaman") or "")[:10] for k in sorular)
    alanlar, belgeler = Counter(), Counter()
    for k in biten:
        if k.get("kaynaklar") and not cevapsiz_mi(k):
            alanlar[etiket(k["kaynaklar"][0].get("alan"))] += 1
            belgeler.update({baslik(x["baslik"]) for x in k["kaynaklar"] if x.get("baslik")})

    olumsuz = []
    for g in reversed(list(oylar.values())):
        if g.get("puan") == -1:
            k = soru_bul.get(g["id"], {})
            olumsuz.append({"zaman": g.get("zaman", ""), "soru": k.get("soru") or "(soru kaydı yok)",
                            "neden": NEDENLER.get(g.get("neden"), ""), "yorum": g.get("yorum") or ""})
    return {
        "toplam": len(sorular), "bugun": gunluk.get(bugun.isoformat(), 0),
        "oturum": len({k.get("oturum") for k in sorular if k.get("oturum")}),
        "takip": sum(bool(k.get("takip")) for k in sorular),
        "hata": sum(bool(k.get("hata")) for k in sorular),
        "medyan_sure": round(statistics.median(sureler), 1) if sureler else None,
        "begeni": begeni, "oy": len(oylar),
        "cevapsiz": len(cevapsiz), "cevaplanan": len(biten),
        "gunluk": [{"gun": g, "sayi": gunluk.get(g, 0)} for g in gunler],
        "alanlar": [{"ad": a or "Diğer", "sayi": n} for a, n in alanlar.most_common()],
        "belgeler": [{"ad": a, "sayi": n} for a, n in belgeler.most_common(8)],
        "nedenler": [{"ad": NEDENLER[n], "sayi": s} for n, s in
                     Counter(g.get("neden") for g in oylar.values() if g.get("puan") == -1 and g.get("neden") in NEDENLER).most_common()],
        "son_cevapsiz": [{"zaman": k.get("zaman", ""), "soru": k.get("soru", "")} for k in reversed(cevapsiz)][:12],
        "son_olumsuz": olumsuz[:12],
    }
