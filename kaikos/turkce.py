"""Türkçe harf kullanılmadan yazılmış soruyu düzeltir: "hazirlik sinifi baraj kac" -> "hazırlık sınıfı baraj kaç".

Sözlük okulun belgelerindeki sözcüklerden çıkar (turkce_sozluk.json; ingest.py her indekslemede yeniler). Yalnızca hiç Türkçe harf geçmeyen mesajlara uygulanır.
"""
import json
import os
import re
from collections import Counter, defaultdict

YOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "turkce_sozluk.json")
_DUZ = str.maketrans("çğıöşüâîû", "cgiosuaiu")
_TURKCE = re.compile("[çğışöüÇĞİŞÖÜ]")
# Soruda sık geçip belgelerde az geçen konuşma dili ve büyük harfli kısaltmalar
_EK = {"nasil": "nasıl", "kac": "kaç", "lazim": "lazım", "acik": "açık", "kacta": "kaçta", "kacinci": "kaçıncı", "miyim": "miyim", "misin": "misin", "acaba": "acaba", "nerde": "nerde", "dus": "duş", "cap": "çap", "hocam": "hocam", "degil": "değil", "sifremi": "şifremi", "sifre": "şifre",
       "simdi": "şimdi", "cok": "çok", "icin": "için", "dun": "dün", "bugun": "bugün", "yarin": "yarın", "gecen": "geçen", "sinif": "sınıf", "buyuk": "büyük", "kucuk": "küçük", "agir": "ağır", "ustten": "üstten",
       "alttan": "alttan", "kaldim": "kaldım", "gectim": "geçtim", "geciyor": "geçiyor", "gecer": "geçer", "geciyorum": "geçiyorum", "calisiyor": "çalışıyor", "aciliyor": "açılıyor", "kapaniyor": "kapanıyor", "oldu": "oldu", "ust": "üst", "on": "on", "sure": "süre", "soru": "soru"}
_BUYUK = {"CAP": "ÇAP", "OIDB": "ÖİDB", "IIBF": "İİBF", "UIK": "UİK", "YOS": "YÖS"}
_sozluk = None


def _kucuk(t):
    return t.replace("İ", "i").replace("I", "ı").lower()


def sozluk_uret(metinler):
    """{"sinifi": "sınıfı", ...} ve sözcük başları {"hazir": "hazır"}: Türkçe harfli yazım belgelerde açıkça daha sıksa."""
    say = Counter()
    for m in metinler:
        m = re.sub(r"https?://\S+|\S+@\S+|\b[\w./-]+\.(?:tr|com|pdf|docx?|xlsx?)\S*", " ", m)
        say.update(w for w in re.findall(r"[a-zçğıöşüâîû]{3,}", _kucuk(m)))
    gruplar, basi = defaultdict(Counter), defaultdict(Counter)
    for w, n in say.items():
        d = w.translate(_DUZ)
        gruplar[d][w] += n
        for u in (4, 5, 6, 7):
            if len(w) > u:
                basi[d[:u]][w[:u]] += n
    tam = {}
    for d, c in gruplar.items():
        w, n = c.most_common(1)[0]
        if w != d and n >= 2 and n >= 3 * c.get(d, 0):
            tam[d] = w
    bas = {}
    for d, c in basi.items():
        w, n = c.most_common(1)[0]
        if w != d and n >= 5 and n >= 0.9 * sum(c.values()):
            bas[d] = w
    duz = [d for d, c in gruplar.items() if d not in tam and sum(c.values()) >= 2]  # olduğu gibi doğru sözcükler
    return {"tam": tam, "bas": bas, "duz": sorted(duz)}


def kaydet(metinler, yol=YOL):
    s = sozluk_uret(metinler)
    with open(yol, "w", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, separators=(",", ":"))
    return s


def _yukle():
    global _sozluk
    if _sozluk is None:
        try:
            with open(YOL, encoding="utf-8") as f:
                s = json.load(f)
            duz = set(s["duz"])
            _sozluk = ({**s["tam"], **_EK}, s["bas"], duz, {w[:u] for w in duz for u in range(5, len(w) + 1)})
        except (OSError, ValueError, KeyError):
            _sozluk = ({}, {}, set(), set())
    return _sozluk


def _uyum(bas, ek):
    """Ekteki i/u harflerini ünlü uyumuna göre yazar: 'yaptır' + 'ilir' değil 'ılır'."""
    son = next((h for h in reversed(bas) if h in "aeıioöuü"), "e")
    sonuc = ""
    for h in ek:
        if h == "i" and son in "aıou":
            h = "ı"
        elif h == "u" and son in "öü":
            h = "ü"
        if h in "aeıioöuü":
            son = h
        sonuc += h
    return bas + sonuc


def _sozcuk(w):
    tam, bas, duz, duz_basi = _yukle()
    if w in _BUYUK:
        return _BUYUK[w]
    if w.isupper() and len(w) <= 5 or len(w) < 3 and w not in tam:
        return w
    d = w.lower()  # yalnızca Türkçe harfsiz sözcükler gelir
    if d in tam:
        y = tam[d]
    elif d in duz:
        return w
    else:
        n = next((u for u in range(len(d), 4, -1) if d[:u] in duz_basi), 0)  # "bakiyem": belgelerde "bakiye" var, "bakım" ile karışmasın
        y = next((_uyum(bas[d[:u]], d[u:]) for u in (7, 6, 5, 4) if len(d) > u and u >= n and d[:u] in bas), d)
        if y == d:
            return w
    return ("İ" if y[0] == "i" else "I" if y[0] == "ı" else y[0].upper()) + y[1:] if w[0].isupper() else y


_NOKTASIZ = re.compile(r"(?<!\w)(?:IME|IIBF|ISG|IZBAN)(?!\w)")


def duzelt(metin):
    """Yazımı düzeltir. Noktasız yazılan kısaltma en sonda ele alınır: "IME" küçük harfe "ıme" diye çevrilip hiçbir kurala uymuyordu."""
    return _NOKTASIZ.sub(lambda m: m.group(0).replace("I", "İ"), _duzelt(metin))


def _duzelt(metin):
    metin = re.sub(r"(?i)(?<!\w)fizi(?:ko)?[ -]?terapi", lambda m: "Fizyoterapi" if m.group(0)[0].isupper() else "fizyoterapi", metin or "")
    if _TURKCE.search(metin) or not _yukle()[0] or len(re.findall(r"(?i)(?<!\w)(?:the|can|is|are|what|how|when|where|does|do|for|of|students?|i)(?!\w)", metin)) >= 2:  # İngilizce soru
        return metin
    parcalar = re.split(r"(https?://\S+|\S+@\S+)", metin)
    return "".join(p if i % 2 else re.sub(r"[A-Za-z]+", lambda m: _sozcuk(m.group(0)), p) for i, p in enumerate(parcalar))
