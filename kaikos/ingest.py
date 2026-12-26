"""Veri paketini okuyup parçalara böler, bge-m3 ile vektöre çevirir ve Qdrant'a yazar.

Kullanım:
    python ingest.py --veri "C:/.../aday_ogrenci_envanter"
    python ingest.py --veri "C:/.../aday_ogrenci_envanter" "C:/.../ogrenci_isleri" "C:/.../kampus_yasami"
    python ingest.py --veri ... --dry-run     # Ollama/Qdrant olmadan sadece okuma ve parçalama testi
"""
import argparse
import csv
import hashlib
import os
import re
import sys
import time

CHUNK_SIZE = 1000      # karakter
CHUNK_OVERLAP = 150    # karakter
MIN_PARCA = 60         # bundan kısa parçalar (sayfa başlığı, sayfa no) atılır
MIN_PARCA_OKUL = 20    # okul sitesinden alınan metinlerde sınır: "dahili 11141" gibi kısa bilgiler kaybolmasın

# Envanterde bu durumlar indekse alınmaz
ATLA = ("arşiv", "indekslenmeyecek", "OCR gerekli", "metin bozuk")


def oku_envanter(veri_klasoru):
    yol = os.path.join(veri_klasoru, "envanter.csv")
    with open(yol, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def txt_oku(yol):
    """Başlık bloğunu (--- öncesi) metaveri olarak ayırır, içeriği döndürür."""
    metin = None
    for kod in ("utf-8-sig", "cp1254", "latin-1"):  # Windows'ta kaydedilmiş Türkçe dosyalar için
        try:
            with open(yol, encoding=kod) as f:
                metin = f.read()
            break
        except UnicodeDecodeError:
            continue
    metin = metin.replace("\r\n", "\n")
    meta, govde = {}, metin
    if "\n---\n" in metin:
        bas, govde = metin.split("\n---\n", 1)
        for satir in bas.splitlines():
            if ":" in satir:
                k, v = satir.split(":", 1)
                meta[k.strip().upper()] = v.strip()
    return meta, govde.strip()


SAYISAL = re.compile(r"^[\d.,\s₺%/-]+$")


def _hucre(c):
    return re.sub(r"\s+", " ", c).strip() if c else ""


def _yatay_birlesik(cells, i, j):
    """(i, j) boş (None) hücresi, aynı satırda soldaki dolu hücrenin yatay olarak kapladığı bir hücre mi?"""
    if not cells or i >= len(cells) or not cells[i]:
        return False
    row = cells[i]
    if j >= len(row) or row[j] is not None:
        return False
    xs = [r[j][0] for r in cells if r and j < len(r) and r[j] is not None]
    if not xs:
        return False
    sol = min(xs)
    for k in range(j - 1, -1, -1):
        if k < len(row) and row[k] is not None:
            return row[k][2] > sol + 1
    return False


def tablo_metni(rows, cells=None):
    """PDF tablosunu modelin okuyabileceği 'Başlık: değer; Başlık: değer' satırlarına çevirir.

    - En üstteki tek hücreli satırlar tablo başlığı sayılır.
    - Sayı içermeyen ilk (en fazla 3) satır sütun başlığıdır; alt alta bölünmüş başlıklar birleştirilir.
    - Birleştirilmiş hücreler: hücre geometrisi (cells) varsa yatay birleşim ('Kapalı' iki sütunu kaplıyor)
      ile dikey birleşim (üstteki satırla aynı değer) ayırt edilir. Yatay birleşimde başlıklar
      'Açılış / Kapanış: Kapalı' şeklinde birleştirilir, dikey birleşimde üstteki değer taşınır.
    - Tablonun ortasındaki tek hücreli satırlar ('Yaz Dönemi') ara başlıktır; tekrar eden sütun başlığı satırı atlanır.
      Ara başlık varsa her satırın başına ait olduğu bölüm yazılır.
    - 'Dörtlü Not | Yüzlü Not | Dörtlü Not | Yüzlü Not ...' gibi yan yana tekrar eden
      sütun grupları ayrı kayıtlara bölünür.
    """
    if not rows:
        return ""
    n = max(len(r) for r in rows)
    rows = [list(r) + [None] * (n - len(r)) for r in rows]
    if cells is not None:
        cells = [list(c) + [None] * (n - len(c)) for c in cells]
        if len(cells) != len(rows):
            cells = None
    satirlar, i = [], 0
    while i < len(rows) and sum(1 for c in rows[i] if _hucre(c)) <= 1:
        t = " ".join(_hucre(c) for c in rows[i] if _hucre(c))
        if t:
            satirlar.append(t)
        i += 1
    ust_baslik = satirlar[-1] if satirlar else ""
    baslik_satirlari = []
    while i < len(rows) and len(baslik_satirlari) < 3:
        dolu = [_hucre(c) for c in rows[i] if _hucre(c)]
        if not dolu:  # başlıkla veri arasındaki boş satır başlık sayılmaz
            i += 1
            continue
        # sayısal hücre (yıl gibi 4 haneli tam sayılar hariç): ilk satırdan sonra veri başladı demektir.
        # Tek sayı sütunlu tablolarda (ör. "Aylık Hibe: 600", "En Küçük Puan") veri satırı başlık sanılmasın.
        sayisal = sum(1 for c in dolu if SAYISAL.match(c) and not re.fullmatch(r"(19|20)\d\d", c))
        if sayisal >= 2 or (sayisal >= 1 and baslik_satirlari):
            break
        baslik_satirlari.append(rows[i]); i += 1
    basliklar = [" ".join(_hucre(r[j]) for r in baslik_satirlari if _hucre(r[j])) for j in range(n)]
    periyot = n
    for p in range(1, n // 2 + 1):
        if n % p == 0 and basliklar[0] and all(basliklar[j] == basliklar[j % p] for j in range(n)):
            periyot = p
            break
    # tablo genişliği (ara başlık tespiti için)
    genislik = None
    if cells:
        kutular = [c for r in cells for c in r if c is not None]
        if kutular:
            genislik = max(c[2] for c in kutular) - min(c[0] for c in kutular)
    onceki = [""] * n
    bolum, ara_bolum = None, False
    govde = []
    for idx in range(i, len(rows)):
        r = rows[idx]
        dolu = [(j, _hucre(c)) for j, c in enumerate(r) if _hucre(c)]
        # ara başlık: tek dolu hücre, satırın geri kalanı birleşik (None)
        if n >= 2 and len(dolu) == 1 and all(c is None for jj, c in enumerate(r) if jj != dolu[0][0]):
            j0 = dolu[0][0]
            if cells and genislik and cells[idx][j0] is not None:
                kutu = cells[idx][j0]
                tek_satir = (kutu[2] - kutu[0]) > 0.6 * genislik
            else:
                tek_satir = j0 == 0 and cells is None and False  # geometri yoksa eski davranış
            # ara başlık sayılması için ardından normal (en az 2 dolu hücreli) bir satır gelmeli;
            # bütün satırları tek hücreye sıkışmış tablolar (ör. harf notu tablosu) veri olarak okunur
            sonra_normal = any(sum(1 for c in rr if _hucre(c)) >= 2 for rr in rows[idx + 1:idx + 3])
            if tek_satir and sonra_normal:
                bolum, ara_bolum, onceki = dolu[0][1], True, [""] * n
                continue
        # tekrar eden sütun başlığı satırı
        if len(dolu) >= 2 and all(basliklar[j] and v == basliklar[j] for j, v in dolu):
            onceki = [""] * n
            continue
        hucreler, yatay = [], [False] * n
        for j, c in enumerate(r):
            if c is None:
                if _yatay_birlesik(cells, idx, j):
                    yatay[j] = True
                    hucreler.append(hucreler[j - 1] if j else "")
                else:
                    hucreler.append(onceki[j])
            else:
                hucreler.append(_hucre(c))
        onceki = hucreler
        if not any(hucreler):
            continue
        for b in range(0, n, periyot):
            parca = []
            for j in range(b, b + periyot):
                if not hucreler[j]:
                    continue
                if yatay[j] and parca and parca[-1][1] == hucreler[j]:
                    h = parca[-1][0]
                    parca[-1] = ((h + " / " + basliklar[j]) if h and basliklar[j] else h, hucreler[j])
                    continue
                parca.append((basliklar[j], hucreler[j]))
            if parca:
                govde.append((bolum, "; ".join(f"{h}: {v}" if h else v for h, v in parca)))
    for b, t in govde:
        if ara_bolum:
            b = b or ust_baslik
            satirlar.append(f"{b} — {t}" if b else t)
        else:
            satirlar.append(t)
    return "\n".join(satirlar)


def sahte_tablo(rows):
    """Girintili madde listesi gibi metin kutularını tablo sanmamak için: satırların çoğunda tek hücre dolu
    ve hücreler uzun cümleler ise bu bir tablo değil düz metindir (ör. Erasmus ilanındaki ek hibe maddeleri)."""
    dolu = [r for r in rows if any(c for c in r)]
    if len(dolu) < 3:
        return False
    tek = sum(1 for r in dolu if sum(1 for c in r if c) == 1)
    hucre = [c for r in dolu for c in r if c]
    return tek / len(dolu) >= 0.8 and sum(len(c) for c in hucre) / len(hucre) > 40


def pdf_oku(yol):
    """PDF'i sayfa sayfa metne çevirir: [(sayfa_no, metin), ...]. Tablolar satır satır yazılır."""
    import pymupdf
    sayfalar = []
    with pymupdf.open(yol) as doc:
        for i, page in enumerate(doc, start=1):
            parcalar = []
            tablolar = []
            try:
                for t in page.find_tables().tables:
                    rows = t.extract()
                    if len(rows) >= 3 and max(len(r) for r in rows) >= 2 and not sahte_tablo(rows):
                        tablolar.append(t)
            except Exception:
                tablolar = []
            alanlar = [pymupdf.Rect(t.bbox) for t in tablolar]
            for b in page.get_text("blocks"):
                if b[6] != 0:  # görsel bloğu
                    continue
                r = pymupdf.Rect(b[:4])
                if any((r & a).get_area() > 0.5 * max(r.get_area(), 1) for a in alanlar):
                    continue  # tablo içindeki metin, aşağıda tablo olarak eklenecek
                parcalar.append((b[1], b[4]))
            for t, a in zip(tablolar, alanlar):
                parcalar.append((a.y0, "\n" + tablo_metni(t.extract(), [r.cells for r in t.rows]) + "\n"))
            t = "\n".join(m for _, m in sorted(parcalar, key=lambda x: x[0]))
            t = re.sub(r"[ \t]+", " ", t)
            t = re.sub(r" *\n *", "\n", t)          # satır başı/sonu boşlukları (katalogda çok fazla)
            t = re.sub(r"\n{3,}", "\n\n", t).strip()
            if t:
                sayfalar.append((i, t))
    return sayfalar


# "Yaz okulu\nMADDE 31 - (1) ..." ya da "Yaz okulu MADDE 31 – (1) ..." (isteğe bağlı "EK"/"GEÇİCİ")
_MADDE = re.compile(r"(?:^|(?<=\n))(?P<ayni>[^\n]{0,110}?)(?P<tur>EK |GEÇİCİ |Ek |Geçici )?(?:MADDE|Madde) ?(?P<no>\d{1,3}) ?[-–—:.]? ?(?=[-–—(A-ZÇĞİÖŞÜ])")


def _madde_adi(satir):
    """Madde başlığı olabilecek kısa satır; cümle sonu, fıkra veya sayfa no ise boş."""
    satir = satir.strip(" -–—*#\t")
    if not 3 <= len(satir) <= 110 or re.search(r"[.;:,]$", satir) or re.match(r"[(\d•*]|[a-zçğıöşü]{1,2}\)", satir) or satir.isupper():
        return ""
    return satir


def maddelere_ayir(sayfalar):
    """Yönetmelik ve yönergelerde her maddeyi '## Madde 31: Yaz okulu' başlığı altına alır.

    Böylece parcala() maddeleri birbirine karıştırmaz ve uzun maddenin her parçasının başına hangi kurala ait olduğunu yazar.
    Sayfa ortasında devam eden madde sonraki sayfada da aynı başlığı alır. Madde yapısı olmayan belgeye dokunmaz.
    """
    if len({m.group("no") for _, t in sayfalar for m in _MADDE.finditer(t)}) < 4:
        return sayfalar
    sonuc, son = [], ""
    for no, t in sayfalar:
        yeni, konum = [], 0
        for m in _MADDE.finditer(t):
            ad, bas = _madde_adi(m.group("ayni")), m.start()
            if m.group("ayni").strip() and not ad:
                continue  # cümle içinde geçen madde numarası
            if not ad:  # başlık bir üst satırda
                onceki = t.rfind("\n", 0, len(t[:bas].rstrip())) + 1  # aradaki boş satırlar atlanır
                ad = _madde_adi(t[onceki:bas]) if bas > 0 and onceki >= konum else ""
                bas = onceki if ad else bas
            onceki_metin = t[konum:bas].strip()
            if onceki_metin:
                yeni.append(f"## {son}\n{onceki_metin}" if son else onceki_metin)
            tur = (m.group("tur") or "").strip().capitalize()
            son = f"{tur + ' ' if tur else ''}Madde {m.group('no')}" + (f": {ad}" if ad else "")
            konum = bas
        kalan = t[konum:].strip()
        if kalan:
            yeni.append(f"## {son}\n{kalan}" if son else kalan)
        sonuc.append((no, "\n\n".join(yeni)))
    return sonuc


def _kuyruk(metin, ortusme):
    """Örtüşme için parçanın son ~ortusme karakteri; kelime ortasından başlamaz (geriye, kelime başına uzatılır)."""
    if len(metin) <= ortusme:
        return metin.strip()
    i = len(metin) - ortusme
    if not metin[i - 1].isspace():
        j = max(metin.rfind(" ", i - 40, i), metin.rfind("\n", i - 40, i))
        i = j + 1 if j != -1 else i
    return metin[i:].strip()


def _giris_ayir(metin, en_fazla=700):
    """Metnin sonundaki ':' ile biten paragrafları (toplam en_fazla karakter) ayırır: (kalan, giris)."""
    paragraflar = metin.split("\n\n")
    giris = []
    while len(paragraflar) > 1:
        son = paragraflar[-1].strip()
        if son.endswith(":") and len(son) + sum(len(g) for g in giris) <= en_fazla:
            giris.insert(0, paragraflar.pop())
        elif giris and len(son) <= 80 and not re.search(r"[.!?]$", son):  # girişin hemen üstündeki kısa başlık
            giris.insert(0, paragraflar.pop())
            break
        else:
            break
    if not giris:
        return metin, ""
    return "\n\n".join(paragraflar), "\n\n".join(g.strip() for g in giris)


def parcala(metin, boyut=CHUNK_SIZE, ortusme=CHUNK_OVERLAP):
    """Paragraf sınırlarını koruyarak metni yaklaşık 'boyut' karakterlik parçalara böler.

    '## Başlık' satırları bölüm başlığı sayılır; bir parça başlığın ortasından başlıyorsa başına
    '[Bölüm: ...]' eklenir. Böylece ör. takvimde Bahar satırları Güz satırlarıyla karışmaz.
    """
    paragraflar = [p.strip() for p in re.split(r"\n\s*\n|\n(?=##\s)", metin) if p.strip()]
    parcalar, mevcut, bolum = [], "", ""

    def bas(p):
        return f"[Bölüm: {bolum}]\n{p}" if bolum and not p.startswith("## ") else p

    for p in paragraflar:
        yeni_bolum = p.startswith("## ")
        if yeni_bolum:
            bolum = p.splitlines()[0][3:].strip()
        if len(p) > boyut:  # çok uzun paragrafı cümle/satır bazında böl
            if mevcut:
                parcalar.append(mevcut); mevcut = ""
            parcalar.extend(bas(u) for u in _uzun_bol(p, boyut, ortusme))
            continue
        if mevcut and not yeni_bolum and len(mevcut) + len(p) + 2 <= boyut:
            mevcut = f"{mevcut}\n\n{p}"
        else:
            giris = ""
            if mevcut and not yeni_bolum:
                # "...aşağıdaki tabloda yer almaktadır:" gibi iki noktayla biten giriş paragrafları
                # (ve hemen önlerindeki kısa başlık) parçanın sonunda kalmasın, anlattıkları içerikle aynı parçaya geçsin
                mevcut, giris = _giris_ayir(mevcut)
                kalan = re.sub(r"^\[Bölüm: .+?\]\n", "", mevcut).strip()
                if giris and len(kalan) < 200:  # geriye çok kısa bir şey (ör. "Hibe Miktarları:") kalıyorsa o da girişe katılır
                    giris = f"{kalan}\n\n{giris}" if kalan else giris
                    mevcut = ""
            if mevcut.strip() and mevcut.strip() != bas("").strip():
                parcalar.append(mevcut)
            if giris:
                mevcut = bas(f"{giris}\n\n{p}")
            else:
                kuyruk = "" if yeni_bolum else (_kuyruk(mevcut, ortusme) if mevcut else "")
                mevcut = bas(f"{kuyruk}\n\n{p}" if kuyruk else p)
    if mevcut:
        parcalar.append(mevcut)
    return parcalar


def _bolumleri_birlestir(metin, boyut=CHUNK_SIZE):
    """Web sayfalarındaki çok kısa bölümler ('## Oda' + 'B213') tek başına parça olmasın: sığdığı sürece yanındakiyle birleşir.

    Birleşen metin tek parçaya sığdığı için bir bölümün etiketi başka bölümün devamına yapışmaz.
    """
    parcalar = [p.strip() for p in re.split(r"\n(?=##\s)", "\n" + metin) if p.strip()]
    sonuc = []
    for p in parcalar:
        if sonuc and p.startswith("## "):
            onceki = sonuc[-1]
            yalniz_baslik = onceki.startswith("## ") and "\n" not in onceki
            if len(onceki) + len(p) + 2 <= boyut - 50 and (len(onceki) < 250 or len(p) < 120):
                sonuc[-1] = onceki + "\n\n" + p[3:]
                continue
            if yalniz_baslik and len(onceki) < 90:
                sonuc[-1] = f"{onceki} > {p[3:]}"
                continue
        sonuc.append(p)
    return "\n\n".join(sonuc)


_SAYFA = re.compile(r"(?m)^\[\[SAYFA (\d+)\]\][ \t]*\n?")


def okul_metni(govde):
    """_yerel/derle.py'nin yazdığı metni [(sayfa_no, metin), ...] yapar: sayfa numarası, madde ve bölüm başlıkları korunur."""
    p = _SAYFA.split(govde)
    sayfalar = [(None, p[0].strip())] if p[0].strip() else []
    sayfalar += [(int(p[i]), p[i + 1].strip()) for i in range(1, len(p) - 1, 2) if p[i + 1].strip()]
    birlesik = []
    for no, t in sayfalar:  # sunum gibi az yazılı sayfalar bir öncekine eklenir
        if birlesik and len(birlesik[-1][1]) < 450 and len(birlesik[-1][1]) + len(t) < 2 * CHUNK_SIZE:
            birlesik[-1] = (birlesik[-1][0] or no, birlesik[-1][1] + "\n\n" + t)
        else:
            birlesik.append((no, t))
    if len({m.group("no") for _, t in birlesik for m in _MADDE.finditer(t)}) >= 4:
        return maddelere_ayir([(no, re.sub(r"(?m)^## ", "", t)) for no, t in birlesik])
    sonuc, son = [], ""
    for no, t in birlesik:
        if son and not t.startswith("## ") and len(birlesik) > 1:
            t = f"## {son}\n{t}"
        b = re.findall(r"(?m)^## (.+)$", t)
        son = re.sub(r" \(devam\)$", "", b[-1].strip())[:150] if b else son
        sonuc.append((no, _bolumleri_birlestir(t)))
    return sonuc


def _tablo_mu(metin):
    """Her satırı ayrı kayıt olan metin mi (okul listeleri, tablolar)? "A | B | C" ya da "No: 1; Ülke: ...; Bölümler: ..." satırları."""
    satirlar = [x for x in metin.split("\n") if x.strip() and not x.startswith("## ")]
    return len(satirlar) >= 3 and sum(" | " in x or len(re.findall(r"(?:^|; )[^;:|]{1,60}: ", x)) >= 2 for x in satirlar) >= 0.7 * len(satirlar)


def _tablo_bol(metin, boyut, ortusme):
    """Tablo satırı ortadan bölünmez: yarım kalan satırda üniversitenin adı bir parçada, bölümleri öbür parçada kalıyor, model de yanlış satırla eşleştiriyordu."""
    parcalar, mevcut = [], []
    for satir in metin.split("\n"):
        if not satir.strip():
            continue
        if mevcut and sum(len(x) + 1 for x in mevcut) + len(satir) > boyut:
            parcalar.append("\n".join(mevcut))
            mevcut = [mevcut[-1]] if len(mevcut) > 1 and len(mevcut[-1]) <= ortusme else []
        if len(satir) > boyut:  # tek başına sığmayan satır
            if mevcut:
                parcalar.append("\n".join(mevcut)); mevcut = []
            parcalar.extend(_uzun_bol(satir, boyut, ortusme))
            continue
        mevcut.append(satir)
    if mevcut:
        parcalar.append("\n".join(mevcut))
    return parcalar


def _uzun_bol(metin, boyut, ortusme):
    if _tablo_mu(metin):
        return _tablo_bol(metin, boyut, ortusme)
    parcalar, bas = [], 0
    while bas < len(metin):
        son = min(bas + boyut, len(metin))
        if son < len(metin):
            kes = max(metin.rfind(". ", bas, son), metin.rfind("\n", bas, son))
            if kes > bas + boyut // 2:
                son = kes + 1
        parcalar.append(metin[bas:son].strip())
        if son >= len(metin):
            break
        yeni = max(son - ortusme, bas + 1)
        # örtüşme kelimenin/satırın ortasından başlamasın: GERİYE doğru en yakın satır (en fazla 150 karakter)
        # ya da kelime başına uzatılır; ileri kaydırmak örtüşmeyi kısaltıp cümlenin başını kaybettiriyordu
        satir = metin.rfind("\n", max(bas + 1, yeni - 150), yeni)
        bosluk = metin.rfind(" ", max(bas + 1, yeni - 40), yeni)
        if satir != -1:
            yeni = satir + 1
        elif bosluk != -1:
            yeni = bosluk + 1
        bas = yeni
    return [p for p in parcalar if p]


DESTEKLENEN = (".txt", ".md", ".pdf", ".docx")
# Test sorusu dosyaları indekse girerse model cevabı oradan okur ve test anlamsızlaşır
HARIC_DESEN = re.compile(r"(test.?soru|soru.?seti|sorular|beklenen.?cevap)", re.I)
GORSEL = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")


def docx_oku(yol):
    """Word dosyasının paragraflarını ve tablolarını sırayla düz metne çevirir."""
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    d = docx.Document(yol)
    satirlar = []
    for el in d.element.body.iterchildren():
        if el.tag.endswith("}p"):
            t = Paragraph(el, d).text.strip()
            if t:
                satirlar.append(t)
        elif el.tag.endswith("}tbl"):
            for row in Table(el, d).rows:
                hucreler, onceki = [], None
                for c in row.cells:
                    t = c.text.strip().replace("\n", " ")
                    if t and t != onceki:  # birleşik hücreler tekrar etmesin
                        hucreler.append(t)
                    onceki = t
                if hucreler:
                    satirlar.append(" | ".join(hucreler))
            satirlar.append("")
    return "\n".join(satirlar)


def _ad_duzelt(ad):
    """Zip'ten bozuk çıkmış Türkçe dosya adlarını (ör. 'Bak─▒rc╠ğay') düzeltmeyi dener."""
    import unicodedata
    for kod in ("cp857", "cp437"):  # Türkçe Windows zip'leri genelde cp857 ile bozulur
        try:
            return unicodedata.normalize("NFC", ad.encode(kod).decode("utf-8"))
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return unicodedata.normalize("NFC", ad)


def tc_kimlik_var(metin):
    """Metinde geçerli (denetim haneleri tutan) bir T.C. kimlik numarası var mı? Kişisel belge indekse girmesin (KVKK)."""
    for m in re.findall(r"(?<!\d)[1-9]\d{10}(?!\d)", metin):
        d = [int(c) for c in m]
        if (sum(d[0:9:2]) * 7 - sum(d[1:8:2])) % 10 == d[9] and sum(d[:10]) % 10 == d[10]:
            return True
    return False


def _dosya_hash(yol):
    h = hashlib.md5()
    with open(yol, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def _envantersiz_tara(veri_klasoru):
    """envanter.csv yoksa klasörü (alt klasörler dahil) tarar; _arsiv klasörlerini atlar."""
    satirlar = []
    for kok, klasorler, dosyalar in os.walk(veri_klasoru):
        klasorler[:] = [k for k in klasorler if not k.lower().startswith(("_arsiv", "arsiv", "arşiv", "."))]
        for d in sorted(dosyalar):
            if d.lower().endswith(DESTEKLENEN + GORSEL):
                satirlar.append({"dosya": d, "klasor": os.path.relpath(kok, veri_klasoru)})
    return satirlar


_TARIH_SATIRI = re.compile(r"^\d{1,2}(?: \w+)?(?: 20\d\d)?(?: – \d{1,2} \w+)?(?: 20\d\d)?$")


def dagilmis_takvim(metin):
    """Hazırlık el kitabındaki takvim sayfaları: tarih ve olay ayrı satırlara dağılmış, hangisi hangisinin belli değil.
    Aynı takvimin temiz hali ayrı belge olarak indekste olduğu için bu parçalar alınmaz."""
    return ("Quiz (" in metin or "AKADEMİK TAKVİMİ" in metin) and sum(bool(_TARIH_SATIRI.match(s.strip())) for s in metin.split("\n")) >= 5


def belgeleri_topla(veri_klasorleri):
    """Bir ya da birden çok veri klasörünü okur. Her klasörün adı 'alan' olarak kaydedilir."""
    if isinstance(veri_klasorleri, str):
        veri_klasorleri = [veri_klasorleri]
    kayitlar, atlanan, gorulen = [], [], {}
    for veri_klasoru in veri_klasorleri:
        alan = os.path.basename(os.path.normpath(veri_klasoru))
        if os.path.exists(os.path.join(veri_klasoru, "envanter.csv")):
            satirlar = oku_envanter(veri_klasoru)
            # Klasöre sonradan eklenip envantere yazılmayan belge sessizce kaybolmasın
            kayitli = {(r.get("dosya") or "").strip() for r in satirlar}
            for kok, altlar, dosyalar in os.walk(veri_klasoru):
                altlar[:] = [x for x in altlar if not x.startswith("_arsiv")]
                atlanan += [(alan, d, "envanter.csv'de satırı yok") for d in sorted(dosyalar)
                            if d.lower().endswith(DESTEKLENEN) and d not in kayitli]
        else:
            satirlar = _envantersiz_tara(veri_klasoru)
        for r in satirlar:
            dosya = (r.get("dosya") or "").strip()
            if not dosya:
                continue
            durum = r.get("durum", "") or ""
            if any(a in durum for a in ATLA):
                atlanan.append((alan, dosya, durum)); continue
            yol = os.path.join(veri_klasoru, r.get("klasor", "") or "", dosya)
            if not os.path.exists(yol):
                atlanan.append((alan, dosya, "dosya bulunamadı")); continue
            if HARIC_DESEN.search(dosya) and not os.path.exists(os.path.join(os.path.dirname(os.path.normpath(veri_klasoru)), "_liste.csv")):
                atlanan.append((alan, dosya, "test sorusu dosyası, bilerek dışarıda")); continue
            if dosya.lower().endswith(GORSEL):
                atlanan.append((alan, dosya, "görsel: içeriği txt'ye aktarılmalı")); continue
            if not dosya.lower().endswith(DESTEKLENEN):
                atlanan.append((alan, dosya, "desteklenmeyen tür")); continue
            h = _dosya_hash(yol)
            if h in gorulen:  # aynı dosya iki pakette varsa bir kez indekslenir
                atlanan.append((alan, dosya, f"tekrar: {gorulen[h]} ile aynı")); continue
            gorulen[h] = f"{alan}/{dosya}"
            belge_basi = len(kayitlar)
            ortak = {
                "alan": alan, "dosya": dosya,
                "baslik": r.get("baslik") or _ad_duzelt(os.path.splitext(dosya)[0]).replace("_", " "),
                "birim": r.get("birim", "") or "", "url": r.get("kaynak_url", "") or "",
                "guncel_mi": r.get("guncel_mi", "") or "",
            }
            if dosya.lower().endswith((".txt", ".md")):
                meta, govde = txt_oku(yol)
                ortak["url"] = ortak["url"] or meta.get("KAYNAK", "")
                ortak["baslik"] = r.get("baslik") or meta.get("BAŞLIK") or ortak["baslik"]
                ortak["birim"] = ortak["birim"] or meta.get("BİRİM", "")
                ortak["tarih"] = re.sub(r"[;,]?\s*\d\d\.\d\d\.20\d\d tarihinde alındı", "", meta.get("SAYFA TARİHİ", "")).strip()  # bizim indirdiğimiz gün belgenin tarihi değildir
                ortak["guncel_mi"] = ortak["guncel_mi"] or meta.get("GÜNCELLİK", "")
                ortak["kapsam"], ortak["grup"] = meta.get("KAPSAM", ""), meta.get("GRUP", "")  # hangi bölümün, ne tür belge
                if meta.get("DÜZEN") == "okul":
                    parcalar = [(no, x) for no, t in okul_metni(govde) for x in parcala(t)]
                    uzunlar = [(no, x) for no, x in parcalar if len(re.sub(r"^\[Bölüm: .+?\]\n", "", x)) >= MIN_PARCA_OKUL] or parcalar[:1]
                    # metni sonraki parçada '[Bölüm: ...]' etiketiyle süren yalnız başlıklar tek başına parça olmaz
                    uzunlar = [(no, x) for i, (no, x) in enumerate(uzunlar) if not (re.fullmatch(r"## [^\n]+", x) and i + 1 < len(uzunlar) and uzunlar[i + 1][1].startswith(f"[Bölüm: {x[3:].strip()}]"))]
                    for j, (no, p) in enumerate(uzunlar):
                        kayitlar.append({**ortak, "sayfa": no, "parca": j, "metin": p})
                else:
                    for j, p in enumerate(x for x in parcala(govde) if len(x) >= MIN_PARCA):
                        kayitlar.append({**ortak, "sayfa": None, "parca": j, "metin": p})
            elif dosya.lower().endswith(".docx"):
                for j, p in enumerate(x for x in parcala(docx_oku(yol)) if len(x) >= MIN_PARCA):
                    kayitlar.append({**ortak, "sayfa": None, "parca": j, "metin": p})
            else:
                n0 = len(kayitlar)
                for sayfa, t in maddelere_ayir(pdf_oku(yol)):
                    for j, p in enumerate(x for x in parcala(t) if len(x) >= MIN_PARCA and not dagilmis_takvim(x)):
                        kayitlar.append({**ortak, "sayfa": sayfa, "parca": j, "metin": p})
                if len(kayitlar) == n0:
                    atlanan.append((alan, dosya, "PDF'ten metin çıkmadı (taranmış olabilir, OCR gerekli)"))
            if any(tc_kimlik_var(k["metin"]) for k in kayitlar[belge_basi:]):
                del kayitlar[belge_basi:]
                atlanan.append((alan, dosya, "KİŞİSEL VERİ: T.C. kimlik no içeriyor, indekslenmedi"))
    return kayitlar, atlanan


def yaz_qdrant(kayitlar):
    from qdrant_client.models import Distance, PointStruct, VectorParams
    from ortak import COLLECTION, VECTOR_SIZE, embed, qdrant

    client = qdrant(ham=True)
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(COLLECTION, vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE))

    t0 = time.time()
    adim = 64
    for i in range(0, len(kayitlar), adim):
        grup = kayitlar[i:i + adim]
        # Başlığı da vektöre kat: "Belge: ... \n metin"
        vekt = embed([f"{k['baslik']}\n{k['metin']}" for k in grup])
        client.upsert(COLLECTION, points=[PointStruct(id=i + n, vector=v, payload=k) for n, (k, v) in enumerate(zip(grup, vekt))])
        n, gecen = min(i + adim, len(kayitlar)), time.time() - t0
        print(f"  {n}/{len(kayitlar)} parça yazıldı ({gecen:.0f} sn, kalan yaklaşık {gecen / n * (len(kayitlar) - n) / 60:.0f} dk)")
    client.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", required=True, nargs="+",
                    help="Bir ya da birden çok veri klasörü (ör. aday_ogrenci_envanter ogrenci_isleri kampus_yasami)")
    ap.add_argument("--dry-run", action="store_true", help="Sadece oku ve parçala, Ollama/Qdrant'a dokunma")
    a = ap.parse_args()

    for k in a.veri:
        if not os.path.isdir(k):
            sys.exit(f"Klasör bulunamadı: {k}")
    kayitlar, atlanan = belgeleri_topla(a.veri)
    # Aynı belgede birebir aynı metne sahip parçalar bir kez yazılır (aynı içerik aramada tekrar tekrar gelmesin)
    gorulen, tekil = set(), []
    for k in kayitlar:
        anahtar = (k["alan"], k["dosya"], re.sub(r"\s+", " ", k["metin"]).strip())
        if anahtar not in gorulen:
            gorulen.add(anahtar); tekil.append(k)
    if len(tekil) < len(kayitlar):
        print(f"  {len(kayitlar) - len(tekil)} tekrar eden parça atlandı")
    kayitlar = tekil
    if not kayitlar:
        sys.exit("Hiç parça çıkmadı; klasör yollarını kontrol edin.")

    print(f"\n{'Alan':<30} {'Dosya':>6} {'Parça':>7}")
    for alan in dict.fromkeys(k["alan"] for k in kayitlar):
        ks = [k for k in kayitlar if k["alan"] == alan]
        print(f"{alan:<30} {len({k['dosya'] for k in ks}):>6} {len(ks):>7}")
    print(f"{'TOPLAM':<30} {len({(k['alan'], k['dosya']) for k in kayitlar}):>6} {len(kayitlar):>7}\n")
    for alan, d, neden in atlanan:
        print(f"  atlandı: {alan}/{d} ({neden})")
    if a.dry_run:
        uzunluk = [len(k["metin"]) for k in kayitlar]
        print(f"\nParça uzunluğu: ort {sum(uzunluk) // len(uzunluk)}, en kısa {min(uzunluk)}, en uzun {max(uzunluk)}")
        return
    yaz_qdrant(kayitlar)
    import turkce
    turkce.kaydet([f"{k['baslik']}\n{k['metin']}" for k in kayitlar])  # Türkçe harfsiz yazılan soruları düzeltme sözlüğü
    print("Bitti.")


if __name__ == "__main__":
    sys.exit(main())
