"""Ders planı soruları: "YBS 3. sınıfta hangi dersler var", "seçmeli olarak ne alabilirim".

Yalın liste sorularında liste, indeksteki okul belgesinden satır satır alınır; modele yazdırılmaz (uzun listede ders atlıyor, uyduruyor ya da yarıda kalıyordu).
Diğer ders planı sorularında cevabı yine model yazar; burada yalnızca doğru yarıyılın ya da dersin geçtiği parça kaynakların başına konur.
"""
import re

# (dosya adı, cevapta yazılacak ad, soruda aranan sözcük). KKTC planı, Coğrafya'dan önce bakılır.
BOLUMLER = [
    ("mufredat_saglik_yonetimi_yan_dal", "Sağlık Yönetimi Yan Dal", r"sağlık yönet\w*(?: \w+){0,2} yan ?dal|yan ?dal(?: \w+){0,2} sağlık yönet"),
    ("mufredat_cografya_kktc", "Coğrafya (KKTC)", r"coğrafya\w*\W+(?:bölüm\w* )?(?:kktc|kıbrıs)|(?:kktc|kıbrıs)\w*(?: \w+){0,2} coğrafya"),
    ("mufredat_adalet", "Adalet (ön lisans)", r"adalet"), ("mufredat_bilgisayar_muhendisligi", "Bilgisayar Mühendisliği", r"bilgisayar müh\w*|bilgisayar(?= bölüm)"),
    ("mufredat_biyomedikal_muhendisligi", "Biyomedikal Mühendisliği", r"biyomedikal"), ("mufredat_cografya", "Coğrafya", r"coğrafya"),
    ("mufredat_dil_ve_konusma_terapisi", "Dil ve Konuşma Terapisi", r"dil ve konuşma|dkt"), ("mufredat_elektrik_elektronik_muhendisligi", "Elektrik-Elektronik Mühendisliği", r"elektrik|eem"),
    ("mufredat_endustri_muhendisligi", "Endüstri Mühendisliği", r"endüstri"), ("mufredat_fizyoterapi_ve_rehabilitasyon", "Fizyoterapi ve Rehabilitasyon", r"fizyoterapi|fizik ?tedavi|ftr"),
    ("mufredat_hemsirelik", "Hemşirelik", r"hemşirelik"), ("mufredat_hukuk", "Hukuk", r"hukuk"), ("mufredat_iktisat", "İktisat", r"iktisat"),
    ("mufredat_isletme", "İşletme", r"işletme(?!de mesleki|cilik)"), ("mufredat_laborant_ve_veteriner_saglik", "Laborant ve Veteriner Sağlık (ön lisans)", r"laborant|veteriner"),
    ("mufredat_odyoloji", "Odyoloji", r"odyoloji"), ("mufredat_psikoloji", "Psikoloji", r"psikoloji"), ("mufredat_saglik_yonetimi", "Sağlık Yönetimi", r"sağlık yönetimi"),
    ("mufredat_sosyoloji", "Sosyoloji", r"sosyoloji"), ("mufredat_sulama_teknolojisi", "Sulama Teknolojisi (ön lisans)", r"sulama"),
    ("mufredat_tarih", "Tarih", r"tarih(?=(?:te|in|de)? (?:\d|bölüm|oku|ders|müfredat|öğrenci|program|lisans|seçmeli|alan))"), ("mufredat_tip", "Tıp", r"tıp"),
    ("mufredat_uluslararasi_ticaret_ve_isletmecilik", "Uluslararası Ticaret ve İşletmecilik (İngilizce)", r"uluslararası ticaret|uti"),
    ("mufredat_yonetim_bilisim_sistemleri", "Yönetim Bilişim Sistemleri (İngilizce)", r"yönetim bilişim|ybs|mis"),
]
_BOLUM = [(d, ad, re.compile(rf"(?<!\w)(?:{soz})(?:'?\w*)")) for d, ad, soz in BOLUMLER]
_GUCLU = r"\W+(?:\(\w+\)\W+)?(?:bölüm|program|fakülte|mühendis|oku|öğrenci|müfredat|ders plan|\d ?\.? ?(?:sınıf|yarıyıl|dönem)|(?:birinci|ikinci|üçüncü|dördüncü|son) (?:sınıf|yarıyıl))"
HAVUZ_DOSYA = "alan_disi_secmeli_dersler_havuzu"
_SIRA = {"birinci": 1, "ilk": 1, "ikinci": 2, "üçüncü": 3, "dördüncü": 4, "beşinci": 5, "altıncı": 6, "yedinci": 7, "sekizinci": 8}
_SAYI = r"(\d|" + "|".join(_SIRA) + r")"
_BASKA = re.compile(r"yüksek ?lisans|doktora|tezli|tezsiz|enstitü|lisansüstü|(?<!\w)(?:çap|yl|dgs|yks)(?!\w)|çift ?anadal|erasmus|farabi|hazırlık|yan ?dal")
# Yalın liste sorusunda geçebilecek sözcükler; bunların dışında bir şey soruluyorsa cevabı model yazar
_YALIN = re.compile(
    r"hangi\w*|ne|neler\w*|nedir|ders\w*|var(?:dır)?|yok|m[ıiuü](?:y[ıiuü]\w*|d[ıiuü]r)?|liste\w*|göster\w*|say(?:ar)?|söyle\w*|yaz(?:ar)?|ver(?:il\w*|ir\w*)?|okut\w*|al(?:ıyor|ıyoruz|ıyorum|acağım|acağız|abilirim|abilir|abiliyorum|abiliyoruz|abileceğim|ınıyor|ınır|ınabilir|abileceği|ınacak|malıyım|ırım|ırız|ınmaktadır)\w*|"
    r"gör(?:ü|ec)\w*|işlen\w*|bulun\w*|yer|ol(?:arak|an|uyor)|seç(?:ebil|il|ec|im)\w*|seçmeli\w*|zorunlu\w*|alan|içi\w*|alaniçi|dışı\w*|alandışı|teknik|mesleki|havuz\w*|grup\w*|grub\w*|bölüm\w*|program(?!la|cı)\w*|öğren(?:ci\w*|mek|ebil\w*|iyor\w*|eceğ\w*)|öğretil\w*|oku\w*|"
    r"fakülte\w*|müfredat\w*|plan(?:ı\w*|da\w*)?|yarıyıl\w*|dönem\w*|sınıf\w*|güz\w*|bahar\w*|için|bana|ben|biz|bizim|bu|o|şu|da|de|ki|ve|ile|ya|acaba|peki|lütfen|hocam|kaikos|kanka|kral|merhaba|selam|tüm|bütün|hepsi\w*|tamam\w*|"
    r"üniversite\w*|bakırçay\w*|izmir|okul\w*|lisans\w*|ön|mühendisli\w*|rehabilitasyon\w*|işletmecilik\w*|sistemleri\w*|terapisi\w*|elektronik\w*|sağlık\w*|teknolojisi\w*|ingilizce|nin|nın|un|in|yi|yı|toplam|kapsamında|adları\w*|isimleri\w*|kodları\w*|istiyorum|öğrenmek|bilgi(?:si|leri)?|hakkında|mevcut\w*|genel|tam|güncel")
_LISTE = re.compile(r"hangi|dersler|neler|(?<!\w)ne(?!\w)|liste|göster|(?<!\w)say(?!\w)|müfredat|ders plan|var m|söyle|yaz|hepsi|tamam")
_EVET_HAYIR = re.compile(r"(?:zorunlu|seçmeli) m[ıiuü]|(?:abilir|ebilir|abiliyor|ebiliyor)\w* m[ıiuü]|zorunda|(?:ingilizce|türkçe) m[ıi]")  # "derslerini alabilir miyim" liste sorusu değildir
_OZELLIK = re.compile(r"akts|kredi|yarıyıl|dönem|sınıf|zorunlu|seçmeli|ders(?:i|ler\w*)? (?:var|ne|hangi|okut|veril|bulun|açıl|geç|yer al)|hangi ders|diye|ders(?:in)?(?: \w+)? kodu|havuz|müfredat|ders plan|açılıyor")
_BASKA_KONU = re.compile(r"sınav|final|vize|bütün?leme|devams|devam zorun|muaf|(?<!\w)staj|(?<!\w)ime(?!\w)|kaldım|kalırsam|itiraz|rapor|hoca|danışman|başvur|kayıt|ortalama|mezun|alttan|üstten|çakış|taban ?puan|kontenjan|bitirme proje|onay|yaz okul|başka (?:bir )?üniversite|aynı saat|uzaktan")
_HEPSI = re.compile(r"(?:peki |o zaman |bana |tamam )*(?:seçmeli )?(?:ders\w* )?(?:hepsi\w*|tamamı\w*|tümü\w*|bütün\w*|devamı\w*|gerisi\w*|kalan\w*)(?: ders\w*)?(?: (?:da|de))?(?: (?:listele|göster|yaz|ver|say|sırala|gör)\w*)?(?: (?:istiyorum|mısın|misin|lütfen))*")
GRUP = 20           # çok uzun listelerde her havuzdan ilk bu kadar ders yazılır
TAM_LISTE = 60      # toplam bu sayıyı geçmiyorsa hepsi yazılır
_GENEL_SOZ = re.compile(r"ders|donem|dönem|yarıyıl|zorunlu|seçmeli|kredi|bölüm|program|fakülte|müfredat|öğrenci|hangi|okuyor|alıyor|istiyor|lazım|gereki|toplam|ingilizce|türkçe|sınıf|alabil|alıyor|yapıyor|nerede|zaman|mühendis|dönemde")
PLAN_PARCASI = 4    # modele giden en fazla ders planı parçası (ders kodları çok yer tutuyor, okuma sınırı doluyor)

_planlar = {}

# ---------- lisansüstü ----------
LU_ALAN = "lisansustu_planlar"   # bu klasördeki planlar genel aramaya girmez; yalnızca aşağıdaki işlevler getirir
_LU = re.compile(r"yüksek ?lisans|doktora|(?<!\w)(?:tezli|tezsiz|master|lisansüstü)|(?<!\w)yl(?!\w)")
_LU_YALIN = re.compile(r"yüksek\w*|lisans\w*|tezli\w*|tezsiz\w*|doktora\w*|master\w*|lisansüstü\w*|yl|anabilim|dalı\w*|enstitü\w*|türkçe\w*|ortak\w*|uluslararası|olan\w*")
_LU_KISA = {"ybs": "yönetim bilişim sistemleri", "uti": "uluslararası ticaret ve işletmecilik", "eem": "elektrik elektronik mühendisliği", "isg": "iş sağlığı ve güvenliği", "cbs": "coğrafi bilgi sistemleri",
            "dkt": "dil ve konuşma terapisi", "ftr": "fizyoterapi ve rehabilitasyon"}
_lu = []


def kucuk(t):
    return t.replace("İ", "i").replace("I", "ı").lower()


def _sade(t):
    """Ders adı karşılaştırması: 'MATEMATİK II' = 'matematik 2'."""
    t = kucuk(t).translate(str.maketrans("ıçğöşüâîû", "icgosuaiu"))
    s = re.findall(r"[a-z0-9]+", t)
    return " ".join({"i": "1", "ii": "2", "iii": "3", "iv": "4"}.get(x, x) for x in s)


def plan_mi(p):
    d = str(p.get("dosya", ""))
    return d.startswith(("mufredat_", HAVUZ_DOSYA))


# ---------- belgeyi okuma ----------

_DERS = re.compile(r"- (\S+(?: \d+)?) (.+?) \(((?:ortak |staj, )?(?:zorunlu|seçmeli havuz|seçmeli)?[^()]*(?:AKTS|T-U-L)[^()]*)\)\s*$")


def _ders(satir):
    if satir.startswith("- ") and satir.rstrip().endswith("(seçmeli havuz)"):
        return {"kod": "", "ad": satir[2:].rsplit(" (", 1)[0], "tur": "seçmeli havuz", "akts": "", "havuz": True, "satir": satir[2:].rsplit(" (", 1)[0], "adet": ""}
    m = _DERS.match(satir)
    if not m:
        return None
    kod, ad, b = m.groups()
    akts, adet = re.search(r"AKTS (\d+(?:,\d+)?)", b), re.search(r"(\d+) ders seçilir", b)
    return {"kod": kod, "ad": ad, "tur": b.split(",")[0] if not b.startswith("T-U-L") else "", "akts": akts.group(1) if akts else "", "havuz": "seçmeli havuz" in b,
            "satir": f"{kod} {ad}", "adet": adet.group(1) if adet else ""}


def _oku(parcalar):
    """Bir belgenin parçalarını başlıklarına göre birleştirir: [{baslik, dersler: [(ders, parça)], parcalar}]"""
    bolumler = {}
    for p in sorted(parcalar, key=lambda x: x.get("parca") or 0):
        baslik, satirlar = None, {}
        for s in p.get("metin", "").split("\n"):
            m = re.match(r"\[Bölüm: (.+)\]\s*$", s) or re.match(r"##\s*(.+)", s)
            if m:
                baslik = m.group(1).strip()
                satirlar.setdefault(baslik, [])
            elif baslik and s.strip():
                satirlar[baslik].append(s.rstrip())
        for b, yeni in satirlar.items():
            k = bolumler.setdefault(b, {"baslik": b, "satirlar": [], "parcalar": []})
            onceki = [s for s, _ in k["satirlar"]]
            ortak = next((n for n in range(min(len(onceki), len(yeni)), 0, -1) if onceki[-n:] == yeni[:n]), 0)  # parçalar arası örtüşme
            k["satirlar"] += [(s, p) for s in yeni[ortak:]]
            k["parcalar"].append(p)
    for k in bolumler.values():
        k["dersler"] = [(d, p) for d, p in ((_ders(s), p) for s, p in k["satirlar"]) if d]
    return list(bolumler.values())


def planlar(client):
    """Bütün ders planları; ilk soruda indeksten bir kez okunur."""
    if _planlar:
        return _planlar
    from qdrant_client.models import FieldCondition, Filter, MatchAny
    from ortak import COLLECTION
    noktalar, _ = client.scroll(COLLECTION, scroll_filter=Filter(must=[FieldCondition(key="alan", match=MatchAny(any=["bolumler", LU_ALAN]))]), limit=20000, with_payload=True, with_vectors=False)
    gruplar, lu = {}, {}
    for n in noktalar:
        d = str(n.payload.get("dosya", ""))[:-4]
        if d.startswith("mufredat_lisansustu"):
            lu.setdefault(d, []).append(n.payload)
        elif d.startswith(("mufredat_", HAVUZ_DOSYA)):
            gruplar.setdefault(d, []).append(n.payload)
    _lu[:] = [x for d in sorted(lu) for x in _lu_oku(lu[d])]
    for dosya, parcalar in gruplar.items():
        b = _oku(parcalar)
        yy = {}
        for x in b:
            m = re.search(r": (\d+)\. (Yarıyıl|Yıl) dersleri(?: \(toplam (\d+) AKTS\))?", x["baslik"])
            if m:
                yy[int(m.group(1))] = {**x, "yil": m.group(2) == "Yıl", "toplam": m.group(3)}
        ilk = min(parcalar, key=lambda p: p.get("parca") or 0)
        ad = re.search(r"öğretim planı: (.+?)\. Mezuniyet", ilk.get("metin", ""))
        _planlar[dosya] = {"bolumler": b, "yariyil": yy, "havuzlar": [x for x in b if "seçmeli havuzu:" in x["baslik"] or dosya == HAVUZ_DOSYA], "ilk": ilk,
                           "plan_adi": ad.group(1) if ad else "", "baska_plan": "Sistemdeki diğer planlar" in ilk.get("metin", ""), "not": ilk.get("guncel_mi") or ""}
    return _planlar


def _lu_oku(parcalar):
    """Bir lisansüstü belgesindeki program(lar). Bir belgede iki ayrı plan olabilir ([plan: ...])."""
    b = _oku(parcalar)
    ilk = min(parcalar, key=lambda p: p.get("parca") or 0)
    m = re.match(r"(.+?) (tezli yüksek lisans|tezsiz yüksek lisans|doktora) ders planı", ilk.get("baslik", ""))
    if not m:
        return []
    gruplar = {}
    for x in b:
        pl = re.search(r"\[plan: (.+?)\](?=:| seçmeli)", x["baslik"])
        gruplar.setdefault(pl.group(1) if pl else "", []).append(x)
    sonuc = []
    for pl, bolumler in gruplar.items():
        yy = {}
        for x in bolumler:
            y = re.search(r": (\d+)\. (Yarıyıl|Yıl) dersleri(?: \(toplam (\d+) AKTS\))?", x["baslik"])
            if y:
                yy[int(y.group(1))] = {**x, "yil": False, "toplam": y.group(3)}
        en_az = re.search(r"Program en az (\d+) AKTS", ilk.get("metin", ""))
        sonuc.append({"alan": m.group(1), "seviye": m.group(2).split()[0], "ad": f"{m.group(1)} {m.group(2)}" + (" (İngilizce)" if len(gruplar) > 1 and "NGİLİZCE" in pl else ""), "bolumler": bolumler, "yariyil": yy, "ilk": ilk,
                      "havuzlar": [x for x in bolumler if "seçmeli havuzu:" in x["baslik"]], "not": ilk.get("guncel_mi") or "", "en_az": en_az.group(1) if en_az and len(gruplar) == 1 else "",
                      "sade": _sade(re.sub(r"\(.*?\)", " ", m.group(1))).split(), "ingilizce": "ngilizce" in (pl or m.group(1)) or "NGİLİZCE" in pl})
    return sonuc


def lu_bul(metin):
    """Soruda adı geçen lisansüstü programlar: (uyanlar, seviyesi tutmasa da aynı alandakiler)."""
    t = kucuk(metin)
    for k, v in _LU_KISA.items():
        t = re.sub(rf"(?<!\w){k}(?!\w)", v, t)
    s = f" {_sade(t)} "
    puanli = []
    if not _lu:
        return [], []
    for x in _lu:
        k = x["sade"]
        for n in range(len(k), 0, -1):  # "iş zekası yüksek lisansı" -> İş Zekası ve Veri Analitiği
            if (n < len(k) and n < min(2, len(k))) or len(k[n - 1]) < 3 and n < len(k):
                continue
            if re.search(" " + r"\w{0,5} ".join(map(re.escape, k[:n])) + r"\w{0,6} ", s):
                puanli.append((n, n == len(k), x))
                break
    if puanli:
        en = max((n, tam) for n, tam, _ in puanli)
        ayni = [x for n, tam, x in puanli if (n, tam) == en]
    else:  # "hukuk yüksek lisansı", "hemşirelik doktorası": adında bu geçen bütün programlar
        kok = [_sade(w)[:6] for w in re.findall(r"\w+", t) if len(w) >= 5 and not _LU_YALIN.fullmatch(w) and not _ISLEV.fullmatch(w) and not _YALIN.fullmatch(w) and _sade(w)[:6] not in ("muhend", "progra", "bolumu")]
        ayni = [x for x in _lu if kok and all(any(w.startswith(k) for w in x["sade"]) for k in kok[:2])]
    sev = {"tezsiz"} if "tezsiz" in t and "tezli" not in t else {"tezli"} if "tezli" in t and "tezsiz" not in t else set()
    if "doktora" in t:
        sev = {"doktora"} if not re.search(r"yüksek ?lisans|(?<!\w)yl(?!\w)|master", t) else {"doktora", "tezli", "tezsiz"}
    elif not sev:
        sev = {"tezli", "tezsiz", "doktora"} if "lisansüstü" in t else {"tezli", "tezsiz"}
    uyan = [x for x in ayni if x["seviye"] in sev]
    if "ingilizce" in t and any(x["ingilizce"] for x in uyan):
        uyan = [x for x in uyan if x["ingilizce"]]
    elif "türkçe" in t and any(not x["ingilizce"] for x in uyan):
        uyan = [x for x in uyan if not x["ingilizce"]]
    return uyan, ayni


def lu_liste(soru, client):
    """Yalın lisansüstü ders listesi sorusuysa (cevap, kaynaklar), değilse None."""
    t = kucuk(soru)
    if len(soru) > 220 or not re.search(r"ders|müfredat|seçmeli", t) or not _LISTE.search(t) or _EVET_HAYIR.search(t) or _BASKA_KONU.search(t.replace("uzaktan alg", "")) or re.search(r"(?<!\w)dersi (?:de |da )?\w+(?: al\w+)? ?m[ıiuü]", t):
        return None
    planlar(client)
    uyan, ayni = lu_bul(soru)
    if not ayni:
        return None
    adlar = {w[:5] for x in ayni for w in x["sade"]} | {_sade(w)[:5] for k, v in _LU_KISA.items() for w in [k] if re.search(rf"(?<!\w){k}(?!\w)", t)}
    temiz = re.sub(_SAYI + r" ?\.? ?(?:(?:ve|,|-) ?" + _SAYI + r" ?\.? ?)*(?:sınıf|yarıyıl|dönem|sömestr)\w*", " ", t)
    if not all(_YALIN.fullmatch(w) or _LU_YALIN.fullmatch(w) or _sade(w)[:5] in adlar for w in re.findall(r"\w+", temiz)):
        return None
    k = _Kaynak()
    if not uyan:
        return "Elimdeki lisansüstü ders planlarında bu düzeyde bir program yok. Aynı alanda olanlar:\n\n" + "\n".join(f"* {x['ad']} {k.etiket([x['ilk']])}" for x in ayni[:12]) + "\n\nHangisini istediğini yazarsan ders listesini verebilirim.", k.liste
    if len(uyan) > 1:
        ing = {(tuple(x["sade"]), x["seviye"]) for x in uyan if x["ingilizce"]}
        adlari = [x["ad"] + (" (Türkçe)" if not x["ingilizce"] and "ürkçe" not in x["ad"] and (tuple(x["sade"]), x["seviye"]) in ing else "") for x in uyan]  # seçince yeniden sormasın
        return f"Bu tarife uyan {len(uyan)} lisansüstü program var:\n\n" + "\n".join(f"* {a} {k.etiket([x['ilk']])}" for a, x in zip(adlari, uyan)) + "\n\nHangisini istediğini yazarsan (örneğin \"" + kucuk(adlari[0]).replace("(", "").replace(")", "") + " dersleri\") ders listesini verebilirim.", k.liste
    x = uyan[0]
    yy, hedef = x["yariyil"], zaman_bul(soru, False, max(x["yariyil"], default=8))
    if not yy or hedef and not any(h in yy for h in hedef):
        return None
    secilen = [h for h in hedef if h in yy] or sorted(yy)
    nerede = {}
    for no in sorted(yy):
        for d, _ in yy[no]["dersler"]:
            if d["havuz"]:
                nerede.setdefault(_sade(d["satir"]), []).append((no, d["adet"]))
    havuzlar = [h for h in x["havuzlar"] if h["dersler"] and (not hedef or any(no in hedef for no, _ in nerede.get(_havuz_adi(h), [])))]
    if "seçmeli" in t and "zorunlu" not in t:
        return _havuz_yaz(f"{x['ad']} seçmeli dersleri", x, havuzlar, nerede, t, k) if havuzlar else None
    gruplar = []  # tez dönemleri birbirinin aynısı: tek satırda
    for no in secilen:
        satirlar = [_ders_satiri(d) for d, _ in yy[no]["dersler"]]
        if gruplar and gruplar[-1][1] == satirlar and gruplar[-1][2] == yy[no]["toplam"] and gruplar[-1][0][-1] == no - 1:
            gruplar[-1][0].append(no); gruplar[-1][3].extend(yy[no]["parcalar"])
        else:
            gruplar.append(([no], satirlar, yy[no]["toplam"], list(yy[no]["parcalar"])))
    govde = [f"**{n[0]}{'-' + str(n[-1]) if len(n) > 1 else ''}. yarıyıl{', her biri' if len(n) > 1 else ''}{(',' if len(n) == 1 else '') + ' ' + top + ' AKTS' if top else ''}** {k.etiket(par[:1])}\n" + "\n".join(s) for n, s, top, par in gruplar]
    metin = f"{x['ad']} ders planına göre dersler" + (f" (program en az {x['en_az']} AKTS)" if x["en_az"] else "") + ":\n\n" + "\n\n".join(govde)
    if x["not"]:
        metin += "\n\nNot: " + x["not"].strip().rstrip(".") + "."
    if havuzlar:
        metin += "\n\n" + _havuz_yaz("Seçmeli havuzlarındaki dersler", x, havuzlar, nerede, t, k)[0]
    return metin, k.liste


def _lu_kokler(t, programlar):
    """Program adı ve genel sözcükler çıkınca kalan ders adı sözcüklerinin kökleri."""
    adlar = {w[:5] for x in programlar for w in x["sade"]}
    return [_sade(w)[:5] for w in re.findall(r"\w+", t) if len(w) > 2 and not w.isdigit() and not _ISLEV.fullmatch(w) and not _LU_YALIN.fullmatch(w) and _sade(w)[:5] not in adlar and w not in _LU_KISA
            and not re.fullmatch(r"kaç\w*|akts|kredi\w*|ne|zaman|hangi\w*|nedir|toplam", w)]


def lu_parcalar(soru, baglam):
    """Lisansüstü ders planı sorusunda modele verilecek parçalar."""
    t = kucuk(soru)
    uyan, ayni = lu_bul(soru)
    if not ayni and baglam and _LU.search(kucuk(_ogrenci(baglam))):
        uyan, ayni = lu_bul(_ogrenci(baglam))
    programlar = (uyan or ayni)[:4]
    if not programlar:
        return []
    s, bulunan = f" {_sade(soru)} ", []
    kodlar = {re.sub(r"\W", "", w) for w in re.findall(r"(?<!\w)[a-zçğıöşü]{2,6}[ /-]?\d{3,4}(?!\w)", t)}
    for x in programlar:
        eslesen = [(len(_sade(d["ad"])), p) for b in x["bolumler"] for d, p in b["dersler"] if not d["havuz"] and
                   (len(_sade(d["ad"])) > 4 and f" {_sade(d['ad'])} " in s or re.sub(r"\W", "", kucuk(d["kod"])) in kodlar)]
        if eslesen:
            en = max(u for u, _ in eslesen)
            bulunan += [p for u, p in eslesen if u == en][:2]
    if not bulunan:  # "yeterlilik kaçıncı yarıyılda" -> DOKTORA YETERLİLİK
        kokler = _lu_kokler(t, programlar)
        for x in programlar if kokler else []:
            bulunan += [p for b in x["bolumler"] for d, p in b["dersler"] if not d["havuz"] and all(any(w.startswith(k) for w in _sade(d["ad"]).split()) for k in kokler)][:2]
    if not bulunan:
        for x in programlar[:2]:
            hedef = [h for h in zaman_bul(soru) if h in x["yariyil"]]
            bulunan += [x["ilk"]] + [p for h in (hedef or [1, 2]) if h in x["yariyil"] for p in x["yariyil"][h]["parcalar"]][:2]
    return list({id(p): p for p in bulunan}.values())[:PLAN_PARCASI]


def lu_ders_notu(soru):
    """'İşletme tezsiz yüksek lisansta X dersi var mı': bütün plan taranır."""
    t = kucuk(soru)
    if not _lu or not _VAR_MI.search(t) or _BASKA_KONU.search(t):
        return ""
    uyan, _ = lu_bul(soru)
    if not 1 <= len(uyan) <= 3:
        return ""
    kokler = _lu_kokler(t, uyan)
    if not kokler:
        return ""
    sonuc = []
    for x in uyan:
        var = [d["satir"] for b in x["bolumler"] for d, _ in b["dersler"] if not d["havuz"] and all(any(w.startswith(k) for w in _sade(d["ad"]).split()) for k in kokler)]
        sonuc.append(f"{x['ad']} planında " + (f"VAR: {', '.join(dict.fromkeys(var[:3]))}" if var else "bu adla ders YOK"))
    return "Ders planlarının bütün yarıyılları ve seçmeli havuzları tarandı: " + "; ".join(sonuc) + ". Cevabı buna göre ver, 'bilgi yok' deme."


# ---------- soruyu anlama ----------

def bolum_bul(metin, son=False):
    """Sorudaki bölüm(ler). 'Adalet bölümünde medeni usul hukuku' sorusunda bölüm Adalet'tir, hukuk değil."""
    t = kucuk(metin)
    bulunan = []
    for d, ad, r in _BOLUM:
        for m in r.finditer(t):
            if not any(b <= m.start() < s for _, _, b, s, _ in bulunan):
                bulunan.append((d, ad, m.start(), m.end(), bool(re.match(_GUCLU, t[m.end():])) or "mühendis" in m.group(0)))
    if not bulunan:
        return []
    guclu = [x for x in bulunan if x[4]]
    secilen = guclu or [min(bulunan, key=lambda x: x[2])]
    if son:
        secilen = [max(secilen, key=lambda x: x[2])]
    return list(dict.fromkeys((d, ad) for d, ad, *_ in sorted(secilen, key=lambda x: x[2])))


def _no(s):
    return _SIRA.get(s) or int(s)


def zaman_bul(metin, yil_mi=False, son_yy=8):
    """'3. sınıf' -> [5, 6]; '3. sınıf bahar' -> [6]; '3. yarıyıl' -> [3]. Tıp'ta sınıf numarasının kendisi."""
    t = kucuk(metin)
    siniflar = [_no(x) for x in re.findall(_SAYI + r" ?\.? ?sınıf", t)]
    if re.search(r"(?<!\w)son sınıf", t):
        siniflar.append(son_yy if yil_mi else son_yy // 2)
    yy = []
    for m in re.finditer(r"((?:" + _SAYI[1:-1] + r")(?:(?: ?\.? ?(?:ve|,|-|ile) ?)(?:" + _SAYI[1:-1] + r"))*) ?\.? ?(?:yarıyıl|dönem|sömestr)", t):
        yy += [_no(x) for x in re.findall(_SAYI, m.group(1))]
    if yil_mi:  # Tıp: "Dönem 3", "dönem III"
        yy += [{"i": 1, "ı": 1, "ii": 2, "ıı": 2, "iii": 3, "ııı": 3, "iv": 4, "ıv": 4, "v": 5, "vi": 6, "vı": 6}.get(x) or int(x) for x in re.findall(r"(?<!\w)dönem (\d|[iı]{1,3}|[iı]?v|v[iı])(?!\w)", t)]
        return sorted(set(siniflar or yy))
    guz, bahar = bool(re.search(r"(?<!\w)güz", t)), bool(re.search(r"(?<!\w)bahar", t))
    if not siniflar:
        return sorted(set(yy))
    if any(y > 2 for y in yy):
        return sorted({y for y in yy if y > 2})
    donem = {1 if y == 1 else 0 for y in yy} or ({1} if guz and not bahar else {0} if bahar and not guz else {1, 0})
    return sorted({2 * s - d for s in siniflar for d in donem})


def yalin_mi(soru, bolumler=()):
    """Soruda ders listesinden başka bir şey istenmiyor mu? Yalnızca sorulan bölümün adı silinir; başka bir bölüm adı ders adı olabilir ("psikoloji dersi")."""
    t = kucuk(soru)
    for x, _, r in _BOLUM:
        if x in bolumler:
            t = r.sub(" ", t)
    t = re.sub(_SAYI + r" ?\.? ?(?:(?:ve|,|-) ?" + _SAYI + r" ?\.? ?)*(?:sınıf|yarıyıl|dönem|sömestr)\w*|son sınıf\w*|(?<!\w)dönem (?:\d|[iı]{1,3}|[iı]?v|v[iı])(?!\w)", " ", t)
    return all(_YALIN.fullmatch(k) for k in re.findall(r"\w+", t))


def _yariyil_adi(no, yil):
    return f"{no}. sınıf (yıl)" if yil else f"{no}. yarıyıl ({(no + 1) // 2}. sınıf {'güz' if no % 2 else 'bahar'})"


class _Kaynak:
    def __init__(self):
        self.liste = []

    def no(self, p):
        for i, (_, x) in enumerate(self.liste, 1):
            if x is p:
                return i
        self.liste.append((1.0, p))
        return len(self.liste)

    def etiket(self, parcalar):
        return "".join(f"[{self.no(p)}]" for p in parcalar)


def _ders_satiri(d):
    if d["havuz"]:
        ek = ", ".join(x for x in (f"{d['adet']} ders seçilir" if d["adet"] else "", f"{d['akts']} AKTS" if d["akts"] else "") if x)
        return f"* Seçmeli havuzu: {d['satir']}" + (f" ({ek})" if ek else "")
    tur = "staj" if d["tur"] == "staj" else d["tur"]
    return f"* {d['kod']} {d['ad']} ({', '.join(x for x in (tur, d['akts'] + ' AKTS' if d['akts'] else '') if x)})"


def _dipnot(plan, secilen, dersler):
    s = []
    n = {int(x) for x in re.findall(r"(\d)\.(?= (?:ve \d\. )?(?:yarıyıl|yıl))", plan["not"])}
    if plan["not"] and (not n or n & set(secilen)) and ("staj süresi" not in plan["not"] or any(d["tur"] == "staj" for d in dersler)):
        s.append("Not: " + plan["not"].strip().rstrip(".") + ".")
    if plan["plan_adi"]:
        s.append(f"Bu liste okulun Bilgi Paketi'ndeki \"{plan['plan_adi']}\" planına göredir." +
                 (" Daha eski bir plana bağlıysan derslerin farklı olabilir; hangi plana bağlı olduğunu UBYS'den veya danışmanından öğrenebilirsin." if plan["baska_plan"] else ""))
    return "\n\n" + " ".join(s) if s else ""


def liste_cevabi(soru, baglam, client):
    """Yalın ders listesi sorusuysa (cevap, kaynaklar), değilse None."""
    son = re.search(r"ÖĞRENCİNİN SON MESAJI: (.+)", baglam or "")
    if son and _HEPSI.fullmatch(re.sub(r"[^\w ]", "", kucuk(son.group(1))).strip()):  # kısaltılan listenin devamı: önceki liste sorusu bu kez kısaltılmadan
        onceki = re.findall(r"(?m)^(?:\d+\. )?(.+)$", _ogrenci(baglam[:son.start()]).strip())
        if onceki and "seçmeli" in kucuk(onceki[-1]):
            r = liste_cevabi(f"{onceki[-1].strip()} hepsini listele", baglam[:son.start()], client)
            if r:
                return r
    t = kucuk(soru)
    if _LU.search(t):
        return lu_liste(soru, client)
    if len(soru) > 220 or not re.search(r"ders|müfredat|seçmeli", t) or _BASKA.search(t) or not _LISTE.search(t) or _EVET_HAYIR.search(t) or not yalin_mi(soru, [d for d, _ in bolum_bul(soru)]):
        return None
    if re.search(r"(?<!\w)dersi (?:de |da )?\w+(?: al\w+)? ?m[ıiuü]", t) and "hangi" not in t:  # "ingilizce dersi var mı" tek bir dersi sorar
        return None
    P = planlar(client)
    if not P:
        return None
    secmeli, disi = "seçmeli" in t, bool(re.search(r"alan ?dışı", t))
    bolumler = bolum_bul(soru) or ([] if disi else bolum_bul(_ogrenci(baglam), son=True))
    k = _Kaynak()
    if disi and not re.search(r"alan ?içi", t):
        return _havuz_yaz("Alan dışı seçmeli dersler (bölümlerin ortak havuzu)", P[HAVUZ_DOSYA], P[HAVUZ_DOSYA]["havuzlar"], {}, t, k) if HAVUZ_DOSYA in P else None
    if not bolumler:
        if (secmeli or zaman_bul(soru)) and not baglam:
            return "Hangi bölüm için soruyorsun? Bölümünü de yazarsan (örneğin \"YBS 3. sınıfta hangi dersler var\") ders planındaki listeyi verebilirim.", []
        return None
    if len(bolumler) != 1 or bolumler[0][0] not in P or "yan_dal" in bolumler[0][0]:
        return None
    dosya, ad = bolumler[0]
    plan = P[dosya]
    yy = plan["yariyil"]
    if not yy:
        return None
    yil = next(iter(yy.values()))["yil"]
    hedef = zaman_bul(soru, yil, max(yy))
    if hedef and not any(h in yy for h in hedef):
        return f"{ad} ders planı {max(yy)} {'yıldan' if yil else 'yarıyıldan'} oluşuyor{'' if yil else f' ({max(yy) // 2} sınıf)'}; sorduğun dönem planda yok {k.etiket([plan['ilk']])}.", k.liste
    secilen = [h for h in hedef if h in yy] or sorted(yy)
    if secmeli and "zorunlu" not in t:
        nerede = {}
        for no in sorted(yy):
            for d, _ in yy[no]["dersler"]:
                if d["havuz"]:
                    nerede.setdefault(_sade(d["satir"]), []).append((no, d["adet"]))
        havuzlar = [h for h in plan["havuzlar"] if h["dersler"]]
        if hedef:
            havuzlar = [h for h in havuzlar if any(no in hedef for no, _ in nerede.get(_havuz_adi(h), []))]
        if not havuzlar:
            return None
        return _havuz_yaz(f"{ad} {' ve '.join(_yariyil_adi(h, yil) for h in secilen) + ' ' if hedef else ''}seçmeli dersleri", plan, havuzlar, nerede, t, k, yil)
    yalniz_zorunlu = "zorunlu" in t and not secmeli
    govde = []
    for no in secilen:
        x = yy[no]
        dersler = [d for d, _ in x["dersler"] if not (yalniz_zorunlu and d["havuz"])]
        govde.append(f"**{_yariyil_adi(no, yil)}{', ' + x['toplam'] + ' AKTS' if x['toplam'] else ''}** {k.etiket(x['parcalar'])}\n" + "\n".join(_ders_satiri(d) for d in dersler))
    return f"{ad} ders planına göre {'zorunlu ' if yalniz_zorunlu else ''}dersler:\n\n" + "\n\n".join(govde) + _dipnot(plan, secilen, [d for no in secilen for d, _ in yy[no]["dersler"]]), k.liste


def _havuz_adi(h):
    return _sade(h["baslik"].split("seçmeli havuzu:")[-1])


def _havuz_yaz(baslik, plan, havuzlar, nerede, t, k, yil=False):
    toplam = sum(len(h["dersler"]) for h in havuzlar)
    hepsi = toplam <= TAM_LISTE or bool(re.search(r"hepsi|tamam|tüm|bütün", t))
    govde, gorulen, kisaldi = [], {}, False
    for h in havuzlar:
        ad = h["baslik"].split("seçmeli havuzu:")[-1].strip()
        dersler = list({d["satir"]: d for d, _ in h["dersler"]}.values())
        yer = nerede.get(_havuz_adi(h), [])
        ek = f"; {', '.join(dict.fromkeys(str(n) for n, _ in yer))}. {'yılda' if yil else 'yarıyılda'} seçilir" if yer else ""
        kume = frozenset(d["satir"] for d in dersler)
        if kume in gorulen:
            govde.append(f"**{ad}** ({len(dersler)} ders{ek}) {k.etiket(h['parcalar'][:1])}\nDers listesi \"{gorulen[kume]}\" ile aynı.")
            continue
        gorulen[kume] = ad
        yazilan = dersler if hepsi or len(dersler) <= GRUP + 5 else dersler[:GRUP]
        kaynak = h["parcalar"] if len(yazilan) == len(dersler) else [p for p in h["parcalar"] if any(p is q and d["satir"] in {y["satir"] for y in yazilan} for d, q in h["dersler"])]
        kisaldi |= len(yazilan) < len(dersler)
        govde.append(f"**{ad}** ({len(dersler)} ders{ek}) {k.etiket(kaynak)}\n" + "\n".join(_ders_satiri(d) for d in yazilan) + (f"\n* ... ve {len(dersler) - len(yazilan)} ders daha" if len(yazilan) < len(dersler) else ""))
    son = "\n\nHavuzdaki her ders her dönem açılmayabilir; o dönem açılanları ders kaydında UBYS'de görürsün."
    if kisaldi:
        son += " Liste uzun olduğu için kısalttım; tamamı için \"seçmeli derslerin hepsini listele\" yazabilirsin."
    return f"{baslik}:\n\n" + "\n\n".join(govde) + son, k.liste


# ---------- modelin yazacağı sorularda doğru parça ----------

def _ogrenci(baglam):
    """Sohbet bağlamından yalnızca öğrencinin mesajları."""
    return re.sub(r"ÖĞRENCİNİN [^:\n]+:", " ", baglam or "")


def ilgili_parcalar(soru, baglam, client):
    """Sorulan dersin ya da yarıyılın geçtiği ders planı parçaları (en fazla 3); soru ders planı sorusu değilse boş."""
    t = kucuk(soru)
    kodlar = {re.sub(r"\W", "", x) for x in re.findall(r"(?<!\w)[a-zçğıöşü]{2,5}[ /-]?\d{3,4}(?!\w)", t)}
    if (_LU.search(t) or _LU.search(kucuk(_ogrenci(baglam))) and not bolum_bul(soru)) and (_OZELLIK.search(t) or kodlar) and not _BASKA_KONU.search(t.replace("uzaktan alg", "")):
        planlar(client)
        return lu_parcalar(soru, baglam)
    if not (_OZELLIK.search(t) or kodlar) or _BASKA_KONU.search(t) or (_BASKA.search(t) and not re.search(r"yan ?dal", t)):
        return []
    P = planlar(client)
    bulunan = []
    if kodlar:
        for d, x in P.items():
            bulunan += [p for b in x["bolumler"] for ders, p in b["dersler"] if re.sub(r"^m\d(?=[a-zçğıöşü])", "", re.sub(r"\W", "", kucuk(ders["kod"]))) in kodlar or re.sub(r"\W", "", kucuk(ders["kod"])) in kodlar]
    bolumler = [d for d, _ in (bolum_bul(soru) or bolum_bul(_ogrenci(baglam), son=True)) if d in P]
    if re.search(r"yan ?dal", t):
        bolumler = [d for d in bolumler if "yan_dal" in d]
    if len(bolumler) == 1 and bulunan:  # aynı kod birden çok bölümde olabilir: sorulan bölümünki önce
        bulunan.sort(key=lambda p: not str(p.get("dosya", "")).startswith(bolumler[0] + "."))
    tam = f" {_sade(soru)} "
    for d in bolumler[:2]:
        eslesen = []
        # bölümün kendi adı ders adı sanılmasın: "Uluslararası Ticaret ve İşletmecilikte istatistik" -> yalnızca istatistik
        kendi = [w for w in _sade(next((ad for x, ad, _ in BOLUMLER if x == d), "")).split() if len(w) > 3]
        s = " " + " ".join(w for w in tam.split() if len(kendi) < 3 or not any(w[:6] == k[:6] for k in kendi)) + " "
        for b in P[d]["bolumler"]:
            for ders, p in b["dersler"]:
                ad = _sade(ders["ad"])
                if ders["havuz"] or len(ad) < 4 or ad in ("staj",):
                    continue
                ek = "" if ad[-1].isdigit() else r"\w{0,4}"  # "mevzuat" -> "mevzuatı"
                if re.search(f" {re.escape(ad)}{ek} ", s):
                    eslesen.append((len(ad) + 1, p, ders))
                elif re.search(r" \d$", ad) and re.search(rf" {re.escape(ad[:-2])}(?! \d)", s) and len(ad) > 7:
                    eslesen.append((len(ad) - 2, p, ders))
        if eslesen:
            en = max(x[0] for x in eslesen)
            bulunan += [p for u, p, _ in eslesen if u >= en - 1]
        elif ders_ara(soru):  # "yapay zeka dersi var mı" -> YAPAY ZEKANIN TEMELLERİ; hiç yoksa planın ilk sayfası
            _, var, ortak, benzer = ders_ara(soru)
            bulunan += [p for _, p in var] or [P[d]["ilk"]] + [p for _, p in ortak[:1] + benzer[:1]]
        elif not kodlar:
            # "istatistik dersi": ders adının ayırt edici bir sözcüğü soruda geçiyorsa o dersler (seçmeli havuzdakiler dahil) de gelir
            sozcuk = [w for w in s.split() if len(w) >= 6 and not any(w[:6] == k[:6] for k in kendi) and not _GENEL_SOZ.match(w)]
            uyan = [p for b in P[d]["bolumler"] for ders, p in b["dersler"] if not ders["havuz"] and any(re.search(rf" {re.escape(w[:max(6, len(w) - 3)])}", f" {_sade(ders['ad'])}") for w in sozcuk)]
            istenen = zaman_bul(soru)  # "4. dönemdeki istatistik": 4. yarıyılın ve 3-4 havuzunun dersi önce
            uyar = lambda p: any(re.search(rf"\W{h}\. ?Yarıyıl|/{h}-\d|/\d-{h}(?!\d)", p.get("metin", "")[:160]) for h in istenen)
            uyan = sorted({id(p): p for p in uyan}.values(), key=lambda p: not uyar(p))
            bulunan += uyan[:2]
            yy = P[d]["yariyil"]
            if yy:
                yil = next(iter(yy.values()))["yil"]
                bulunan += [p for h in zaman_bul(soru, yil, max(yy)) if h in yy for p in yy[h]["parcalar"]]
    return list({id(p): p for p in bulunan}.values())[:PLAN_PARCASI if len(bolumler) > 1 else 3]


_STAJ_TURU = re.compile(r"zorunlu|seçmeli|mecbur|zorunda|şart m|isteğe|gönüllü|kaç (?:iş )?gün|kaç hafta|ne kadar|süre|(?<!\w)var m[ıi]")


def staj_parcasi(soru, client):
    """"Hukuk öğrencisi için staj zorunlu mu": staj sayfaları stajın nasıl yapılacağını anlatıyor, dersin zorunlu mu seçmeli mi olduğu yalnızca ders planında yazıyor.

    Planda adı staj geçen ders yoksa bir şey eklenmez; planda olmaması stajın olmadığı anlamına gelmez.
    """
    t = kucuk(soru)
    if not re.search(r"(?<!\w)staj", t) or not _STAJ_TURU.search(t) or re.search(r"(?<!\w)ime(?!\w)|mesleki eğitim|doktora|yüksek ?lisans", t):
        return []
    P = planlar(client)
    bolumler = [(d, ad) for d, ad in bolum_bul(soru) if d in P and d not in ("mufredat_tip", HAVUZ_DOSYA)]
    if len(bolumler) != 1:
        return []
    d, ad = bolumler[0]
    satir, ilk = {}, None
    for b in P[d]["bolumler"]:
        for z, p in b["dersler"]:
            if re.search(r"(?<!\w)staj", kucuk(z["ad"])) and not z["havuz"]:
                ilk = ilk or p
                satir.setdefault(z["satir"], (f"SEÇMELİ ders, yani zorunlu değil ({b['baslik']})" if "havuz" in kucuk(b["baslik"]) else f"ZORUNLU ders ({re.sub(r' [(]toplam.*', '', b['baslik'])})"))
    if not satir:
        return []
    return [{**ilk, "metin": f"{ad} ders planındaki staj dersleri:\n" + "\n".join(f"- {k}: {v}" for k, v in satir.items()), "parca": -1}]


def kaynaklara_ekle(soru, secilen, client, baglam="", en_fazla=8):
    """Doğru ders planı parçalarını başa alır; ders planı parçalarının toplamını sınırlar."""
    one = ilgili_parcalar(soru, baglam, client)
    if not one:
        staj = staj_parcasi(soru, client)
        skor = max([s for s, _ in secilen] + [0.6])
        return plan_siniri([(skor, p) for p in staj] + secilen)
    skor = max([s for s, _ in secilen] + [0.6])
    ayni = lambda p: (p.get("dosya"), p.get("parca"), p.get("sayfa"))
    on = {ayni(p) for p in one}
    return plan_siniri([(skor, p) for p in one] + [(s, p) for s, p in secilen if ayni(p) not in on])[:en_fazla]


def plan_siniri(secilen):
    n, sonuc = 0, []
    for s, p in secilen:
        if plan_mi(p):
            n += 1
            if n > PLAN_PARCASI:
                continue
        sonuc.append((s, p))
    return sonuc


_VAR_MI = re.compile(r"(?<!\w)ders(?:i|leri)? (?:de |da )?(?:var|yok|bulun\w+|geçiyor|okut\w+|veril\w+|açılıyor|alıyor|yer al\w+) ?m[ıiuü]")
_ISLEV = re.compile(r"hangi\w*|ders\w*|var|yok|m[ıiuü]\w{0,4}|bölüm\w*|program(?!la|cı)\w*|plan(?:ı\w*|da\w*)?|müfredat\w*|fakülte\w*|okuyorum|oku[ld]\w*|öğrenci\w*|seçmeli\w*|zorunlu\w*|alan|içi|alaniçi|dışı|alandışı|havuz\w*|diye|adlı|adında|"
                    r"isim\w*|bir|bulun\w+|geçiyor|okut\w+|veril\w+|açılıyor|alıyor|yer|için|bana|ben|bizim|bu|da|de|ve|ile|acaba|peki|lütfen|hocam|mühendisli\w*|sınıf\w*|yarıyıl\w*|dönem\w*|güz\w*|bahar\w*|kapsamında|ön|lisans\w*|kktc\w*|kıbrıs\w*")
_GENEL_KOK = {"giris", "temel", "yonet", "uygul", "genel", "ileri", "konul", "secil", "siste", "tekno", "mesle", "bilgi", "tekni", "yonte", "turk", "bilim", "yeni"}


def ders_ara(soru):
    """'Hukuk planında yapay zeka dersi var mı' -> (bölüm adı, adı uyan dersler, ortak havuzda uyanlar, adı benzeyenler). Soru böyle değilse None."""
    t = kucuk(soru)
    if not _planlar or not _VAR_MI.search(t) or _BASKA_KONU.search(t) or _BASKA.search(t):
        return None
    bolumler = [(d, ad) for d, ad in bolum_bul(soru) if d in _planlar]
    if len(bolumler) != 1 or bolumler[0][0] == "mufredat_tip":  # Tıp'ta dersler "Entegre" kurulların içinde; adı geçmiyor diye yok denemez
        return None
    d, ad = bolumler[0]
    t = re.sub(r"\W+".join(re.findall(r"\w+", re.sub(r"\(.*?\)", "", kucuk(ad)))) + r"\w*|elektrik\W+elektronik\w*", " ", t)
    t = next(r for x, _, r in _BOLUM if x == d).sub(" ", t)
    kokler = [_sade(w)[:5] for w in re.findall(r"\w+", t) if len(w) > 2 and not w.isdigit() and not _ISLEV.fullmatch(w) and not re.fullmatch(r"[ıi]{1,3}|[ıi]v", w)]
    if not kokler:
        return None

    def uyan(plan, kac=all, k=kokler):
        return [(z, p) for b in plan["bolumler"] for z, p in b["dersler"] if not z["havuz"] and kac(any(w.startswith(x) for w in _sade(z["ad"]).split()) for x in k)]
    ozel = [k for k in kokler if k not in _GENEL_KOK and len(k) >= 4]
    return ad, uyan(_planlar[d]), uyan(_planlar.get(HAVUZ_DOSYA, {"bolumler": []})), uyan(_planlar[d], any, ozel)[:4]


def ders_arama_notu(soru):
    r = ders_ara(soru)
    if not r or r[1]:
        return ""
    ad, _, ortak, benzer = r
    return (f"{ad} ders planının bütün yarıyılları ve kendi seçmeli havuzları tarandı: soruda geçen adla bir ders YOK. Cevaba bunu söyleyerek başla, 'bilgi yok' deme."
            + (f" Ortak alan dışı seçmeli havuzunda var: {', '.join(z['satir'] for z, _ in ortak[:3])}; bunu da yaz." if ortak else "")
            + (f" Bölümde adı buna benzeyen dersler: {', '.join(z['satir'] for z, _ in benzer)}; ilgiliyse kısaca an." if benzer else ""))


def sinif_notu(soru, kaynaklar):
    """'3. sınıf' ile '3. yarıyıl' karışmasın; planda olmayan ders için kesin sonuç verilsin."""
    return " ".join(x for x in (lu_ders_notu(soru) if _LU.search(kucuk(soru)) else ders_arama_notu(soru), _sinif_notu(soru, kaynaklar)) if x)


def _sinif_notu(soru, kaynaklar):
    if not any(plan_mi(p) or "ders planı" in kucuk(p.get("baslik", "")) for _, p in kaynaklar[:4]) or not re.search(r"ders|akts|yarıyıl|müfredat|seçmeli", kucuk(soru)):
        return ""
    if any(d == "mufredat_tip" for d, _ in bolum_bul(soru)):
        return ""
    s = sorted({_no(x) for x in re.findall(_SAYI + r" ?\.? ?sınıf", kucuk(soru))})
    return " ".join(f"{x}. sınıf, {2 * x - 1}. yarıyıl (güz) ve {2 * x}. yarıyıldır (bahar); {x}. yarıyıl ile karıştırma." for x in s if x > 1)
