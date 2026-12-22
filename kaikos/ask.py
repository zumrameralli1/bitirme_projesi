"""Soru sorar: retrieval (Qdrant) + yerel LLM (Ollama).

Kullanım:
    python ask.py                                  # etkileşimli
    python ask.py "Hazırlık sınıfı zorunlu mu?"    # tek soru
    python ask.py --model qwen3.5:9b --think off "..."
"""
import argparse
import re
import sys
import time

from ortak import COLLECTION, LLM_MODEL, PROFILLER, SORGU_EMBED_CPU, chat, embed, qdrant

TOP_K = 5         # modele giden kaynak sayısı
ADAY_K = 20       # vektör aramasında önce bu kadar aday alınır, sonra kelime/sayı eşleşmesiyle yeniden sıralanır
MIN_SKOR = 0.45   # en iyi kaynağın benzerliği bunun altındaysa LLM çağrılmaz, yönlendirme yapılır
SAYI_AGIRLIK = 0.15    # sorudaki sayılar (3,11 gibi) kaynakta birebir geçiyorsa eklenen puan
KELIME_AGIRLIK = 0.10  # sorudaki anahtar kelimeler kaynakta geçiyorsa eklenen puan
BASLIK_KISALTMA_AGIRLIK = 0.08  # sorudaki DGS/YKS gibi kısaltma belgenin başlığında geçiyorsa (ör. DGS sorusunda DGS belgesi öne çıksın)
GRUP_CEZASI = 0.06  # soru hazırlık/YDYO ile ilgili değilse hazırlık belgeleri bu kadar geriye itilir
GRUP_BELGE = re.compile(r"^(ydyo|dilmer|hazırlık|isteğe bağlı hazırlık|temel ingilizce|ote\b)")  # başlığı böyle başlayan belge "hazırlık belgesi" (küçük harfe çevrilmiş başlık)
GRUP_SORU = re.compile(r"hazırlık|ydyo|dilmer|yabancı dil|ingilizce|türkçe|oxford|ote\b|muafiyet|proficiency|quiz|kur\b")
SKOR_FARKI = 0.12      # en iyi kaynağın puanından bu kadar düşük kalan kaynaklar modele gönderilmez (zayıf, ilgisiz eşleşmeler)
AYNI_SAYFA_MAX = 3     # aynı belgenin aynı sayfasından en fazla bu kadar parça (uzun yönetmelik sayfalarında 3 gerekebiliyor)
BENZERLIK_ESIK = 0.85  # kelime kümeleri bu orandan fazla örtüşen parçalardan yalnızca biri alınır (tekrar eden içerik)
BOLUM_EK_MAX = 4       # bir listenin ('## Bölüm' başlıklı) en az 2 parçası geldiyse aynı bölümden eklenecek en fazla parça

# Kullanıcıların sık kullandığı kısaltmalar: hem vektör aramasına hem kelime eşleşmesine eklenir
KISALTMALAR = {
    "YBS": "Yönetim Bilişim Sistemleri", "ÇAP": "Çift Anadal", "AGNO": "Ağırlıklı Genel Not Ortalaması",
    "GNO": "Genel Not Ortalaması", "MMF": "Mühendislik ve Mimarlık Fakültesi",
    "İİBF": "İktisadi ve İdari Bilimler Fakültesi", "YDYO": "Yabancı Diller Yüksekokulu",
    "ÖİDB": "Öğrenci İşleri Daire Başkanlığı", "SKS": "Sağlık Kültür ve Spor Daire Başkanlığı",
    "UİK": "Uluslararası İlişkiler Koordinatörlüğü", "MYO": "Meslek Yüksekokulu",
    "KYK": "Kredi ve Yurtlar", "AKTS": "AKTS kredi", "YÖS": "Yabancı Öğrenci Sınavı",
    "DGS": "Dikey Geçiş Sınavı", "YKS": "Yükseköğretim Kurumları Sınavı",
}
DURAK = set("için ile veya gibi kadar hangi nedir nasıl neler midir mıdır olan olarak bir bu şu var mı mi mu mü kaç ne zaman kim yok her tüm hem ise şey"
             " miyim mıyım muyum müyüm misin mısın benim nın nin nun nün lık lik luk lük dan den tan ten".split())

SISTEM = """Sen İzmir Bakırçay Üniversitesi'nin bilgi asistanısın. Kullanıcılara Türkçe cevap verirsin.

Kurallar:
1. Yalnızca aşağıda verilen KAYNAKLAR'daki bilgiyi kullan. Kendi genel bilgini kullanma, tahmin yürütme.
2. Cevaptaki her bilginin sonuna dayandığı kaynağın numarasını köşeli parantezle yaz, örneğin [1] veya [2][3].
3. Kaynaklarda soruyu cevaplayan bilgi yoksa bunu açıkça söyle ve kullanıcıyı ilgili birime veya resmi sayfaya yönlendir. Asla bilgi uydurma.
4. Kaynaklar çelişirse daha yeni tarihli olanı esas al ve çelişkiyi kısaca belirt.
5. Kısa ve net yaz: önce doğrudan cevap, gerekiyorsa ardından madde madde adımlar.
6. Kişiye özel bilgi (not ortalaması, borç, öğrenci numarası gibi) istenirse bunu göremediğini söyle ve UBYS'ye veya Öğrenci İşleri'ne yönlendir.
7. Kaynaklardaki tablolar "Başlık: değer; Başlık: değer" satırları halindedir. Sayısal sorularda ilgili satırı bul ve değeri kaynaktaki yazımıyla aynen yaz: ondalık virgülü ve binlik noktayı koru (ör. 394,66336 ve 50.999; asla 39466336 yazma).
   Bir not, parantez içi açıklama veya istisna yalnızca hemen yanındaki maddeye aitse onu başka maddelere genelleme.
8. Kaynakta geçmişe ait bir anlatım varsa (ör. "kuruluşta 5 fakülte vardı", "2018-2019'da") bunu bugünkü durum gibi sunma; güncel listeyi tercih et.
9. Bir kaynak yalnızca belirli bir öğrenci grubu için geçerliyse (ör. hazırlık sınıfı, uluslararası öğrenci, Tıp Fakültesi) bunu cevapta belirt."""

SADE = """Sen yalnızca sana verilen bağlamdaki (context) bilgileri kullanan bir asistansın.
Sana sorulan soruyu SADECE verilen metne dayanarak yanıtla.
Eğer yanıt verilen bağlamda yoksa kesinlikle tahmin yürütme ve "Verilen bilgilerde bu soruya ait yanıt bulunmamaktadır." de.
Kullandığın bilginin sonuna kaynağın numarasını [1] gibi yaz."""

V2 = """Sen İzmir Bakırçay Üniversitesi'nin bilgi asistanısın. Görevin, KAYNAKLAR bölümündeki metinlere dayanarak soruyu Türkçe cevaplamak.

Nasıl çalışmalısın:
1. Önce soruyu cevaplayan cümleyi veya tablo satırını kaynaklarda bul. Cevabı yalnızca o bilgiden kur. Kaynakta olmayan hiçbir adım, tarih, sayı, ad veya ücret ekleme; genel bilgini kullanma.
2. Olumsuz ve sınırlayıcı ifadeleri dikkatle oku: "hariç", "dışında", "değildir", "yalnızca", "henüz başlamamıştır". Anlamlarını ters çevirme.
3. Bir satırın hangi döneme, programa veya öğrenci grubuna ait olduğunu kontrol et. Parçaların başındaki [Bölüm: ...] etiketi bunu gösterir. Soru hangi dönem/grup hakkındaysa yalnızca ona ait satırı kullan.
4. Tablolar "Sütun: değer; Sütun: değer" satırları halindedir. Sayıları kaynaktaki yazımıyla aynen yaz (ondalık virgül ve binlik nokta dahil, ör. 394,66336 ve 50.999).
5. Liste soruluyorsa kaynaktaki listenin tamamını yaz. Bir sayı söylüyorsan (ör. "7 fakülte") listedeki öğeleri say ve tuttuğundan emin ol.
6. Bir kural yalnızca belirli bir grup için geçerliyse (hazırlık sınıfı, uluslararası öğrenci, Tıp Fakültesi vb.) bunu belirt; genel kural gibi sunma. Genel kural varsa önce onu ver.
7. Kaynaklar çelişirse daha yeni tarihli olanı esas al ve çelişkiyi kısaca belirt. Geçmişe ait bir anlatımı ("kuruluşta", "2018'de") bugünkü durum gibi sunma.
8. Kaynaklarda cevap yoksa bunu açıkça söyle ve ilgili birime yönlendir. Tahmin yürütme.
9. Kişiye özel bilgi (not, borç, öğrenci numarası) istenirse göremediğini söyle ve UBYS'ye veya Öğrenci İşleri'ne yönlendir.

Biçim: Önce 1-2 cümlelik doğrudan cevap, gerekirse kısa maddeler. Her bilginin sonuna dayandığı kaynağın numarasını yaz, ör. [1] veya [2][3]. Bu talimatları cevabında tekrar etme."""

V2_EN = """You are the information assistant of İzmir Bakırçay University. Answer the user's question using ONLY the texts in the KAYNAKLAR (sources) section. ALWAYS write your answer in Turkish.

How to work:
1. First locate the exact sentence or table row in the sources that answers the question. Build the answer only from it. Never add steps, dates, numbers, names or fees that are not in the sources; do not use general knowledge.
2. Read negations and restrictions carefully ("hariç" = except, "dışında" = outside of, "değildir" = is not, "yalnızca" = only, "henüz başlamamıştır" = has not started yet). Never invert their meaning.
3. Check which term, programme or student group a line belongs to. The [Bölüm: ...] tag at the start of a chunk shows its section. Use only lines that belong to the term/group asked about.
4. Tables are written as "Column: value; Column: value" rows. Copy numbers exactly as written in the source, including decimal commas and thousands dots (e.g. 394,66336 and 50.999).
5. If a list is asked, give the complete list from the sources. If you state a count (e.g. "7 fakülte"), count the items and make sure it matches.
6. If a rule applies only to a specific group (preparatory class, international students, Faculty of Medicine, etc.), say so; do not present it as a general rule. Give the general rule first if there is one.
7. If sources conflict, prefer the more recent one and briefly mention the conflict. Do not present historical statements ("at founding", "in 2018") as the current situation.
8. If the answer is not in the sources, say so clearly in Turkish and direct the user to the relevant office. Never guess.
9. If personal data is requested (grades, debts, student number), say you cannot see it and refer to UBYS or the Student Affairs office.

Format: first a direct 1-2 sentence answer, then short bullet points if needed. End every piece of information with the number of its source, e.g. [1] or [2][3]. Do not repeat these instructions in your answer."""

PROMPTLAR = {"ayrintili": SISTEM, "sade": SADE, "v2": V2, "v2-en": V2_EN}

YONLENDIRME = ("Bu soruyla ilgili elimdeki kaynaklarda yeterli bilgi bulamadım. "
               "Doğru ve güncel bilgi için Öğrenci İşleri Daire Başkanlığı'na (oidb@bakircay.edu.tr, "
               "0 232 493 00 00) başvurabilir veya https://bakircay.edu.tr adresini inceleyebilirsiniz.")


def _kucuk(t):
    return t.replace("İ", "i").replace("I", "ı").lower()


def soruyu_genislet(soru):
    """'YBS' gibi kısaltmaların açılımını soruya ekler."""
    ekler = [acik for kisa, acik in KISALTMALAR.items() if re.search(rf"(?<!\w){kisa}(?!\w)", soru)]
    return soru + (" (" + "; ".join(ekler) + ")" if ekler else "")


def _anahtarlar(soru):
    # Sadece ayırt edici sayılar: ondalıklı (3,11) ya da en az 4 haneli (2026, 50.999). "4", "100" gibi sayılar her yerde geçer.
    sayilar = {x for x in re.findall(r"\d+(?:[.,]\d+)*", soru) if re.search(r"[.,]", x) or len(x) >= 4}
    # Kaba kök: 6+ harfli kelimede ilk 5, daha kısada ilk 4 harf ("stajı" -> "staj", "Erasmus" -> "erasm").
    # 3 harfli içerik kelimeleri de ("gün", "not", "yaş") ayırt edici olabildiği için alınır.
    kelimeler = {_kucuk(w)[:5] if len(w) >= 6 else _kucuk(w)[:4] for w in re.findall(r"\w+", soru)
                 if len(w) >= 3 and not w.isdigit() and _kucuk(w) not in DURAK}
    # DGS, YKS, YBS gibi 2-3 harfli kısaltmalar da ayırt edicidir (ör. DGS sorusunda YKS belgeleri gelmesin)
    kelimeler |= {_kucuk(w) for w in re.findall(r"\b[A-ZÇĞİÖŞÜ]{2,4}\b", soru)}
    return sayilar, kelimeler


def kaynaklari_getir(soru, k=TOP_K, client=None):
    """Vektör araması + basit kelime/sayı eşleşmesi (hibrit). Dönen skor: vektör benzerliği.

    client verilirse o bağlantı kullanılır ve kapatılmaz (servis.py tek bağlantıyı açık tutar).
    """
    genis = soruyu_genislet(soru)
    vektor = embed([genis], cpu=SORGU_EMBED_CPU)[0]
    kendi_baglantim = client is None
    client = client or qdrant()
    sonuc = client.query_points(COLLECTION, query=vektor, limit=max(k, ADAY_K), with_payload=True).points
    sayilar, kelimeler = _anahtarlar(genis)
    # yalnızca belge türünü ayıran sınav/kurum kısaltmaları (YBS gibi bölüm adları değil)
    kisaltmalar = {_kucuk(w) for w in re.findall(r"\b(?:DGS|YKS|YÖS|ALES|KPSS|YDS|YÖKDİL|TYT|AYT)\b", soru, re.I)}
    if not kisaltmalar and re.search(r"taban puan|başarı sırala", soru, re.I):
        kisaltmalar = {"yks"}  # sınav adı yoksa "taban puanı" YKS demektir; DGS puanları karışmasın
    if sayilar:
        # Sayı kanalı: tablolarda tüm parçalar birbirine benzediği için vektör araması doğru satırı kaçırabilir.
        # Sorudaki ayırt edici sayıyı (3,11 gibi) metninde birebir içeren parçaları da adaylara ekle.
        from qdrant_client.models import FieldCondition, Filter, MatchText
        gorulen = {p.id for p in sonuc}
        for x in sayilar:
            ek = client.query_points(COLLECTION, query=vektor, limit=10, with_payload=True,
                                     query_filter=Filter(must=[FieldCondition(key="metin", match=MatchText(text=x))])).points
            sonuc += [p for p in ek if p.id not in gorulen]
            gorulen |= {p.id for p in ek}
    puanli = []
    hazirlik_sorusu = bool(GRUP_SORU.search(_kucuk(soru)))
    for p in sonuc:
        metin = _kucuk(p.payload.get("baslik", "") + " " + p.payload.get("metin", ""))
        sayi = sum(1 for x in sayilar if re.search(rf"(?<![\d,.]){re.escape(x)}(?![\d])", metin)) / len(sayilar) if sayilar else 0
        kelime = sum(1 for w in kelimeler if w in metin) / len(kelimeler) if kelimeler else 0
        baslik = _kucuk(p.payload.get("baslik", ""))
        kisaltma = 1 if any(re.search(rf"(?<!\w){k}(?!\w)", baslik) for k in kisaltmalar) else 0
        # Hazırlık sınıfına özel kurallar (ör. %85 devam) genel soruda genel kuralın (yönetmelik) önüne geçmesin
        grup = GRUP_CEZASI if (not hazirlik_sorusu and GRUP_BELGE.search(baslik)) else 0
        puanli.append((p.score + SAYI_AGIRLIK * sayi + KELIME_AGIRLIK * kelime + BASLIK_KISALTMA_AGIRLIK * kisaltma - grup,
                       p.score, p.payload))
    puanli.sort(key=lambda x: -x[0])
    secilen = [(vs, pl) for _, vs, pl in cesitlendir(puanli, k)]
    try:
        secilen = bolumu_tamamla(secilen, client)
    finally:
        if kendi_baglantim:
            client.close()
    return secilen


def _bolum(metin):
    """Parçanın ait olduğu '## Bölüm' başlığı ('[Bölüm: X]' öneki ya da '## X' satırı)."""
    m = re.match(r"\[Bölüm: (.+?)\]\n", metin or "") or re.match(r"##\s*(.+)", metin or "")
    return m.group(1).strip() if m else None


def bolumu_tamamla(secilen, client, en_fazla=BOLUM_EK_MAX):
    """Uzun listeler (ör. bölüm bölüm Erasmus anlaşmaları) parçalara bölündüğünde arama listenin bir kısmını getirir.
    Aynı dosyanın aynı bölümünden en az 2 parça seçildiyse, o bölümün seçilmemiş parçaları da sırasıyla eklenir.
    """
    from collections import Counter
    from qdrant_client.models import FieldCondition, Filter, MatchValue
    sayac = Counter((p.get("dosya"), _bolum(p.get("metin"))) for _, p in secilen)
    hedefler = [key for key, n in sayac.items() if key[1] and n >= 2]
    if not hedefler:
        return secilen
    gorulen = {(p.get("dosya"), p.get("parca"), p.get("sayfa")) for _, p in secilen}
    eklenen = []
    for dosya, bolum in hedefler:
        noktalar, _ = client.scroll(COLLECTION, scroll_filter=Filter(must=[FieldCondition(key="dosya", match=MatchValue(value=dosya))]),
                                    limit=1000, with_payload=True, with_vectors=False)
        adaylar = sorted((n.payload for n in noktalar if _bolum(n.payload.get("metin")) == bolum
                          and (dosya, n.payload.get("parca"), n.payload.get("sayfa")) not in gorulen),
                         key=lambda p: (p.get("sayfa") or 0, p.get("parca") or 0))
        skor = min(s for s, p in secilen if p.get("dosya") == dosya)
        eklenen += [(skor, p) for p in adaylar[:en_fazla - len(eklenen)]]
        if len(eklenen) >= en_fazla:
            break
    return secilen + eklenen


def _kelime_kumesi(metin):
    return {w for w in re.findall(r"\w+", _kucuk(metin)) if len(w) > 2}


def cesitlendir(puanli, k):
    """Sıralı aday listesinden modele gidecek kaynakları seçer.

    - En iyi kaynağın puanından SKOR_FARKI'ndan fazla düşük kalanlar alınmaz.
    - Aynı sayfadan en fazla AYNI_SAYFA_MAX parça alınır.
    - Metni neredeyse aynı olan parçalardan yalnızca en yüksek puanlısı alınır.
    """
    secilen, kumeler, sayfa_sayisi = [], [], {}
    if not puanli:
        return secilen
    en_iyi = puanli[0][0]
    for oge in puanli:
        if len(secilen) >= k:
            break
        puan, _, pl = oge
        if secilen and puan < en_iyi - SKOR_FARKI:
            break
        sayfa = (pl.get("dosya") or pl.get("baslik"), pl.get("sayfa"))
        if sayfa_sayisi.get(sayfa, 0) >= AYNI_SAYFA_MAX:
            continue
        kume = _kelime_kumesi(pl.get("metin", ""))
        if any(len(kume & k2) / max(len(kume | k2), 1) >= BENZERLIK_ESIK for k2 in kumeler):
            continue
        secilen.append(oge); kumeler.append(kume)
        sayfa_sayisi[sayfa] = sayfa_sayisi.get(sayfa, 0) + 1
    return secilen


def kaynak_etiketi(p):
    s = f"{p['baslik']}"
    if p.get("sayfa"):
        s += f", s.{p['sayfa']}"
    return s


def kaynak_yetersiz(kaynaklar, min_skor=MIN_SKOR):
    return not kaynaklar or max(sk for sk, _ in kaynaklar) < min_skor


def mesajlari_kur(soru, kaynaklar, prompt="ayrintili"):
    """Modele gidecek mesajlar: sistem promptu + soru + numaralı kaynaklar + soru (tekrar)."""
    blok = []
    for i, (skor, p) in enumerate(kaynaklar, start=1):
        tarih = f" | tarih: {p['tarih']}" if p.get("tarih") else ""
        guncel = f" | güncellik: {p['guncel_mi']}" if p.get("guncel_mi") else ""
        blok.append(f"[{i}] {kaynak_etiketi(p)} | {p.get('birim', '')}{tarih}{guncel}\n{p['metin']}")
    mesajlar = [
        {"role": "system", "content": PROMPTLAR[prompt]},
        # Soru kaynakların hem önünde hem arkasında: küçük modeller uzun metinden sonra soruyu daha iyi hatırlıyor
        {"role": "user", "content": f"SORU: {soru}\n\nKAYNAKLAR:\n\n" + "\n\n---\n\n".join(blok)
                                    + f"\n\nSORU (tekrar): {soru}"},
    ]
    return mesajlar


def cevapla(soru, model=None, think=None, k=TOP_K, min_skor=MIN_SKOR, profil="varsayilan", prompt="ayrintili"):
    t0 = time.time()
    kaynaklar = kaynaklari_getir(soru, k)
    t_ret = time.time() - t0
    if kaynak_yetersiz(kaynaklar, min_skor):
        return {"cevap": YONLENDIRME, "kaynaklar": kaynaklar, "sure_retrieval": t_ret,
                "sure_llm": 0.0, "llm_cagrildi": False}
    mesajlar = mesajlari_kur(soru, kaynaklar, prompt)
    t1 = time.time()
    cevap = chat(mesajlar, model=model, think=think, profil=profil)
    return {"cevap": cevap.strip(), "kaynaklar": kaynaklar, "sure_retrieval": t_ret,
            "sure_llm": time.time() - t1, "llm_cagrildi": True}


TAKIP_PROMPT = """Bir üniversite bilgi asistanı ile kullanıcı arasındaki konuşmanın son kısmı ve kullanıcının YENİ SORUSU aşağıda.
Görevin: YENİ SORU'yu, konuşmayı görmeyen biri de anlayacak şekilde tek başına anlaşılır tek bir soru cümlesine çevirmek.
- "bu", "o", "peki ya", "onun", "orası", "ne zaman peki" gibi önceki konuya gönderme yapan ifadeleri konuşmadaki asıl konu adıyla değiştir.
- Yeni soru zaten tek başına anlaşılıyorsa ya da tamamen yeni bir konuysa onu AYNEN yaz.
- Soruyu cevaplama, yeni bilgi ekleme, açıklama yazma. Yalnızca soru cümlesini yaz.

Örnek 1
KONUŞMA: Kullanıcı: Yatay geçiş şartları neler? / Asistan: Kurumlar arası yatay geçiş için ...
YENİ SORU: Başvuru ne zaman?
Tek başına anlaşılır soru: Kurumlar arası yatay geçiş başvurusu ne zaman yapılır?

Örnek 2
KONUŞMA: Kullanıcı: Yemekhane ücreti ne kadar? / Asistan: Öğle yemeği ...
YENİ SORU: Kütüphane hafta sonu açık mı?
Tek başına anlaşılır soru: Kütüphane hafta sonu açık mı?"""


def takip_sorusunu_coz(soru, gecmis, model=None, think=False, profil="varsayilan"):
    """Takip sorusunu ("peki başvuru ne zaman?") önceki konuşmaya bakarak tek başına anlaşılır hale getirir.

    gecmis: [{"rol": "kullanici"|"asistan", "metin": "..."}, ...]  (en eski önce)
    Kaynak araması bu yeni soruyla yapılır; testte ölçülen cevap üretimi değişmez.
    """
    if not gecmis:
        return soru
    satirlar = []
    for m in gecmis[-4:]:  # son 2 soru-cevap yeterli
        metin = re.sub(r"\[\d+\]", "", m.get("metin", "")).strip()
        if m.get("rol") == "asistan":
            metin = metin[:500]
            satirlar.append(f"Asistan: {metin}")
        else:
            satirlar.append(f"Kullanıcı: {metin}")
    mesajlar = [
        {"role": "system", "content": TAKIP_PROMPT},
        {"role": "user", "content": "KONUŞMA:\n" + "\n".join(satirlar) + f"\n\nYENİ SORU: {soru}\n\nTek başına anlaşılır soru:"},
    ]
    try:
        yeni = chat(mesajlar, model=model, think=think, profil=profil, ek_ayar={"temperature": 0, "num_predict": 120})
    except Exception:
        return soru
    yeni = yeni.strip().splitlines()[0].strip().strip('"').strip("«»").strip() if yeni.strip() else ""
    yeni = re.sub(r"^(tek başına anlaşılır soru|soru)\s*:\s*", "", yeni, flags=re.I)
    # Saçma çıktıya karşı koruma: boş, çok uzun ya da model boş cevap mesajı döndürdüyse orijinali kullan
    if not yeni or len(yeni) > max(300, 3 * len(soru)) or yeni.startswith("(Model"):
        return soru
    return yeni


def yazdir(sonuc):
    print("\n" + sonuc["cevap"] + "\n")
    print("Kaynaklar:")
    for i, (skor, p) in enumerate(sonuc["kaynaklar"], start=1):
        print(f"  [{i}] ({skor:.2f}) [{p.get('alan', '')}] {kaynak_etiketi(p)} — {p.get('url', '')}")
    print(f"(retrieval {sonuc['sure_retrieval']:.1f} sn, LLM {sonuc['sure_llm']:.1f} sn)\n")


def think_arg(v):
    return {"on": True, "off": False, "yok": None}[v]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("soru", nargs="*")
    ap.add_argument("--model", default=LLM_MODEL)
    ap.add_argument("--think", choices=["on", "off", "yok"], default="yok",
                    help="Düşünme modu: on / off; 'yok' parametreyi göndermez (modelin varsayılanı)")
    ap.add_argument("--profil", choices=list(PROFILLER), default="varsayilan", help="Örnekleme ayarları profili")
    ap.add_argument("--prompt", choices=list(PROMPTLAR), default="ayrintili", help="Sistem promptu")
    a = ap.parse_args()
    if a.soru:
        yazdir(cevapla(" ".join(a.soru), model=a.model, think=think_arg(a.think), profil=a.profil, prompt=a.prompt))
        return
    print(f"Model: {a.model}. Çıkmak için boş satır.")
    while True:
        try:
            soru = input("Soru> ").strip()
        except EOFError:
            break
        if not soru:
            break
        yazdir(cevapla(soru, model=a.model, think=think_arg(a.think), profil=a.profil, prompt=a.prompt))


if __name__ == "__main__":
    sys.exit(main())
