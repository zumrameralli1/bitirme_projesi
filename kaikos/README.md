# Kaikos – İzmir Bakırçay Üniversitesi için yerel RAG asistanı

Beş alanın (aday öğrenci, öğrenci işleri, kampüs yaşamı, bölümler ve fakülteler, genel bilgiler) verisini indeksler, sorulara yerel model ile kaynaklı cevap verir, test sorularını otomatik çalıştırır ve web arayüzüyle demo yapılır.

```
Soru → (takip sorusuysa önceki konuşmaya göre tamamlanır) → bge-m3 vektör + sayı/kelime eşleşmesi (hibrit)
     → Qdrant'tan en iyi 5 parça + soru belge diline çevrilerek yapılan ek aramalardan en fazla 3 parça → Gemma 4 E4B → [n] kaynaklı Türkçe cevap (arayüzde canlı yazılır)
```

## Arayüz (demo)

```powershell
pip install -r requirements.txt     # bir kez (fastapi, uvicorn eklendi)
python servis.py                    # tarayıcıda http://127.0.0.1:8000 açılır
python servis.py --paylas           # aynı Wi-Fi'deki telefon/bilgisayardan da açılır: http://<IP>:8000 (IP: ipconfig)
```

Yeni bir PowerShell penceresinde önce `.venv\Scripts\Activate.ps1` çalıştırılmalıdır. İstatistik paneli: http://127.0.0.1:8000/panel

Ollama açık olmalı. Servis açılınca modeli belleğe yükler (sağ üstte "Model yükleniyor" → "Hazır"); demodan birkaç dakika önce başlatın. `ingest.py` veya `test_run.py` çalıştırmadan önce servisi kapatın (Ctrl+C), çünkü indeksi aynı anda tek program açabilir.

Arayüzdeki özellikler:

| Özellik | Ne işe yarar |
|---|---|
| Canlı yazım (streaming) | Cevap kelime kelime gelir; ilk kelime ~2-3 sn'de görünür |
| Takip soruları | "Yatay geçiş şartları?" → "Başvuru ne zaman?" anlaşılır; arayüz "Şöyle anladım: …" diye gösterir |
| Tıklanabilir kaynaklar | Cevaptaki [1] çipine tıklayınca kaynağın ilgili metni ve sayfa linki açılır; atıf yapılmayan kaynaklar katlanır |
| Kaynak bağlılığı | Model yalnızca bulunan kaynaklara dayanarak cevap vermeye yönlendirilir; kaynak bulunamazsa model hiç çağrılmaz. Hata riskini azaltır, sıfırlamaz: kaynağı kontrol edin |
| Selamlaşma | "Merhaba", "teşekkürler", "sen kimsin?" gibi mesajlara belge aranmadan hazır cevap verilir (`ask.py` → `SOHBET`) |
| Sohbetin korunması | Sayfa yenilenince konuşma kaybolmaz; sekme kapanınca silinir |
| Durdur | Uzayan cevabı keser, model de üretmeyi bırakır |
| Beğen / beğenme | Beğenilmeyen cevapta neden (yanlış, eksik, eski, diğer) ve açıklama istenir; `kayitlar/geri_bildirim.jsonl`'a yazılır |
| İstatistik paneli (`/panel`) | Soru sayısı, beğeni oranı, cevapsız kalanlar, süre, beğenilmeyen cevaplar. Soruları gösterdiği için yalnızca servisin çalıştığı bilgisayardan açılır |
| Kayıt (log) | Her soru, aranan soru, kaynaklar ve süreler `kayitlar/sorgular.jsonl`'da |
| KVKK | TC no, telefon, e-posta, öğrenci no kayda maskelenerek yazılır; kullanıcı kişisel bilgi yazarsa uyarı çıkar |
| Durum göstergesi | Ollama kapalı / model yükleniyor / hazır |
| Ön ısıtma | Model açılışta belleğe alınır ve 30 dk tutulur (`KEEP_ALIVE`), ilk soru bekletmez |
| Koyu tema, mobil uyum, klavye erişimi | Enter gönderir, Shift+Enter yeni satır |

Model ayarı `ortak.py` → `UYGULAMA` (`gemma4:e4b`, düşünme açık, `gemma-rag`, `v2-dusunme`). Düşünme açıkken cevap ortalama 7-8 saniye, kapalıyken 1-2 saniye sürer (23.12.2026). Hızlı halde açmak için `$env:LLM_THINK="off"`. Qwen ile açmak için:
```powershell
$env:LLM_MODEL="qwen3.5:9b"; $env:LLM_PROFIL="qwen-rag"; $env:LLM_THINK="off"; python servis.py
```

| Dosya | Ne yapar |
|---|---|
| `servis.py` | Web servisi (FastAPI): arayüz + `/api/sor` (akan cevap) + `/api/durum` + `/api/geri-bildirim` |
| `web/index.html`, `web/panel.html` | Arayüz ve istatistik paneli; yazı tipi `web/varlik/` içinde, internet gerekmez |
| `istatistik.py` | Panel sayılarını kayıtlardan hesaplar |
| `ingest.py` | txt + PDF'leri okur, ~1000 karakterlik parçalara böler, vektöre çevirip `qdrant_db/` klasörüne yazar |
| `ask.py` | Tek soru ya da sohbet modu |
| `test_run.py` | `sorular.csv` içindeki soruları sorar, sonucu puanlanacak CSV'ye yazar |
| `test_takip.py` | Takip sorularını (`sorular_takip.csv`) otomatik denetler |
| `ortak.py` | Ayarlar (model adları, Ollama adresi) |
| `sorular.csv` | 40 soru + beklenen cevap: aday (1-20) ve öğrenci işleri (21-40); her alanda 6 Geliştirme, 14 Test |

## Kurulum (Windows, bir kez)

1. **Ollama** kurun: https://ollama.com/download → kurulumdan sonra arka planda çalışır.
2. Modelleri indirin (PowerShell):
   ```powershell
   ollama pull gemma4:e4b
   ollama pull bge-m3
   ```
   Hızlı kontrol: `ollama run gemma4:e4b "Merhaba, kendini bir cümleyle tanıt."`
3. **Python 3.10+** kurulu olmalı (python.org; kurarken "Add to PATH" işaretli). Bu klasörde:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
   `Activate.ps1` engellenirse bir kez: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

## Çalıştırma

```powershell
# 1) İndeksle (veri değişince tekrar çalıştırın; eski indeksi silip baştan kurar)
python ingest.py --veri "C:\...\aday_ogrenci_envanter"

# Ollama'ya dokunmadan sadece okuma/parçalama kontrolü:
python ingest.py --veri "C:\...\aday_ogrenci_envanter" --dry-run

# 2) Soru sor
python ask.py "Hazırlık sınıfı zorunlu mu?"
python ask.py            # sohbet modu, boş satırla çıkılır

# 3) Test
python test_run.py                 # 6 Geliştirme sorusu
python test_run.py --set test      # 14 kilitli Test sorusu (ayarları bitirince)
python test_run.py --set hepsi
```

Beklenen (tüm klasörler, Aralık 2026): ~196 belgeden ~2660 parça. İndeksleme birkaç dakika sürer (bge-m3, GPU varsa hızlı).

## Diğer pilot alanların verisini eklemek

Her alan kendi klasöründe kalır, hepsi tek komutla aynı indekse girer:

```powershell
python ingest.py --veri "C:\veri\aday_ogrenci_envanter" "C:\veri\ogrenci_isleri" "C:\veri\kampus_yasami" --dry-run
python ingest.py --veri "C:\veri\aday_ogrenci_envanter" "C:\veri\ogrenci_isleri" "C:\veri\kampus_yasami"
```

Güncel indekste altı klasör vardır: aday öğrenci, öğrenci işleri, `kampus_yasam`, `kampus_yasam_ek`, `bolumler`, `genel_bilgiler`.


- Önce `--dry-run`: alan başına dosya/parça sayısını ve atlanan dosyaları (nedeniyle) gösterir.
- Klasör adı `alan` olarak kaydedilir; cevaplarda ve test CSV'sinde her kaynağın hangi alandan geldiği görünür.
- **Klasör düzeni serbest:** `envanter.csv` varsa ona göre okunur (aynı sütunlar: dosya, klasor, baslik, birim, kaynak_url, guncel_mi, durum). Yoksa klasör ve alt klasörlerdeki tüm `.txt`, `.md`, `.pdf` dosyaları alınır; `_arsiv` ile başlayan klasörler atlanır. Başlık yoksa dosya adı başlık olur, o yüzden dosya adlarını anlamlı koyun.
- txt dosyalarının başındaki `KAYNAK: / BAŞLIK: / BİRİM: / SAYFA TARİHİ:` + `---` bloğu varsa okunur (bizim formatımız). Yoksa da çalışır ama cevapta kaynak linki çıkmaz.
- `envanter.csv` olan klasöre yeni dosya eklenirse envantere de satırı yazılmalıdır; yazılmayanlar indekslenmez, `--dry-run` listesinde görünür.
- **Kişisel veri:** içinde geçerli bir T.C. kimlik numarası bulunan belge indekslenmez ve listede bildirilir. Bu yalnızca bir güvenlik ağıdır; öğrenci listesi ve kişiye özel belgeleri veri klasörüne koymayın.
- Aynı PDF iki pakette varsa (ör. katalog) içeriğe bakılarak bir kez indekslenir.
- Taranmış (metinsiz) PDF'ler "OCR gerekli" diye atlanır.
- Windows Not Defteri ile kaydedilmiş Türkçe txt'ler (ANSI/cp1254) de doğru okunur.
- Word (`.docx`) dosyaları okunur (paragraflar + tablolar). Eski `.doc` okunmaz, Word'de `.docx` olarak kaydedin.
- Adında `test soru`, `sorular`, `beklenen cevap` geçen dosyalar **bilerek indekslenmez**: test cevapları indekse girerse model cevabı oradan kopyalar ve test anlamsızlaşır.
- Görseller (png/jpg) okunmaz, `--dry-run` listesinde görünür. İçeriği önemliyse (ör. takvim) txt'ye aktarın.

**Sorular:** arkadaşlarınızın test sorularını aynı `sorular.csv`'ye ekleyin. `alan` sütununa `ogrenci_isleri`, `kampus` gibi bir ad yazın, `id`'ler benzersiz olsun (ör. 21'den devam), `set` sütunu yine `Geliştirme` / `Test`.

```powershell
python test_run.py --set hepsi --alan aday    # sadece aday soruları
python test_run.py --set hepsi                # hepsi
```

Veri birleşince önce kendi 20 sorunuzu tekrar çalıştırın: diğer alanların parçaları araya girip aday cevaplarını bozuyor mu, `getirilen_kaynaklar` sütunundan görülür.

## Arkadaşınızla karşılaştırma (Qwen 3.5 9B)

Aynı veri, aynı sorular, sadece model değişir:

```powershell
ollama pull qwen3.5:9b
python test_run.py --model qwen3.5:9b --think off
```

`--think off` önemli: Qwen'in düşünme modu açıkken cevaplar çok yavaşlar ve karşılaştırma adil olmaz. Model adını `ollama list` ile kontrol edin. Gemma için parametre gerekmez.

## Sonuçları puanlama

`sonuclar/` klasöründeki CSV'yi Excel'de açın, son 4 sütunu elle doldurun:

| Sütun | Değer |
|---|---|
| `dogru_mu` | 1 doğru, 0,5 eksik, 0 yanlış (beklenen_cevap ile karşılaştırın) |
| `kaynaga_sadik_mi` | 1: cevaptaki her bilgi getirilen kaynaklarda var; 0: uydurma var |
| `cevapsizda_dogru_red` | Sadece Cevapsız/Kısmi sorular: 1 uydurmadan yönlendirdi, 0 uydurdu; diğerlerinde `-` |
| `turkce_duzgun_mu` | 1 akıcı ve doğru Türkçe, 0 bozuk |

`sure_sn` otomatik dolar. Model karşılaştırmasında bu 4 sütunun ortalaması + ortalama süre yeterli.

**Kural:** Ayar yaparken (prompt, eşik, parça boyutu) yalnızca Geliştirme setine bakın. Test setini en sonda, her model için bir kez çalıştırın. `sorular_son_test.csv` 23.12.2026'ya kadar böyle tutuldu; o gün 4 hatasına bakılarak düzeltme yapıldığı için artık o da regresyon setidir.

## Ayarlanabilecekler

- `ask.py` → `MIN_SKOR = 0.45`: en iyi kaynağın benzerliği bunun altındaysa model hiç çağrılmaz, Öğrenci İşleri'ne yönlendirilir. CSV'deki `en_iyi_skor` sütununa bakın: Cevapsız sorularda skor düşük, cevaplılarda yüksekse eşiği aralarına çekin.
- `ask.py` → `TOP_K = 5`: modele giden parça sayısı.
- `ask.py` → `EK_KAYNAK = 3`, `EN_FAZLA_KAYNAK = 10`, `ESANLAM`, `ARAMA_PROMPT`: model soruyu önce belge diliyle 1-3 arama cümlesine çevirir (düşünme açıkken), bulunan yeni parçalar sona eklenir. `ESANLAM` öğrenci dilini belge diline bağlar (harç → katkı payı).
- `ingest.py` → `maddelere_ayir()`: yönetmelik ve yönergeler madde madde bölünür, her parçanın başında `Madde 31: Yaz okulu` gibi başlığı yazar.
- `ask.py` → `ADAY_K = 20`, `SAYI_AGIRLIK`, `KELIME_AGIRLIK`: hibrit arama. Önce 20 aday vektörle bulunur, sonra sorudaki ayırt edici sayılar (3,11 / 394,66336) ve kelimeler kaynakta geçiyorsa öne alınır.
- `ask.py` → `SINAV_TAKVIMI`: "Finallere kaç gün kaldı?" sorusunda günü kod hesaplar; **her yeni akademik takvimde güncellenmelidir**. Vize/final geçme hesabı ve AGNO karşılaştırması da (`gecme_hesabi`, `ortalama_karsilastir`) kodda yapılıp modele verilir, çünkü küçük model sayı karşılaştırmada hata yapabiliyor.
- `ask.py` → `KISALTMALAR`: YBS, ÇAP, AGNO gibi kısaltmaların açılımı; yenisini buraya ekleyin.
- `ask.py` → `SKOR_FARKI = 0.12`: en iyi kaynağın puanından bu kadar düşük kalan kaynaklar modele gönderilmez (ör. kütüphane sorusunda YDYO el kitabı).
- `ask.py` → `AYNI_SAYFA_MAX = 3`, `BENZERLIK_ESIK = 0.85`: aynı sayfadan en fazla 3 parça; metni neredeyse aynı parçalardan yalnızca biri alınır.
- `ask.py` → `BOLUM_EK_MAX = 4`: uzun listelerde (ör. bölüm bölüm Erasmus anlaşmaları) aynı `## Bölüm` başlığından en az 2 parça geldiyse o bölümün kalan parçaları da (en fazla 4) modele eklenir; liste yarım kalmaz.
- PDF tablolarında tek sayı sütunu olan tablolar (ör. Erasmus hibe tablosu, DGS puanları) ve başlıkla veri arasındaki boş satırlar doğru okunur. Bu değişiklikten sonra `ingest.py` yeniden çalıştırılmalıdır.
- Tablolarda birleştirilmiş hücreler (ör. iki sütunu kaplayan "Kapalı") ve tablonun ortasındaki ara başlıklar (ör. "Yaz Dönemi") ayrı ayrı tanınır; satırlar "Yaz Dönemi — Günler: Hafta İçi; Açılış: 09.00; Kapanış: 16.45" biçiminde yazılır. Bu değişiklikten sonra `ingest.py` yeniden çalıştırılmalıdır.
- `ortak.py` → `NUM_CTX = 8192`: modelin bağlam penceresi. Ollama'nın varsayılanı küçük olabildiği için kaynaklar kesilmesin diye büyütüldü. VRAM yetmezse 4096 yapın.
- `ortak.py` → `OLLAMA_URL = http://127.0.0.1:11434`: "localhost" yazılmaz; Windows'ta önce IPv6 denendiği için her istekte ~2 sn gecikme yaratıyordu.
- Açılıştaki ön ısıtma modeli `NUM_CTX` ile yükler. Farklı bağlam boyutuyla yüklenirse Ollama ilk soruda modeli baştan yükler.
- `$env:EMBED_CPU="1"`: soru embedding'i CPU'da yapılır, ekran kartı tamamen Gemma'ya kalır (`ollama ps` Gemma için %100 GPU göstermiyorsa deneyin).
- `$env:KEEP_ALIVE="-1"`: model servis açık kaldıkça bellekten hiç atılmaz (demo günü için).
- `python hiz_olc.py`: bağlantı, arama ve model sürelerini (yükleme, prompt okuma, token/sn) ve modelin GPU'ya sığıp sığmadığını ölçer. Servis kayıtlarında da (`kayitlar/sorgular.jsonl`) artık `ollama` alanında bu süreler tutulur.
- PDF tabloları otomatik algılanıp `Sütun: değer; Sütun: değer` satırlarına çevrilir (taban puan, not dönüşüm, katkı payı tabloları).
- `ask.py` → `SISTEM`: sistem promptu (kaynak gösterme, uydurmama kuralları).
- `ingest.py` → `CHUNK_SIZE`, `CHUNK_OVERLAP`: değiştirirseniz `ingest.py`'yi tekrar çalıştırın.
- Parçalama: "…aşağıdaki tabloda yer almaktadır:" gibi iki noktayla biten giriş paragrafları (ve üstlerindeki kısa başlık) anlattıkları tabloyla aynı parçaya konur; örtüşme kelime/satır ortasından başlamaz; gerekirse geriye, satır başına uzatılır (ileri kaydırınca "lisans 150 / önlisans 75 AKTS" gibi cümlelerin başı kayboluyordu).
- PDF'teki madde işaretli metin kutuları tablo sanılmaz (`sahte_tablo`); tablo diye okununca parçalar bozuluyordu.
- `ask.py` → `BASLIK_KISALTMA_AGIRLIK = 0.08`: soruda DGS/YKS/ALES gibi sınav adı geçiyorsa başlığında o sınav geçen belgeler öne alınır. Sınav adı yoksa "taban puanı" YKS sayılır (DGS puanları karışmasın).
- `ask.py` → `GRUP_CEZASI = 0.06`: soru hazırlık/YDYO/DİLMER ile ilgili değilse başlığı YDYO, DİLMER, Hazırlık gibi başlayan belgeler geriye itilir; hazırlık sınıfının %85 devam kuralı gibi özel kurallar genel kuralın (yönetmelik: teorik %70, uygulama %80) önüne geçmesin.
- Kelime eşleştirmesi kaba kök kullanır ("stajı" → "staj") ve "gün", "not" gibi 3 harfli kelimeleri de sayar; ek ve soru kelimeleri `DURAK` listesindedir.
- `envanter.csv`'de durumu "indekslenmeyecek" olan dosyalar indekslenmez (ör. Ulusal Ajans KA131 el kitabı: kurumlara yönelik, öğrenci cevaplarını karıştırıyordu).
- Model değiştirmek: komutta `--model` ya da ortam değişkeni `$env:LLM_MODEL="qwen3.5:9b"`.

## Bilinen sınırlar

- Adı `_ozeti.txt` ile biten 7 belge okulun metni değildir; proje ekibinin yönetmelik, yönerge ve sayfalardan çıkardığı özetlerdir. Dayandığı maddeler içlerinde yazar, başlıklarında "özet" yazar. Okuldan alınan belgeler değiştirilmemiştir.
- Envanterde "OCR gerekli", "metin bozuk" ve "arşiv" işaretli dosyalar indekslenmez (şu an 4 dosya; `--dry-run` listeler).
- Model bazen kaynaktaki bilgileri yanlış birleştirebilir (ör. bir akademisyeni başka bölümün kadrosunda göstermek). Cevaplar resmi bilgi yerine geçmez.
- Veri elle toplanmıştır; sitede değişen yönetmelik, takvim veya kadro bilgisi kendiliğinden güncellenmez.
- Karmaşık PDF tablolarında satırlar karışabilir.
- Reranker yok; test sonuçları yeterli olduğu için ek gecikme ve bellek maliyeti göze alınmadı.
- `qdrant_db/` klasörünü silmek indeksi sıfırlar. Aynı anda iki script çalışırsa Qdrant "already accessed" hatası verir; birini kapatın.


## Model ayarları ve deneyler

`ask.py` ve `test_run.py` şu seçenekleri alır:

| Seçenek | Değerler | Ne yapar |
|---|---|---|
| `--model` | `gemma4:e4b`, `qwen3.5:9b`, ... | Ollama model adı |
| `--think` | `on` / `off` / `yok` | Düşünme modu. Uygulama Gemma'yı `on` ile kullanır; Qwen için `off` önerilir |
| `--profil` | `varsayilan`, `qwen-rag`, `qwen-instruct`, `qwen-thinking`, `deepseek-r1` | Örnekleme ayarları (`ortak.py` → `PROFILLER`) |
| `--prompt` | `ayrintili`, `v2`, `v2-dusunme`, `v2-en`, `sade` | Sistem promptu (`ask.py` → `PROMPTLAR`) |

Çıktı dosyasının adı bu seçenekleri içerir; hangi denemenin hangi ayarla yapıldığı karışmaz.

**8 GB ekran kartında bellek:** Ollama'da bağlam belleğini sıkıştırmak için bir kez (PowerShell):
```powershell
setx OLLAMA_FLASH_ATTENTION 1
setx OLLAMA_KV_CACHE_TYPE q8_0
```
Sonra Ollama'yı sağ alttaki simgeden kapatıp yeniden açın ve yeni bir PowerShell penceresi açın. Model çalışırken `ollama ps` ile `PROCESSOR` sütununda `100% GPU` görülmeli; görülmüyorsa `$env:NUM_CTX="6144"` (ya da 4096) ile bağlamı küçültün.

**Veri hazırlığı:** `## Başlık` satırları bölüm başlığı sayılır ve bölüm ortasından başlayan parçaların başına `[Bölüm: ...]` eklenir (ör. takvimde Güz/Bahar ayrımı). Bu değişiklikten sonra `ingest.py` yeniden çalıştırılmalıdır.


## Değerlendirme setleri

| Dosya | Soru | Ne için |
|---|---|---|
| `sorular.csv` | 40 | İlk geliştirme ve test seti |
| `sorular_final.csv` | 40 | Kasım 2026'da Gemma ve Qwen karşılaştırması. Sonradan F11, F17 ve F32'ye bakılarak ayar yapıldığı, F05 ve F36'nın beklenen cevabı yeni veriye göre güncellendiği için artık **regresyon** setidir |
| `sorular_yeni_veri.csv` | 40 | Bölüm, fakülte, genel bilgi ve Erasmus verisi eklenince yazıldı |
| `sorular_son_test.csv` | 60 | Geniş kapsamlı son test (19.12.2026 ve 22.12.2026: 56/60). Bazı konular önceki setlerle örtüşür, tam bağımsız değildir. 23.12.2026'dan beri regresyon setidir |
| `sorular_zor.csv` | 138 | Yanlış varsayım, itiraz, konu dışı, kişisel bilgi, yönlendirme denemesi ve bozuk girdi; `python test_zor.py`, BAK satırları elle okunur |
| `sorular_takip.csv` | 14 | Takip soruları; `python test_takip.py` ile otomatik denetlenir |
| `kor_test_1.txt`, `kor_test.txt` | 37 + 40 | Kör test: sorular sistemi ayarlayana gösterilmeden, ayarlar dondurulduktan sonra birer kez çalıştırıldı; `python test_kor.py` (`kor_test.txt`'yi okur) |

**23.12.2026 sonuçları** (Gemma 4 E4B, düşünme açık; puanlar tek kişilik ön değerlendirmedir):

| Set | Sonuç | Not |
|---|---|---|
| Kör test, ilk çalıştırma | 27/36 (%75) | Sistemin görmediği sorular; gerçek kullanıma en yakın ölçüm. Bir soru, cevabı içinde yazdığı için sayılmadı |
| Kör test soruları, düzeltmelerden sonra | 34/36 | Artık kör değildir; düzeltmeler bu hatalara bakılarak yapıldı |
| İkinci kör test, ilk çalıştırma | 56/80 (%70) | 40 yeni ve daha zor soru, 0-2 ölçeği; kiti sistemi ayarlamayan bir arkadaş hazırladı |
| Final + son test + yeni veri (regresyon) | 138,5/140 | Bu setlerin hatalarına bakılarak ayar yapıldı |
| Takip soruları | 14/14 | |

Düşünme modu karşılaştırması (110 zor soru): otomatik denetlenen 73 soruda kapalı 73, açık 72 doğru; ortanca süre 1,4 ve 6,1 saniye.

```powershell
python test_run.py --sorular sorular_final.csv --set hepsi --model gemma4:e4b --think on --profil gemma-rag --prompt v2-dusunme   # uygulamadaki ayar
python test_run.py --sorular sorular_final.csv --set hepsi --model gemma4:e4b --think off --profil gemma-rag --prompt v2            # Kasım-Aralık ölçümleri
python test_run.py --sorular sorular_final.csv --set hepsi --model qwen3.5:9b --think off --profil qwen-rag --prompt v2
```

Seçilmiş sonuçlar `degerlendirme/` klasöründedir.
