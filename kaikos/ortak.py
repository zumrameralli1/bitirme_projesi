"""Ortak ayarlar ve Ollama / Qdrant yardımcıları."""
import os
import threading
import time

import requests

# "localhost" değil 127.0.0.1: Windows'ta Python "localhost"ta önce IPv6'yı (::1) dener; Ollama yalnızca IPv4'te
# dinlediği için Windows bağlantıyı birkaç kez yeniden deneyip her istekte ~2 sn kaybettirebiliyor.
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "bge-m3")
LLM_MODEL = os.environ.get("LLM_MODEL", "gemma4:e4b")

QDRANT_PATH = os.environ.get("QDRANT_PATH", os.path.join(os.path.dirname(__file__), "qdrant_db"))
COLLECTION = os.environ.get("COLLECTION", "aday")
VECTOR_SIZE = 1024  # bge-m3 çıktısı
KEEP_ALIVE = os.environ.get("KEEP_ALIVE", "30m")  # model bu süre boyunca bellekte kalır (demoda soğuk başlangıç olmasın)

# Uygulamada (servis.py) kullanılan ayarlar: Gemma 4 E4B, düşünme açık, gemma-rag, v2-dusunme (23.12.2026'dan beri).
# Hızlı hale dönmek için LLM_THINK=off (o zaman prompt da v2 olur). Model değiştirmek için ortam değişkenleri.
_DUSUNME = os.environ.get("LLM_THINK", "on")
UYGULAMA = {
    "model": os.environ.get("LLM_MODEL", "gemma4:e4b"),
    "think": {"on": True, "off": False}.get(_DUSUNME),
    "profil": os.environ.get("LLM_PROFIL", "gemma-rag"),
    "prompt": os.environ.get("LLM_PROMPT", "v2-dusunme" if _DUSUNME == "on" else "v2"),
}


# Soru anında embedding'i CPU'da çalıştır (EMBED_CPU=1): bge-m3 ekran kartında Gemma'ya yer bırakmaz ise
# Gemma'nın bir kısmı CPU'ya taşar ve cevaplar birkaç kat yavaşlar. Tek bir kısa soruyu CPU'da gömmek ~0,1-0,3 sn.
# (ingest.py bunu kullanmaz; binlerce parçayı gömmek için GPU kalır.)
SORGU_EMBED_CPU = os.environ.get("EMBED_CPU", "0") == "1"

# kaikos_12b.py ile açılınca 1 olur: düşünen cevaplar hizli_model.py üzerinden, 12B ile üretilir
HIZLI_12B = os.environ.get("HIZLI_12B") == "1"

_oturum = requests.Session()   # bağlantı açık tutulur, her istekte yeniden kurulmaz
_olcum = threading.local()     # son Ollama çağrısının süre ölçümleri (iş parçacığına özel)


def son_olcum():
    """Bu iş parçacığındaki son chat çağrısının Ollama ölçümleri (sn ve token)."""
    return dict(getattr(_olcum, "chat", {}))


def son_embed_suresi():
    return getattr(_olcum, "embed", None)


def _olcum_kaydet(j):
    """Ollama'nın döndürdüğü süreleri (nanosaniye) okunur hale getirir.

    yukleme_sn > 0 ise model o an belleğe yeniden yüklenmiş demektir (soğuk başlangıç).
    """
    ns = 1e9
    v = {"yukleme_sn": round(j.get("load_duration", 0) / ns, 2),
         "prompt_token": j.get("prompt_eval_count", 0),
         "prompt_sn": round(j.get("prompt_eval_duration", 0) / ns, 2),
         "cevap_token": j.get("eval_count", 0),
         "cevap_sn": round(j.get("eval_duration", 0) / ns, 2)}
    if v["cevap_sn"]:
        v["uretim_tok_sn"] = round(v["cevap_token"] / v["cevap_sn"], 1)
    if v["prompt_sn"]:
        v["prompt_tok_sn"] = round(v["prompt_token"] / v["prompt_sn"], 1)
    _olcum.chat = v


def _gonder(yol, body, timeout):
    if HIZLI_12B:  # takılırsa 12B sunucusunu yenileyip bir kez daha dener
        import hizli_model
        return hizli_model.gonder(yol, body)
    return _oturum.post(OLLAMA_URL + yol, json=body, timeout=timeout)


def _embed_istek(batch, cpu):
    body = {"model": EMBED_MODEL, "input": batch, "keep_alive": KEEP_ALIVE}
    if cpu:
        body["options"] = {"num_gpu": 0}
    r = _gonder("/api/embed", body, 300)
    if not r.ok:  # Ollama asıl nedeni gövdede yazar; raise_for_status onu göstermez
        raise requests.HTTPError(f"Ollama embed hatası {r.status_code}: {r.text[:300]}", response=r)
    return r.json()["embeddings"]


def _embed_dayanikli(batch, cpu):
    """Hata olursa: bir kez daha dener, sonra grubu tek tek gönderir, tek metin de olmazsa işlemcide dener."""
    try:
        return _embed_istek(batch, cpu)
    except requests.HTTPError as e:
        print(f"  ! {e} -> yeniden deneniyor")
        time.sleep(3)
    try:
        return _embed_istek(batch, cpu)
    except requests.HTTPError:
        if len(batch) > 1:
            return [v for metin in batch for v in _embed_dayanikli([metin], cpu)]
        if not cpu:
            print("  ! tek metin de hata verdi, işlemcide deneniyor")
            return _embed_istek(batch, True)
        print(f"  ! vektöre çevrilemeyen metin: {batch[0][:200]!r}")
        raise


def embed(texts, batch_size=16, cpu=False):
    """Metin listesini bge-m3 ile vektöre çevirir (Ollama /api/embed). cpu=True: ekran kartını kullanma."""
    t0 = time.time()
    vectors = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        vectors.extend(_embed_dayanikli(batch, cpu))
    _olcum.embed = round(time.time() - t0, 3)
    return vectors


NUM_CTX = int(os.environ.get("NUM_CTX", "8192"))  # Ollama varsayılanı küçük; kaynaklar kesilmesin

# Örnekleme (sampling) profilleri. Modeli üreticinin önerdiği ayarlarla denemek için.
# Qwen değerleri: Qwen3.5 model kartı / Unsloth rehberi (instruct = düşünme kapalı, thinking = düşünme açık).
PROFILLER = {
    "varsayilan": {"temperature": 0.2},
    "qwen-instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5},
    # RAG'e uyarlanmış: Qwen'in önerdiği top_p/top_k ama düşük sıcaklık ve presence_penalty yok
    # (presence_penalty, kaynaktaki sayıları/adları aynen tekrar etmeyi cezalandırabiliyor)
    "qwen-rag": {"temperature": 0.3, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0},
    "qwen-thinking": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0},
    # Gemma 4: Ollama model dosyasındaki (Google) değerler: temperature 1, top_k 64, top_p 0.95
    "gemma-onerilen": {"temperature": 1.0, "top_k": 64, "top_p": 0.95},
    # RAG'e uyarlanmış: Gemma'nın top_k/top_p değerleri, düşük sıcaklık
    "gemma-rag": {"temperature": 0.3, "top_k": 64, "top_p": 0.95},
    # DeepSeek R1: üretici 0.5-0.7 öneriyor (düşükte tekrar döngüsü riski); Ollama model dosyasındaki değerler
    "deepseek-r1": {"temperature": 0.6, "top_p": 0.95},
}


def chat(messages, model=None, think=None, profil="varsayilan", ek_ayar=None):
    """Ollama /api/chat çağrısı. think=None ise parametre hiç gönderilmez.

    Model cevabı tamamen 'düşünme' kısmına yazıp içeriği boş bırakırsa düşünme kapalı olarak bir kez daha denenir.
    """
    if think and HIZLI_12B:
        import hizli_model
        return "".join(hizli_model.dusunerek(messages, _olcum_kaydet)).strip() or "(Model boş cevap döndürdü.)"
    body = {
        "model": model or LLM_MODEL,
        "messages": messages,
        "stream": False,
        "keep_alive": KEEP_ALIVE,
        "options": {**PROFILLER[profil], "num_ctx": NUM_CTX, **(ek_ayar or {})},
    }
    if think is not None:
        body["think"] = think
    r = _gonder("/api/chat", body, 600)
    if r.status_code == 400 and "think" in r.text.lower() and "think" in body:
        body.pop("think")  # model düşünme modunu desteklemiyor
        r = _gonder("/api/chat", body, 600)
    r.raise_for_status()
    _olcum_kaydet(r.json())
    icerik = (r.json().get("message", {}).get("content") or "").strip()
    if not icerik and body.get("think") is not False:
        body["think"] = False
        r2 = _gonder("/api/chat", body, 600)
        if r2.ok:
            _olcum_kaydet(r2.json())
            icerik = (r2.json().get("message", {}).get("content") or "").strip()
    return icerik or "(Model boş cevap döndürdü.)"


def chat_akis(messages, model=None, think=None, profil="varsayilan"):
    """chat() ile aynı ayarlar, ama cevabı parça parça (token token) döndürür. Arayüzdeki canlı yazım için.

    Model düşünürken boş parça ("") döner; böylece çağıran taraf kullanıcının Durdur isteğini o sırada da görebilir.
    Model hiç içerik üretmezse (her şeyi düşünme kısmına yazarsa) düşünme kapalı, akışsız bir kez daha denenir.
    """
    import json
    if think and HIZLI_12B:
        import hizli_model
        _olcum.chat = {}
        yield from hizli_model.dusunerek(messages, _olcum_kaydet)
        return
    body = {
        "model": model or LLM_MODEL,
        "messages": messages,
        "stream": True,
        "keep_alive": KEEP_ALIVE,
        "options": {**PROFILLER[profil], "num_ctx": NUM_CTX},
    }
    if think is not None:
        body["think"] = think
    _olcum.chat = {}
    r = _oturum.post(f"{OLLAMA_URL}/api/chat", json=body, stream=True, timeout=600)
    if r.status_code == 400 and "think" in body:
        r.close()
        body.pop("think")
        r = _oturum.post(f"{OLLAMA_URL}/api/chat", json=body, stream=True, timeout=600)
    r.raise_for_status()
    uretildi = False
    try:
        for satir in r.iter_lines():
            if not satir:
                continue
            veri = json.loads(satir)
            if veri.get("error"):
                raise RuntimeError(veri["error"])
            parca = veri.get("message", {}).get("content") or ""
            if parca:
                if not uretildi:
                    parca = parca.lstrip()
                    if not parca:
                        continue
                uretildi = True
                yield parca
            elif veri.get("message", {}).get("thinking"):
                yield ""
            if veri.get("done"):
                _olcum_kaydet(veri)
                break
    finally:
        r.close()
    if not uretildi:
        yield chat(messages, model=model, think=False, profil=profil)


def model_yukle(model=None):
    """Modeli belleğe önceden yükler (ilk soruda 20-30 sn beklenmesin)."""
    _oturum.post(f"{OLLAMA_URL}/api/generate", json={"model": model or LLM_MODEL, "keep_alive": KEEP_ALIVE,
                                                     "options": {"num_ctx": NUM_CTX}}, timeout=300)
    embed(["ısınma"], cpu=SORGU_EMBED_CPU)


_indeks = None


def qdrant(ham=False):
    """Arama dizini (indeks.py). ham=True: Qdrant'ın kendisi; yalnızca ingest.py yazarken kullanır."""
    global _indeks
    if ham:
        from qdrant_client import QdrantClient
        return QdrantClient(path=QDRANT_PATH)
    if _indeks is None:
        from qdrant_client import QdrantClient
        from indeks import Indeks
        _indeks = Indeks(QdrantClient(path=QDRANT_PATH), COLLECTION)
    return _indeks
