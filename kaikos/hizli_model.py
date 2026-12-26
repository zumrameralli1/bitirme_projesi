"""Gemma 4 12B'yi 8 GB'lık kartta düşünme açık ve hızlı çalıştırır (kaikos_12b.py ile açılır; servis.py tek başına E4B kullanır).

- Ollama'nın ikinci bir kopyasını sıkıştırılmış sohbet hafızasıyla kendi kapısında açar; asıl Ollama'nın ayarına dokunmaz.
- Yazmayı küçük yardımcı model (MTP) hızlandırır; her kelimeyi yine 12B onaylar.
- Düşünme, model taslak yazmaya başladığı yerde durur; cevap aynı düşünmenin devamı olarak yazılır.
- Süren istek hiçbir zaman yarıda koparılmaz (Ollama bundan sonra kilitlenebiliyor). Yanıt gelmezse sunucu yenilenip bir kez daha denenir.
"""
import json
import os
import re
import subprocess
import threading
import time

import requests

KAPI = 11435
ADRES = f"http://127.0.0.1:{KAPI}"
MODEL = "gemma4-12b-hizli"
AYAR = {"temperature": 0.3, "top_k": 64, "top_p": 0.95, "num_ctx": 8192}
ZAMAN_ASIMI = 60       # saniye; en uzun düşünme yaklaşık 15 sn sürüyor
DUSUNME_SINIRI = 1150  # düşünme en fazla bu kadar parça
CEVAP_SINIRI = 900
# Model taslak yazmaya ya da talimatları tek tek işaretlemeye başlayınca üretim sunucuda kendiliğinden durur
DURAK = ["*Drafting", "Drafting the", "*Draft:", "*Draft ", "Draft:", "*Final Polish", "Final Polish", "*Final Answer", "*Final answer", "Final Answer:", "*Final Check",
         "*Final check", "Final check of", "*Final Response", "Check constraints", "Check Constraints", "Checking constraints", "Check against", "Checking against",
         "*Self-Correction", "Self-Correction during", "Constraint Checklist", "Constraint Check:* Did", "Constraint check:* Did", "Constraint Check:* Only",
         "*Double check", "*Revised", "*Resulting"]
KAPANIS = "\n*   I have checked which rule applies. Now I write the complete final answer in Turkish, covering every part of the question and every condition.\n"

_sunucu = None
_gunluk = None
_yenile_kilit = threading.Lock()
_sira = threading.Lock()  # model aynı anda tek cevap yazar; bekleyen isteğin süresi sırası gelince başlar
_nesil = 0  # sunucu her yenilendiğinde artar; aynı takılma için iki kez yenilenmesin


# ---------- sunucu ----------

def _calistir(*komut):
    try:
        return subprocess.run(komut, capture_output=True, text=True, encoding="utf-8", errors="replace").stdout or ""
    except OSError:
        return ""


def _agaci_kapat(pid):
    """Ollama kapanınca altındaki llama-server kartı tutmaya devam edebiliyor; ikisi birlikte kapatılır."""
    if os.name == "nt":
        _calistir("taskkill", "/F", "/T", "/PID", str(pid))


def _kapiyi_bosalt():
    """Önceki çalıştırmadan kalan kendi sunucumuz varsa kapatır (başka programa dokunmaz)."""
    if os.name != "nt":
        return
    for satir in _calistir("netstat", "-ano", "-p", "TCP").splitlines():
        s = satir.split()
        if len(s) >= 5 and s[1] == f"127.0.0.1:{KAPI}" and s[2].endswith(":0") and s[-1].isdigit():
            if "ollama" in _calistir("tasklist", "/FI", f"PID eq {s[-1]}").lower():
                _agaci_kapat(s[-1])
                time.sleep(1)


def sunucu_ac(gunluk_yolu):
    global _sunucu, _gunluk
    _kapiyi_bosalt()
    ortam = {**os.environ, "OLLAMA_HOST": f"127.0.0.1:{KAPI}", "OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0",
             "OLLAMA_NUM_PARALLEL": "1", "OLLAMA_MAX_LOADED_MODELS": "2",
             "LLAMA_ARG_CACHE_RAM": "1024"}  # eski soruların saklandığı bellek (MB); sınırsız bırakılınca 8 GB'a çıkıp bilgisayarın belleğini dolduruyordu
    os.makedirs(os.path.dirname(gunluk_yolu), exist_ok=True)
    if _gunluk is None:
        _gunluk = open(gunluk_yolu, "w", encoding="utf-8", errors="replace")
    _sunucu = subprocess.Popen(["ollama", "serve"], env=ortam, stdout=_gunluk, stderr=subprocess.STDOUT)
    for _ in range(60):
        try:
            requests.get(ADRES + "/api/version", timeout=2)
            return
        except requests.RequestException:
            time.sleep(0.5)
    raise RuntimeError("12B için ikinci Ollama açılamadı.")


def sunucu_kapat():
    global _sunucu
    if _sunucu is None:
        return
    _agaci_kapat(_sunucu.pid)
    if _sunucu.poll() is None:
        _sunucu.terminate()
    try:
        _sunucu.wait(10)
    except subprocess.TimeoutExpired:
        _sunucu.kill()
    _sunucu = None


def _yenile(nesil):
    """Yanıt vermeyen sunucuyu kapatıp yeniden açar. Aynı anda iki istek takıldıysa yalnızca biri yeniler."""
    global _nesil
    with _yenile_kilit:
        if nesil != _nesil or _sunucu is None:
            return
        print("12B yanıt vermedi, yeniden başlatılıyor...", flush=True)
        yol = _gunluk.name
        sunucu_kapat()
        sunucu_ac(yol)
        _nesil += 1


def gonder(yol, govde, stream=False, zaman=ZAMAN_ASIMI):
    """Ollama'ya istek. Takılır ya da bağlantı koparsa sunucuyu yenileyip bir kez daha dener."""
    sirali = yol != "/api/embed"  # arama modeli işlemcide, ayrı çalışır
    if sirali:
        _sira.acquire()
    birak = sirali
    try:
        for deneme in (1, 2):
            nesil = _nesil
            try:
                r = requests.post(ADRES + yol, json=govde, stream=stream, timeout=zaman if deneme == 1 else 90)
                if r.status_code >= 500 and deneme == 1:  # ekran kartı belleği yetmedi ya da model çöktü: temiz sunucuyla bir kez daha
                    print(f"12B hata verdi ({r.text[:120]})", flush=True)
                    r.close()
                    _yenile(nesil)
                    continue
                birak = sirali and not (stream and r.status_code == 200)  # akan cevapta sırayı, cevabı okuyan bırakır
                return r
            except (requests.Timeout, requests.ConnectionError):
                if deneme == 2:
                    raise
                _yenile(nesil)
    finally:
        if birak:
            _sira.release()


def yukle(num_ctx=AYAR["num_ctx"]):
    """Modeli yükler; (kartta yüzde, saniyede parça) döner."""
    r = requests.post(ADRES + "/api/generate", timeout=180, json={
        "model": MODEL, "prompt": "Üniversite kütüphanesini iki cümleyle anlat.", "stream": False, "think": False, "keep_alive": "12h",
        "options": {**AYAR, "num_ctx": num_ctx, "num_predict": 80}})
    if r.status_code != 200:
        raise RuntimeError(r.text[:300])
    v = r.json()
    m = next((x for x in requests.get(ADRES + "/api/ps", timeout=10).json().get("models", []) if x["name"].startswith(MODEL)), {})
    return round(100 * m.get("size_vram", 0) / max(m.get("size", 1), 1)), round(v.get("eval_count", 0) / max(v.get("eval_duration", 1) / 1e9, 0.001))


# ---------- düşünerek cevap ----------

def _json(yol, govde):
    r = gonder(yol, {"model": MODEL, "stream": False, "keep_alive": "12h", **govde})
    if r.status_code != 200:
        raise RuntimeError(f"12B hatası {r.status_code}: {r.text[:200]}")
    return r.json()


def _istem(mesajlar):
    """Modele giden ham metin: Ollama'nın kendi biçimi; vermezse Google'ın belgesindeki biçim."""
    try:
        v = _json("/api/chat", {"messages": mesajlar, "think": True, "_debug_render_only": True, "options": {**AYAR, "num_predict": 1}})
        ham = (v.get("_debug_info") or {}).get("rendered_template")
        if ham:
            return ham.removeprefix("<bos>")
    except (RuntimeError, ValueError):
        pass
    sistem = "".join(m["content"].strip() for m in mesajlar if m["role"] == "system")
    return f"<|turn>system\n<|think|>{sistem}<turn|>\n" + "".join(
        f"<|turn>{'model' if m['role'] == 'assistant' else m['role']}\n{m['content'].strip()}<turn|>\n" for m in mesajlar if m["role"] != "system") + "<|turn>model\n"


def _tuket(r):
    """Durdur'a basılınca: üretim koparılmaz, kalan birkaç saniyelik cevap arka planda okunup atılır."""
    def is_():
        try:
            for _ in r.iter_lines():
                pass
        except requests.RequestException:
            pass
        finally:
            r.close()
            _sira.release()
    threading.Thread(target=is_, daemon=True).start()


class _Duzelt:
    """[1, 3] biçimindeki kaynak numaralarını [1][3] yapar; numara iki parçaya bölünmüş gelebilir."""

    def __init__(self):
        self.bekleyen = ""

    def ekle(self, metin, son=False):
        t = re.sub(r"<\|?[a-z_]+\|?>|\[[a-zçğıöşü]\]", "", self.bekleyen + metin)  # özel işaretler ve "[a]" gibi madde harfleri
        self.bekleyen = ""
        i = t.rfind("[")
        if not son and i >= 0 and "]" not in t[i:] and len(t) - i < 30 and re.fullmatch(r"\[(?:[\d,\s]*|[a-zçğıöşü])", t[i:]):
            t, self.bekleyen = t[:i], t[i:]
        return re.sub(r"\[\s*(\d{1,2}(?:\s*,\s*\d{1,2})+)\s*\]", lambda m: "".join(f"[{n.strip()}]" for n in m.group(1).split(",")), t)


def dusunerek(mesajlar, olcum=None):
    """Cevabı parça parça üretir. Düşünme bitince boş parça ("") verir; çağıran o sırada durdurma isteğine bakabilir. olcum: son ölçümleri alan işlev."""
    v = _json("/api/chat", {"messages": mesajlar, "think": True, "options": {**AYAR, "num_predict": DUSUNME_SINIRI, "stop": DURAK}})
    dusunme, bas = v["message"].get("thinking") or "", v["message"].get("content") or ""
    if olcum:
        olcum(v)
    yield ""
    duzelt = _Duzelt()
    if bas.strip():
        yield duzelt.ekle(bas.lstrip(), son=v.get("done_reason") != "length")
        if v.get("done_reason") != "length":  # düşünmeyi de cevabı da sınıra gelmeden bitirdi
            return
    ham = _istem(mesajlar)
    if not ham.rstrip().endswith("thought"):
        ham += "<|channel>thought\n"
    ham += dusunme.rstrip(" \n*-") + ("\n" if bas.strip() else KAPANIS) + "<channel|>" + bas
    r = gonder("/api/generate", {"model": MODEL, "prompt": ham, "raw": True, "stream": True, "keep_alive": "12h",
                                 "options": {**AYAR, "num_predict": CEVAP_SINIRI, "stop": ["<turn|>"]}}, stream=True)
    if r.status_code != 200:
        raise RuntimeError(f"12B hatası {r.status_code}: {r.text[:200]}")
    bitti, basladi = False, bool(bas.strip())
    try:
        for satir in r.iter_lines():
            if not satir:
                continue
            v = json.loads(satir)
            if v.get("error"):
                _yenile(_nesil)  # sonraki soru temiz sunucuyla başlasın
                raise RuntimeError(v["error"])
            parca = duzelt.ekle(v.get("response") or "", son=bool(v.get("done")))
            if not basladi:
                parca = parca.lstrip()
            if parca:
                basladi = True
                yield parca
            if v.get("done"):
                bitti = True
                if olcum:
                    olcum(v)
                break
    finally:
        if bitti:
            r.close()
            _sira.release()
        else:
            _tuket(r)
