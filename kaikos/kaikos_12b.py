"""Kaikos'u Gemma 4 12B ile açar (düşünme açık, hızlı). servis.py tek başına çalıştırılırsa eskisi gibi E4B kullanılır.

Kullanım:  python kaikos_12b.py                     # arayüz
           python kaikos_12b.py --kor dosya.txt     # aynı yoldan kör test (arayüz açılmaz)
12B yüklenemez ya da karta tam sığmazsa kendiliğinden E4B ile açılır.
"""
import atexit
import os
import sys

import requests

import hizli_model

KLASOR = os.path.dirname(os.path.abspath(__file__))
ASIL = "http://127.0.0.1:11434"


def karti_bosalt():
    """Asıl Ollama'da yüklü kalmış model kartta yer kaplamasın."""
    try:
        for m in requests.get(ASIL + "/api/ps", timeout=3).json().get("models", []):
            requests.post(ASIL + "/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=20)
    except requests.RequestException:
        pass  # asıl Ollama kapalıysa sorun değil


def on_iki_b_ac():
    """12B hazırsa True. Değilse nedenini yazar, kendi sunucusunu kapatır."""
    print("12B yükleniyor (10-20 saniye)...", flush=True)
    try:
        karti_bosalt()
        hizli_model.sunucu_ac(os.path.join(KLASOR, "kayitlar", "ollama_12b.log"))
        atexit.register(hizli_model.sunucu_kapat)
        kartta, hiz = hizli_model.yukle()
        print(f"12B hazır: kartta %{kartta}, saniyede yaklaşık {hiz} parça.", flush=True)
        if kartta >= 99:
            return True
        print("Model karta tam sığmadı (başka bir program kartı kullanıyor olabilir).")
    except Exception as e:
        print(f"12B açılamadı: {e}")
    hizli_model.sunucu_kapat()
    return False


def main():
    kor = "--kor" in sys.argv
    if on_iki_b_ac():
        os.environ.update({"HIZLI_12B": "1", "OLLAMA_URL": hizli_model.ADRES, "LLM_MODEL": hizli_model.MODEL, "LLM_PROFIL": "gemma-rag",
                           "LLM_THINK": "on", "LLM_PROMPT": "v2-dusunme", "EMBED_CPU": "1", "KEEP_ALIVE": "12h"})
    elif kor:
        raise SystemExit("Test 12B ile yapılacaktı, bu yüzden başlatılmadı.")
    else:
        print(">>> Kaikos E4B ile açılıyor.\n")
    if kor:
        dosyalar = [os.path.abspath(d) for d in sys.argv[sys.argv.index("--kor") + 1:]]
        eksik = [d for d in dosyalar if not os.path.exists(d)]
        if eksik or not dosyalar:
            raise SystemExit("Dosya bulunamadı: " + ", ".join(eksik))
        import test_kor
        for d in dosyalar:
            sys.argv = ["test_kor.py", d]
            test_kor.main()
        return
    import servis
    servis.main()


if __name__ == "__main__":
    main()
