"""Hız teşhisi: cevap süresinin nereye gittiğini ölçer.

Çalıştırma (servis.py ve test_run.py KAPALI olmalı, çünkü indeksi tek program açabilir):
    python hiz_olc.py
    python hiz_olc.py "Kütüphane hafta sonu açık mı?"

Ölçtükleri:
  1. Bağlantı gecikmesi: "localhost" ile 127.0.0.1 farkı (Windows IPv6 sorunu)
  2. Arama süresi: soru embedding'i + Qdrant
  3. Modelin süreleri: yükleme, prompt okuma (prefill), cevap üretme (token/sn)
  4. Modeller ekran kartına tam sığıyor mu (Ollama /api/ps)
"""
import statistics
import sys
import time

import requests

import ask
from ortak import (EMBED_MODEL, NUM_CTX, OLLAMA_URL, SORGU_EMBED_CPU, UYGULAMA, chat, qdrant,
                   son_embed_suresi, son_olcum)

SORU = sys.argv[1] if len(sys.argv) > 1 else "Ücretsiz yemek bursundan yararlanmanın şartları neler?"


def olc(f, n=3):
    s = []
    for _ in range(n):
        t = time.perf_counter()
        f()
        s.append(time.perf_counter() - t)
    return statistics.median(s)


print("\n1) Bağlantı gecikmesi (yeni bağlantı, 3 denemenin ortancası)")
for url in ("http://localhost:11434", "http://127.0.0.1:11434"):
    try:
        print(f"   {url:26s} {olc(lambda: requests.get(url + '/api/version', timeout=10)) * 1000:8.0f} ms")
    except Exception as e:
        print(f"   {url:26s} HATA: {e}")

print(f"\n2) Arama (embedding {'CPU' if SORGU_EMBED_CPU else 'GPU/otomatik'})  soru: {SORU}")
client = qdrant()
aramalar = []
for i in range(3):
    t = time.perf_counter()
    kaynaklar = ask.kaynaklari_getir(SORU, client=client)
    aramalar.append((time.perf_counter() - t, son_embed_suresi()))
client.close()
for i, (top, emb) in enumerate(aramalar, 1):
    print(f"   deneme {i}: toplam {top:.2f} sn  (embedding {emb:.2f} sn, Qdrant + sıralama {top - emb:.2f} sn)")
print(f"   {len(kaynaklar)} kaynak bulundu")

print(f"\n3) Model ({UYGULAMA['model']}, num_ctx {NUM_CTX}) — aynı soru 3 kez")
mesajlar = ask.mesajlari_kur(SORU, kaynaklar, UYGULAMA["prompt"])
olcumler = []
for i in range(3):
    t = time.perf_counter()
    cevap = chat(mesajlar, model=UYGULAMA["model"], think=UYGULAMA["think"], profil=UYGULAMA["profil"])
    o = son_olcum()
    o["toplam_sn"] = round(time.perf_counter() - t, 2)
    olcumler.append(o)
    print(f"   deneme {i + 1}: toplam {o['toplam_sn']:5.1f} sn | yükleme {o.get('yukleme_sn', 0):5.1f} sn | "
          f"prompt {o.get('prompt_token', 0)} token / {o.get('prompt_sn', 0):.1f} sn | "
          f"cevap {o.get('cevap_token', 0)} token, {o.get('uretim_tok_sn', 0)} token/sn")

print("\n4) Bellekteki modeller (ollama ps)")
tam_gpu = True
try:
    for m in requests.get(OLLAMA_URL + "/api/ps", timeout=10).json().get("models", []):
        boyut, vram = m.get("size", 0), m.get("size_vram", 0)
        oran = 100 * vram / boyut if boyut else 0
        if m.get("name", "").startswith(UYGULAMA["model"]) and oran < 99:
            tam_gpu = False
        print(f"   {m.get('name', ''):22s} {boyut / 1e9:5.1f} GB, ekran kartında %{oran:.0f}")
except Exception as e:
    print("   okunamadı:", e)

print("\nÖZET")
son = olcumler[-1]
if aramalar[-1][0] > 1:
    print("  - Arama 1 sn'den uzun: embedding yavaş. 'localhost' gecikmesi veya bge-m3'ün yeri (EMBED_CPU) kontrol edilmeli.")
if not tam_gpu:
    print("  - Gemma ekran kartına TAM SIĞMIYOR; bir kısmı CPU'da çalışıyor (birkaç kat yavaşlatır).")
    print("    Denenebilecekler: EMBED_CPU=1, OLLAMA_KV_CACHE_TYPE=q8_0, ekran kartını kullanan diğer programları kapatmak.")
if son.get("yukleme_sn", 0) > 1:
    print("  - Model her çağrıda yeniden yükleniyor (yükleme > 1 sn). Başka bir model/ayar Gemma'yı bellekten atıyor olabilir.")
maks_prompt = max(o.get("prompt_token", 0) for o in olcumler)
print(f"  - Bu sorunun promptu {maks_prompt} token (num_ctx {NUM_CTX}).")
print(f"  - Isınmış hızlar: prompt okuma ~{son.get('prompt_tok_sn', 0)} token/sn, cevap üretme ~{son.get('uretim_tok_sn', 0)} token/sn")
print("\nBu çıktının tamamını kopyalayıp gönder.\n")
