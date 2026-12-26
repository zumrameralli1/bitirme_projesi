"""Başka modelleri aynı kör testlerle dener; uygulamanın ayarını değiştirmez.

Kullanım (servis kapalıyken):  python model_dene.py
                               python model_dene.py sohbet_a.txt sohbet_b.txt C:\\yol\\takip_c.txt
                               python model_dene.py --model gemma4:12b-it-qat --sinir 40
Her model indirilir, ilk sorularda hızına bakılır. Ortalaması sınırı aşan model bırakılır, diğeri bütün dosyaları cevaplar.
Çıktı: sonuclar/kor_<tarih>_<model>.csv
"""
import argparse
import os
import subprocess
import sys
import tempfile

KLASOR = os.path.dirname(os.path.abspath(__file__))
MODELLER = [("gemma4:12b-it-qat", "gemma-rag"), ("gemma4-12b-kart", "gemma-rag"), ("qwen3.5:9b", "qwen-thinking")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sinir", default="30", help="soru başına en fazla ortalama saniye")
    ap.add_argument("--dusunme", choices=["acik", "kapali"], default="acik")
    ap.add_argument("--model", help="yalnızca bu model (adının başı yeterli)")
    ap.add_argument("kitler", nargs="*", default=["sohbet_a.txt", "sohbet_b.txt"], help="soru dosyaları")
    a = ap.parse_args()
    sinir = a.sinir
    eksik = [k for k in a.kitler if not os.path.exists(os.path.join(KLASOR, k))]
    if eksik:  # saatler sonra değil, başta söylesin
        raise SystemExit(f"Dosya bulunamadı: {', '.join(eksik)}")
    ozet = []
    for acik in ("gemma4:e4b", "bge-m3"):  # önceki testten bellekte kalan modeller yer kaplamasın
        subprocess.run(["ollama", "stop", acik], capture_output=True)
    for model, profil in [m for m in MODELLER if not a.model or m[0].startswith(a.model)]:
        print(f"\n===== {model} =====", flush=True)
        if model == "gemma4-12b-kart":  # _yerel/model_kucult.py ile kurulan metin sürümü; bütün katmanlar ekran kartında kalsın
            dosya = os.path.join(tempfile.gettempdir(), "Modelfile_12b_kart")
            with open(dosya, "w", encoding="utf-8") as f:
                f.write("FROM gemma4-12b-metin\nPARAMETER num_gpu 99\n")
            subprocess.run(["ollama", "create", model, "-f", dosya])
        kurulu = subprocess.run(["ollama", "show", model], capture_output=True).returncode == 0
        if not kurulu and subprocess.run(["ollama", "pull", model]).returncode:
            ozet.append(f"{model}: indirilemedi")
            continue
        ortam = {**os.environ, "LLM_MODEL": model, "LLM_PROFIL": profil, "LLM_THINK": "on" if a.dusunme == "acik" else "off",
                 "LLM_PROMPT": "v2-dusunme", "EK_ARAMA": "1", "KOR_EK": "_dusunme-" + a.dusunme, "KOR_SURE_SINIRI": sinir,
                 "EMBED_CPU": "1"}  # arama modeli işlemcide çalışsın, ekran kartı büyük modele kalsın
        durum = "bütün testler tamam"
        for kit in a.kitler:
            kod = subprocess.run([sys.executable, os.path.join(KLASOR, "test_kor.py"), kit], cwd=KLASOR, env=ortam).returncode
            subprocess.run(["ollama", "ps"])  # 100% GPU yazmıyorsa model karta sığmamıştır
            if kod:
                durum = "çok yavaş, bırakıldı" if kod == 3 else f"{kit} sırasında hata verdi"
                break
        subprocess.run(["ollama", "stop", model])
        ozet.append(f"{model}: {durum}")
    print("\n===== ÖZET =====\n" + "\n".join(ozet))


if __name__ == "__main__":
    main()
