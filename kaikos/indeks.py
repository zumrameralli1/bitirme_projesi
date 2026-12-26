"""Qdrant'taki bütün parçaları belleğe alıp arar.

Yerel Qdrant her aramada koşulları parça parça denetliyor; on binlerce parçada bu saniyeler sürüyor. Burada koşullar ve puan kesintileri
belge başına bir kez hesaplanır, benzerlik tek matris çarpımıyla bulunur. Veri yine Qdrant'tadır; bu sınıf yalnızca okur.
"""
import collections
import math
import re
from types import SimpleNamespace

import numpy as np


def kucuk(t):
    return t.replace("İ", "i").replace("I", "ı").lower()


def kok(w):
    """Kaba kök: 6+ harfte ilk 5, 4-5 harfte ilk 4 harf; kısa sözcük ve sayılar olduğu gibi."""
    return w[:5] if len(w) >= 6 and not w.isdigit() else w[:4] if len(w) >= 4 and not w.isdigit() else w


class Indeks:
    def __init__(self, istemci, koleksiyon):
        self._istemci, self._koleksiyon = istemci, koleksiyon
        self.payload, self.vektor = self._oku()
        # Qdrant diskten okurken sırayı korumuyor; belgelerin parçaları okunuş sırasına dizilir
        sira = sorted(range(len(self.payload)), key=lambda i: (self.payload[i].get("alan") or "", self.payload[i].get("dosya") or "", self.payload[i].get("sayfa") or 0, self.payload[i].get("parca") or 0))
        self.payload, self.vektor = [self.payload[i] for i in sira], self.vektor[sira]
        v = np.linalg.norm(self.vektor, axis=1, keepdims=True)
        self.vektor = self.vektor / np.where(v == 0, 1, v)
        # belge (alan + dosya) başına bilgiler
        yer, self.belgeler, no = {}, [], np.empty(len(self.payload), dtype=np.int32)
        for i, p in enumerate(self.payload):
            a = (p.get("alan", ""), p.get("dosya", ""))
            if a not in yer:
                yer[a] = len(self.belgeler)
                self.belgeler.append({"alan": a[0], "dosya": a[1], "baslik": kucuk(p.get("baslik", "") or ""), "kapsam": p.get("kapsam", "") or "",
                                      "grup": p.get("grup", "") or "", "tarih": p.get("tarih", "") or "", "parcalar": []})
            no[i] = yer[a]
            self.belgeler[yer[a]]["parcalar"].append(i)
        self.belge_no = no
        self.dosyadan = collections.defaultdict(list)
        for i, b in enumerate(self.belgeler):
            self.dosyadan[b["dosya"]].append(i)
        self._metin = [kucuk(p.get("metin", "") or "") for p in self.payload]
        self._kelime_dizini()

    def _oku(self):
        try:  # yerel Qdrant'ın bellekteki dizileri doğrudan alınır (scroll on binlerce parçada yavaş)
            k = self._istemci._client.collections[self._koleksiyon]
            silinen = np.asarray(k.deleted[:len(k.payload)], dtype=bool)
            v = np.asarray(k.vectors[""][:len(k.payload)], dtype=np.float32)
            if v.shape[0] != len(k.payload):
                raise ValueError
            return [p for p, s in zip(k.payload, silinen) if not s], v[~silinen]
        except Exception:
            pl, vk, ofset = [], [], None
            while True:
                n, ofset = self._istemci.scroll(self._koleksiyon, limit=2000, offset=ofset, with_payload=True, with_vectors=True)
                pl += [x.payload for x in n]
                vk += [x.vector for x in n]
                if ofset is None:
                    return pl, np.asarray(vk, dtype=np.float32)

    def _kelime_dizini(self):
        gecen, boy = collections.defaultdict(list), []
        for i, p in enumerate(self.payload):
            s = collections.Counter(kok(w) for w in re.findall(r"\w+", self._metin[i] + " " + self.belgeler[self.belge_no[i]]["baslik"]) if len(w) > 1)
            boy.append(sum(s.values()))
            for w, n in s.items():
                gecen[w].append((i, n))
        self._boy = np.asarray(boy, dtype=np.float32)
        self._ort = float(self._boy.mean()) if boy else 1.0
        self._gecen = {w: (np.fromiter((a for a, _ in l), np.int32, len(l)), np.fromiter((b for _, b in l), np.float32, len(l))) for w, l in gecen.items()}

    # ---------- arama ----------

    def benzerlik(self, vektor):
        v = np.asarray(vektor, dtype=np.float32)
        return self.vektor @ (v / (np.linalg.norm(v) or 1))

    def kelime_puani(self, kokler):
        """BM25: soru sözcüklerinin geçtiği parçalar, az geçen sözcük daha değerli."""
        puan = np.zeros(len(self.payload), dtype=np.float32)
        for w in kokler:
            if w in self._gecen:
                yer, n = self._gecen[w]
                idf = math.log(1 + (len(self.payload) - len(yer) + 0.5) / (len(yer) + 0.5))
                puan[yer] += idf * n * 2.2 / (n + 1.2 * (0.25 + 0.75 * self._boy[yer] / self._ort))
        return puan

    def agirlik(self, w):
        """Sözcük kökünün ayırt ediciliği: az geçen daha değerli, hiç geçmeyen 0."""
        n = len(self._gecen[w][0]) if w in self._gecen else 0
        return math.log(1 + len(self.payload) / n) if n else 0.0

    def nadir(self, kokler, en_fazla):
        """Bütün belgelerde en çok en_fazla parçada geçen soru sözcüklerinin bulunduğu parçalar (kişi adı, sistem adı, ders kodu gibi)."""
        yerler = [self._gecen[w][0] for w in kokler if w in self._gecen and len(self._gecen[w][0]) <= en_fazla]
        return np.unique(np.concatenate(yerler)) if yerler else np.empty(0, dtype=np.int32)

    def metinde(self, x):
        x = kucuk(x)
        return np.fromiter((i for i, m in enumerate(self._metin) if x in m), np.int32)

    # ---------- Qdrant ile aynı adlı işlevler (kodun kalanı bunları kullanır) ----------

    def scroll(self, koleksiyon=None, scroll_filter=None, limit=1000, **_):
        kosullar = [(c.key, c.match) for c in (scroll_filter.must if scroll_filter else [])]
        uygun = []
        for b in self.belgeler:
            if all(self._uyar(b.get(k, ""), m) for k, m in kosullar):
                uygun += b["parcalar"]
        return [SimpleNamespace(id=i, payload=self.payload[i]) for i in sorted(uygun)[:limit]], None

    @staticmethod
    def _uyar(deger, m):
        if getattr(m, "any", None) is not None:
            return deger in m.any
        if getattr(m, "text", None) is not None:
            return m.text in deger
        return deger == m.value

    def count(self, *_, **__):
        return SimpleNamespace(count=len(self.payload))

    def close(self):
        """Dizin program boyunca açık kalır; program kapanınca kendiliğinden kapanır."""
