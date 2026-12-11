"""
Veri temizleme, Türkçe il normalizasyonu ve dinamik konum seçimi algoritmaları:
- Dinamik Pareto Analizi (en yakın kümülatif yüzde / argmin |% - eşik|)
- Dinamik K-Means Kümeleme ve Dirsek (Elbow / Kneedle) Yöntemi (Febrian & Mutasowifin, 2025)
- Dinamik Minimax / p-Center Optimizasyonu (Hakimi, 1964; 1965)

Bu modülde hiçbir sabitlenmiş (hardcoded) il sonucu, il sayısı veya tesis seçimi bulunmaz.
"""

from __future__ import annotations

from itertools import combinations
import math
import os
from pathlib import Path
import re
import tempfile
import time
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


# ==========================================
# TÜRKİYE 81 İL COĞRAFİ REFERANS KOORDİNATLARI
# ==========================================
IL_KOORDINATLARI: Dict[str, Tuple[float, float]] = {
    "Adana": (37.0000, 35.3213),
    "Adıyaman": (37.7648, 38.2786),
    "Afyonkarahisar": (38.7507, 30.5567),
    "Ağrı": (39.7191, 43.0503),
    "Aksaray": (38.3687, 34.0370),
    "Amasya": (40.6499, 35.8353),
    "Ankara": (39.9334, 32.8597),
    "Antalya": (36.8969, 30.7133),
    "Ardahan": (41.1105, 42.7022),
    "Artvin": (41.1828, 41.8183),
    "Aydın": (37.8380, 27.8456),
    "Balıkesir": (39.6484, 27.8826),
    "Bartın": (41.6344, 32.3375),
    "Batman": (37.8812, 41.1351),
    "Bayburt": (40.2552, 40.2249),
    "Bilecik": (40.1451, 29.9799),
    "Bingöl": (38.8847, 40.4939),
    "Bitlis": (38.4006, 42.1095),
    "Bolu": (40.7392, 31.6116),
    "Burdur": (37.7183, 30.2823),
    "Bursa": (40.1828, 29.0667),
    "Çanakkale": (40.1553, 26.4142),
    "Çankırı": (40.6013, 33.6134),
    "Çorum": (40.5506, 34.9556),
    "Denizli": (37.7765, 29.0864),
    "Diyarbakır": (37.9144, 40.2306),
    "Düzce": (40.8438, 31.1565),
    "Edirne": (41.6744, 26.5583),
    "Elazığ": (38.6810, 39.2264),
    "Erzincan": (39.7500, 39.5000),
    "Erzurum": (39.9000, 41.2700),
    "Eskişehir": (39.7767, 30.5206),
    "Gaziantep": (37.0662, 37.3833),
    "Giresun": (40.9128, 38.3895),
    "Gümüşhane": (40.4606, 39.4814),
    "Hakkari": (37.5744, 43.7408),
    "Hatay": (36.2000, 36.1667),
    "Iğdır": (39.9237, 44.0450),
    "Isparta": (37.7648, 30.5566),
    "İstanbul": (41.0082, 28.9784),
    "İzmir": (38.4237, 27.1428),
    "Kahramanmaraş": (37.5858, 36.9371),
    "Karabük": (41.2061, 32.6228),
    "Karaman": (37.1811, 33.2222),
    "Kars": (40.6013, 43.0975),
    "Kastamonu": (41.3766, 33.7765),
    "Kayseri": (38.7312, 35.4787),
    "Kırıkkale": (39.8453, 33.5063),
    "Kırklareli": (41.7333, 27.2167),
    "Kırşehir": (39.1425, 34.1709),
    "Kilis": (36.7184, 37.1147),
    "Kocaeli": (40.7654, 29.9408),
    "Konya": (37.8667, 32.4833),
    "Kütahya": (39.4167, 29.9833),
    "Malatya": (38.3552, 38.3095),
    "Manisa": (38.6191, 27.4289),
    "Mardin": (37.3131, 40.7436),
    "Mersin": (36.8000, 34.6333),
    "Muğla": (37.2153, 28.3636),
    "Muş": (38.7304, 41.4990),
    "Nevşehir": (38.6244, 34.7144),
    "Niğde": (37.9667, 34.6833),
    "Ordu": (40.9839, 37.8764),
    "Osmaniye": (37.0742, 36.2475),
    "Rize": (41.0201, 40.5234),
    "Sakarya": (40.7569, 30.3783),
    "Samsun": (41.2867, 36.3300),
    "Siirt": (37.9333, 41.9500),
    "Sinop": (42.0231, 35.1531),
    "Sivas": (39.7477, 37.0179),
    "Şanlıurfa": (37.1591, 38.7969),
    "Şırnak": (37.5228, 42.4594),
    "Tekirdağ": (40.9780, 27.5085),
    "Tokat": (40.3167, 36.5500),
    "Trabzon": (41.0015, 39.7178),
    "Tunceli": (39.1079, 39.5401),
    "Uşak": (38.6823, 29.4082),
    "Van": (38.4891, 43.3889),
    "Yalova": (40.6500, 29.2667),
    "Yozgat": (39.8181, 34.8147),
    "Zonguldak": (41.4564, 31.7987),
}

_TR_LOWER_MAP = str.maketrans({
    "I": "ı", "İ": "i", "Â": "a", "â": "a", "Î": "i", "î": "i", "Û": "u", "û": "u",
})

_TR_UPPER_FIRST_MAP = {
    "i": "İ", "ı": "I", "ç": "Ç", "ğ": "Ğ", "ö": "Ö", "ş": "Ş", "ü": "Ü",
}

_ASCII_FOLD_MAP = str.maketrans({
    "ç": "c", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u", "â": "a", "î": "i", "û": "u",
})


def _temiz_anahtar(metin: str) -> str:
    nfc = unicodedata.normalize("NFC", str(metin).strip())
    nfc = nfc.replace("\u0307", "")
    kucuk = nfc.translate(_TR_LOWER_MAP).lower()
    return " ".join(kucuk.split())


def _ascii_anahtar(metin: str) -> str:
    return _temiz_anahtar(metin).translate(_ASCII_FOLD_MAP)


def _il_esleme_tablosu_olustur() -> Tuple[Dict[str, str], Dict[str, str]]:
    tr_tablo: Dict[str, str] = {}
    ascii_tablo: Dict[str, str] = {}
    for il in IL_KOORDINATLARI:
        tr_tablo[_temiz_anahtar(il)] = il
        ascii_tablo[_ascii_anahtar(il)] = il

    alternatifler = {
        "hakkâri": "Hakkari",
        "hakkari": "Hakkari",
        "afyon": "Afyonkarahisar",
        "içel": "Mersin",
        "icel": "Mersin",
        "maraş": "Kahramanmaraş",
        "k.maraş": "Kahramanmaraş",
        "k.maras": "Kahramanmaraş",
        "urfa": "Şanlıurfa",
        "antep": "Gaziantep",
    }
    for takma, gercek in alternatifler.items():
        tr_tablo[_temiz_anahtar(takma)] = gercek
        ascii_tablo[_ascii_anahtar(takma)] = gercek

    return tr_tablo, ascii_tablo


_TR_IL_ESLEME, _ASCII_IL_ESLEME = _il_esleme_tablosu_olustur()


def turkce_baslik_formatla(metin: str) -> str:
    kelimeler = _temiz_anahtar(metin).split(" ")
    sonuc = []
    for kelime in kelimeler:
        if not kelime:
            continue
        ilk = _TR_UPPER_FIRST_MAP.get(kelime[0], kelime[0].upper())
        sonuc.append(ilk + kelime[1:])
    return " ".join(sonuc)


def il_adini_normalize_et(il_adi: Any) -> str:
    if il_adi is None or (isinstance(il_adi, float) and math.isnan(il_adi)):
        return ""
    tr_key = _temiz_anahtar(str(il_adi))
    if not tr_key:
        return ""
    if tr_key in _TR_IL_ESLEME:
        return _TR_IL_ESLEME[tr_key]
    ascii_key = _ascii_anahtar(str(il_adi))
    if ascii_key in _ASCII_IL_ESLEME:
        return _ASCII_IL_ESLEME[ascii_key]
    return turkce_baslik_formatla(str(il_adi))


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r_dunya = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    a = min(1.0, max(0.0, a))
    return 2.0 * r_dunya * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


# ==========================================
# VERİ OKUMA VE TEMİZLEME
# ==========================================
def veriyi_oku_ve_temizle(
    df: pd.DataFrame,
    koordinat_sozlugu: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError("Geçerli bir veri tablosu sağlanmalıdır.")

    eksik_sutunlar = [s for s in ("İl", "EV_Sayısı") if s not in df.columns]
    if eksik_sutunlar:
        raise ValueError(
            f"Veri dosyasında zorunlu sütunlar eksik: {', '.join(eksik_sutunlar)}. "
            "Sütun isimleri tam olarak 'İl' ve 'EV_Sayısı' olmalıdır."
        )

    koord_kaynak = koordinat_sozlugu if koordinat_sozlugu is not None else IL_KOORDINATLARI
    uyarilar: List[str] = []

    calisma = df.copy()
    calisma["İl"] = calisma["İl"].apply(il_adini_normalize_et)
    calisma["EV_Sayısı"] = pd.to_numeric(calisma["EV_Sayısı"], errors="coerce")

    bos_il_sayisi = int((calisma["İl"] == "").sum())
    if bos_il_sayisi > 0:
        uyarilar.append(f"İl adı boş olan {bos_il_sayisi} satır analiz dışı bırakıldı.")
        calisma = calisma[calisma["İl"] != ""]

    gecersiz_ev_mask = calisma["EV_Sayısı"].isna() | (calisma["EV_Sayısı"] < 0)
    gecersiz_ev_sayisi = int(gecersiz_ev_mask.sum())
    if gecersiz_ev_sayisi > 0:
        uyarilar.append(
            f"Geçersiz veya negatif 'EV_Sayısı' içeren {gecersiz_ev_sayisi} satır temizlendi."
        )
        calisma = calisma[~gecersiz_ev_mask]

    if calisma.empty:
        raise ValueError("Temizleme sonrasında analiz edilebilecek geçerli kayıt kalmadı.")

    ozel_koord_var = "Enlem" in calisma.columns and "Boylam" in calisma.columns
    if ozel_koord_var:
        calisma["Enlem"] = pd.to_numeric(calisma["Enlem"], errors="coerce")
        calisma["Boylam"] = pd.to_numeric(calisma["Boylam"], errors="coerce")

    if calisma["İl"].duplicated().any():
        if ozel_koord_var:
            calisma = calisma.groupby("İl", as_index=False).agg(
                {"EV_Sayısı": "sum", "Enlem": "first", "Boylam": "first"}
            )
        else:
            calisma = calisma.groupby("İl", as_index=False)["EV_Sayısı"].sum()
        uyarilar.append("Aynı il adına sahip tekrarlı satırlar toplanarak birleştirildi.")

    enlemler: List[Optional[float]] = []
    boylamlar: List[Optional[float]] = []
    eslesmeyenler: List[str] = []

    for _, row in calisma.iterrows():
        il = row["İl"]
        lat_val: Optional[float] = None
        lon_val: Optional[float] = None
        if ozel_koord_var and pd.notna(row["Enlem"]) and pd.notna(row["Boylam"]):
            lat_val = float(row["Enlem"])
            lon_val = float(row["Boylam"])
        elif il in koord_kaynak:
            lat_val, lon_val = float(koord_kaynak[il][0]), float(koord_kaynak[il][1])
        else:
            eslesmeyenler.append(il)
        enlemler.append(lat_val)
        boylamlar.append(lon_val)

    calisma["Enlem"] = enlemler
    calisma["Boylam"] = boylamlar

    if eslesmeyenler:
        uyarilar.append(
            f"Koordinatı tanımlı olmayan iller çıkarıldı: {', '.join(sorted(set(eslesmeyenler)))}"
        )
        calisma = calisma.dropna(subset=["Enlem", "Boylam"]).reset_index(drop=True)

    if calisma.empty:
        raise ValueError("Koordinatı eşleşen geçerli bir il bulunamadı.")

    if float(calisma["EV_Sayısı"].sum()) <= 0.0:
        raise ValueError("Toplam 'EV_Sayısı' sıfırdan büyük olmalıdır.")

    calisma = calisma[["İl", "EV_Sayısı", "Enlem", "Boylam"]].reset_index(drop=True)
    return calisma, uyarilar


# ==========================================
# 1. DİNAMİK PARETO ANALİZİ
# ==========================================
def dinamik_pareto_analizi(
    df: pd.DataFrame,
    esik: float = 80.0,
    koordinat_sozlugu: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Dict[str, Any]:
    if not (0.0 < float(esik) <= 100.0):
        raise ValueError("Pareto eşik değeri 0 ile 100 arasında olmalıdır.")

    temiz_df, uyarilar = veriyi_oku_ve_temizle(df, koordinat_sozlugu=koordinat_sozlugu)

    df_sorted = temiz_df.sort_values(
        by=["EV_Sayısı", "İl"], ascending=[False, True]
    ).reset_index(drop=True)

    toplam_ev = float(df_sorted["EV_Sayısı"].sum())
    if toplam_ev <= 0.0:
        raise ValueError("Pareto analizi için toplam EV sayısı sıfırdan büyük olmalıdır.")

    df_sorted["Kümülatif_Toplam"] = df_sorted["EV_Sayısı"].cumsum()
    df_sorted["Kümülatif_Yüzde"] = (df_sorted["Kümülatif_Toplam"] / toplam_ev) * 100.0

    farklar = np.abs(df_sorted["Kümülatif_Yüzde"].to_numpy(dtype=float) - float(esik))
    min_fark = float(np.min(farklar))

    esit_indeksler = np.where(np.isclose(farklar, min_fark, rtol=0.0, atol=1e-9))[0]
    en_iyi_idx = max(0, int(esit_indeksler[0]))

    pareto_df = df_sorted.iloc[: en_iyi_idx + 1].copy().reset_index(drop=True)

    return {
        "pareto_df": pareto_df,
        "tum_df": df_sorted,
        "secilen_il_sayisi": int(len(pareto_df)),
        "toplam_il_sayisi": int(len(df_sorted)),
        "esik": float(esik),
        "ulasilan_yuzde": float(pareto_df["Kümülatif_Yüzde"].iloc[-1]),
        "esige_mutlak_fark": float(farklar[en_iyi_idx]),
        "uyarilar": uyarilar,
    }


# ==========================================
# 2. DİNAMİK K-MEANS VE DİRSEK (ELBOW) YÖNTEMİ
# ==========================================
def _kneedle_optimum_k_bul(k_degerleri: Sequence[int], wcss: Sequence[float]) -> int:
    n_nokta = len(k_degerleri)
    if n_nokta == 0:
        raise ValueError("Dirsek analizi için en az bir k değeri gereklidir.")
    if n_nokta == 1:
        return int(k_degerleri[0])
    if n_nokta == 2:
        return int(k_degerleri[1]) if wcss[1] < wcss[0] - 1e-12 else int(k_degerleri[0])

    ks = np.asarray(k_degerleri, dtype=float)
    ys = np.asarray(wcss, dtype=float)

    k_aralik = float(ks[-1] - ks[0])
    y_min = float(np.min(ys))
    y_max = float(np.max(ys))
    y_aralik = y_max - y_min

    if k_aralik <= 1e-12 or y_aralik <= 1e-12:
        return int(k_degerleri[0])

    x_norm = (ks - ks[0]) / k_aralik
    y_norm = (ys - y_min) / y_aralik

    egim = y_norm[-1] - y_norm[0]
    payda = math.sqrt(1.0 + egim * egim)
    y_dogru = y_norm[0] + egim * x_norm
    dik_uzakliklar = (y_dogru - y_norm) / payda

    if float(np.max(dik_uzakliklar)) > 1e-12:
        en_iyi_idx = int(np.argmax(dik_uzakliklar))
    else:
        ara_uzakliklar = np.abs(dik_uzakliklar[1:-1])
        en_iyi_idx = int(np.argmax(ara_uzakliklar)) + 1

    return int(k_degerleri[en_iyi_idx])


def dinamik_kmeans_ve_dirsek(
    pareto_df: pd.DataFrame,
    random_state: int = 42,
    secili_k: Optional[int] = None,
    koordinat_sozlugu: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Dict[str, Any]:
    if pareto_df is None or pareto_df.empty:
        raise ValueError("K-Means kümeleme için Pareto çıktısı boş olamaz.")

    koord_kaynak = koordinat_sozlugu if koordinat_sozlugu is not None else IL_KOORDINATLARI
    sehirler: List[str] = []
    coords: List[Tuple[float, float]] = []

    ozel_koord_var = "Enlem" in pareto_df.columns and "Boylam" in pareto_df.columns

    for _, row in pareto_df.iterrows():
        il_adi = il_adini_normalize_et(row["İl"])
        if not il_adi:
            continue
        if ozel_koord_var and pd.notna(row["Enlem"]) and pd.notna(row["Boylam"]):
            lat, lon = float(row["Enlem"]), float(row["Boylam"])
        elif il_adi in koord_kaynak:
            lat, lon = float(koord_kaynak[il_adi][0]), float(koord_kaynak[il_adi][1])
        else:
            continue
        if il_adi not in sehirler:
            sehirler.append(il_adi)
            coords.append((lat, lon))

    n_il = len(sehirler)
    if n_il == 0:
        raise ValueError("K-Means kümeleme için koordinatı geçerli il bulunamadı.")

    X = np.asarray(coords, dtype=float)
    benzersiz_nokta = int(len(np.unique(X, axis=0)))

    if n_il == 1 or benzersiz_nokta <= 1:
        k_degerleri = [1]
        wcss = [0.0]
        optimum_k = 1
        k_kullanilan = 1
        etiketler = np.zeros(n_il, dtype=int)
        centroidler = np.array([X.mean(axis=0)], dtype=float)
    else:
        k_max = max(1, min(9, n_il - 1, benzersiz_nokta))
        k_degerleri = list(range(1, k_max + 1))
        wcss = []

        for k in k_degerleri:
            model_k = KMeans(
                n_clusters=k,
                init="k-means++",
                n_init=10,
                max_iter=300,
                random_state=random_state,
            )
            model_k.fit(X)
            wcss.append(float(model_k.inertia_))

        optimum_k = _kneedle_optimum_k_bul(k_degerleri, wcss)

        if secili_k is not None:
            k_kullanilan = max(1, min(int(secili_k), k_max))
        else:
            k_kullanilan = optimum_k

        kmeans_final = KMeans(
            n_clusters=k_kullanilan,
            init="k-means++",
            n_init=10,
            max_iter=300,
            random_state=random_state,
        )
        etiketler = kmeans_final.fit_predict(X)
        centroidler = kmeans_final.cluster_centers_

    ham_merkezler: List[Dict[str, Any]] = []
    for kume_id in range(k_kullanilan):
        uye_indeksler = np.where(etiketler == kume_id)[0]
        if len(uye_indeksler) == 0:
            continue
        centroid = centroidler[kume_id]

        en_yakin_idx = None
        en_kucuk_dist = float("inf")
        for idx in uye_indeksler:
            lat, lon = X[idx]
            dist = math.sqrt((centroid[0] - lat) ** 2 + (centroid[1] - lon) ** 2)
            if dist < en_kucuk_dist - 1e-12 or (
                abs(dist - en_kucuk_dist) <= 1e-12
                and (en_yakin_idx is None or sehirler[idx] < sehirler[en_yakin_idx])
            ):
                en_kucuk_dist = dist
                en_yakin_idx = int(idx)

        secilen_il = sehirler[en_yakin_idx]
        secilen_lat, secilen_lon = float(X[en_yakin_idx][0]), float(X[en_yakin_idx][1])
        uye_iller = sorted(sehirler[int(i)] for i in uye_indeksler)

        ham_merkezler.append(
            {
                "İl": secilen_il,
                "Lat": secilen_lat,
                "Lon": secilen_lon,
                "Centroid_Lat": float(centroid[0]),
                "Centroid_Lon": float(centroid[1]),
                "Atanan_İller": uye_iller,
                "Küme_Boyutu": len(uye_iller),
            }
        )

    ham_merkezler.sort(key=lambda d: (-d["Küme_Boyutu"], d["İl"]))
    aday_isleme_merkezleri: List[Dict[str, Any]] = []
    for sira, merkez in enumerate(ham_merkezler, start=1):
        merkez["Kod"] = f"İM-{sira}"
        aday_isleme_merkezleri.append(merkez)

    return {
        "n_il": n_il,
        "k_max": int(k_degerleri[-1]),
        "k_degerleri": k_degerleri,
        "wcss": wcss,
        "optimum_k": int(optimum_k),
        "kullanilan_k": int(k_kullanilan),
        "aday_isleme_merkezleri": aday_isleme_merkezleri,
    }


# ==========================================
# 3. DİNAMİK MİNİMAX / p-CENTER MODELİ (HAKIMI, 1964; 1965)
# ==========================================
def dinamik_minimax_p_center(
    isleme_merkezleri: Sequence[Dict[str, Any]],
    p: int = 2,
) -> Dict[str, Any]:
    if not isleme_merkezleri:
        raise ValueError("Minimax (p-Center) için en az 1 aday işleme merkezi gereklidir.")

    adaylar: List[Dict[str, Any]] = []
    gorulen: set = set()
    for m in isleme_merkezleri:
        il = il_adini_normalize_et(m["İl"])
        if il and il not in gorulen:
            gorulen.add(il)
            adaylar.append(
                {
                    "İl": il,
                    "Lat": float(m["Lat"]),
                    "Lon": float(m["Lon"]),
                    "Kod": m.get("Kod", f"İM-{len(adaylar) + 1}"),
                }
            )

    k = len(adaylar)
    if k == 0:
        raise ValueError("Geçerli aday işleme merkezi bulunamadı.")

    p_istenen = int(p)
    if p_istenen < 1:
        raise ValueError("Seçilecek tesis sayısı (p) en az 1 olmalıdır.")
    p_eff = min(p_istenen, k)

    iller = [a["İl"] for a in adaylar]
    coords = np.array([[a["Lat"], a["Lon"]] for a in adaylar], dtype=float)
    fark = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    dist_mat = np.sqrt(np.sum(fark ** 2, axis=-1))

    mesafe_df = pd.DataFrame(
        np.round(dist_mat, 4), index=iller, columns=iller
    )

    en_iyi_kombinasyon: Optional[Tuple[int, ...]] = None
    en_iyi_z = float("inf")
    en_iyi_toplam = float("inf")
    en_iyi_isim_anahtari: Optional[Tuple[str, ...]] = None

    for comb in combinations(range(k), p_eff):
        en_yakin_mesafeler = np.min(dist_mat[:, comb], axis=1)
        z_degeri = float(np.max(en_yakin_mesafeler))
        toplam_mesafe = float(np.sum(en_yakin_mesafeler))
        isim_anahtari = tuple(sorted(iller[v] for v in comb))

        if z_degeri < en_iyi_z - 1e-12:
            en_iyi_z = z_degeri
            en_iyi_toplam = toplam_mesafe
            en_iyi_isim_anahtari = isim_anahtari
            en_iyi_kombinasyon = comb
        elif abs(z_degeri - en_iyi_z) <= 1e-12:
            if toplam_mesafe < en_iyi_toplam - 1e-12 or (
                abs(toplam_mesafe - en_iyi_toplam) <= 1e-12
                and (en_iyi_isim_anahtari is None or isim_anahtari < en_iyi_isim_anahtari)
            ):
                en_iyi_z = min(en_iyi_z, z_degeri)
                en_iyi_toplam = toplam_mesafe
                en_iyi_isim_anahtari = isim_anahtari
                en_iyi_kombinasyon = comb

    if en_iyi_kombinasyon is None or len(en_iyi_kombinasyon) != p_eff:
        raise RuntimeError("Minimax (p-Center) için geçerli kombinasyon bulunamadı.")

    secilen_indeksler = list(en_iyi_kombinasyon)

    atamalar: List[Dict[str, Any]] = []
    gercek_max_oklid = 0.0
    gercek_max_km = 0.0
    for u in range(k):
        en_yakin_v = min(secilen_indeksler, key=lambda v: (dist_mat[u, v], iller[v]))
        mesafe_oklid = float(dist_mat[u, en_yakin_v])
        mesafe_km = haversine_km(
            adaylar[u]["Lat"], adaylar[u]["Lon"],
            adaylar[en_yakin_v]["Lat"], adaylar[en_yakin_v]["Lon"],
        )
        if mesafe_oklid > gercek_max_oklid:
            gercek_max_oklid = mesafe_oklid
        if mesafe_km > gercek_max_km:
            gercek_max_km = mesafe_km
        atamalar.append(
            {
                "İşleme Merkezi": iller[u],
                "Atanan Tesis": iller[en_yakin_v],
                "Mesafe (Öklid)": round(mesafe_oklid, 4),
                "Mesafe (km)": round(mesafe_km, 2),
            }
        )

    secilen_merkezler: List[Dict[str, Any]] = []
    for sira, v in enumerate(sorted(secilen_indeksler, key=lambda idx: iller[idx]), start=1):
        secilen_merkezler.append(
            {
                "İl": adaylar[v]["İl"],
                "Lat": adaylar[v]["Lat"],
                "Lon": adaylar[v]["Lon"],
                "Kod": f"MM-{sira:02d}",
                "GDM_Kod": f"GDM-{sira:02d}",
                "IOM_Kod": f"İÖM-{sira:02d}",
            }
        )

    return {
        "durum": "Optimal",
        "aday_sayisi_k": k,
        "p_istenen": p_istenen,
        "p_kullanilan": p_eff,
        "minimax_z": round(gercek_max_oklid, 4),
        "minimax_z_km": round(gercek_max_km, 4),
        "secilen_merkezler": secilen_merkezler,
        "atamalar": atamalar,
        "mesafe_matrisi": mesafe_df,
    }


# ==========================================
# UÇTAN UCA DİNAMİK ZİNCİR
# ==========================================
def tum_zinciri_calistir(
    df: pd.DataFrame,
    esik: float = 80.0,
    p: int = 2,
    random_state: int = 42,
    koordinat_sozlugu: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Dict[str, Any]:
    pareto_res = dinamik_pareto_analizi(
        df, esik=esik, koordinat_sozlugu=koordinat_sozlugu
    )
    kmeans_res = dinamik_kmeans_ve_dirsek(
        pareto_res["pareto_df"],
        random_state=random_state,
        koordinat_sozlugu=koordinat_sozlugu,
    )
    minimax_res = dinamik_minimax_p_center(
        kmeans_res["aday_isleme_merkezleri"],
        p=p,
    )
    return {
        "pareto": pareto_res,
        "kmeans": kmeans_res,
        "minimax": minimax_res,
    }


# ==========================================
# 4. TEZ UYUMLU 5 DÖNEMLİ, STOKLU VE KÂR MAKSİMİZASYONLU MILP MODELİ
# ==========================================
_MILP_CPU_TIME_DESTEKLI: bool = True
TEZ_DONEMLER: List[int] = [0, 1, 2, 3, 4]
TEZ_BATARYA_TIPLERI: List[str] = ["Binek", "Agir_Vasita"]
TEZ_HAMMADDELER: List[str] = [
    "Kobalt", "Lityum", "Nikel", "Bakir", "Aluminyum", "Manganez", "Grafit"
]
TEZ_PAZARLAR: List[str] = [
    "Pazar 1 (Konya-Karapınar)",
    "Pazar 2 (Bursa-Merkez)",
    "Pazar 3 (İstanbul-Tuzla)",
]
TEZ_PAZAR_KOORDINATLARI: List[Tuple[float, float]] = [
    (37.7167, 33.5500),  # Konya (Karapınar)
    (40.1828, 29.0667),  # Bursa (Merkez)
    (40.8167, 29.3000),  # İstanbul (Tuzla)
]
_TEZ_DONEM_DAGILIM_PAYI: List[float] = [0.009941, 0.022687, 0.123080, 0.282528, 0.561764]

# Yıllık enflasyon oranları: 1. yıl: %29.6, 2. yıl: %22, 3. yıl: %18, 4. yıl: %15, 5. yıl: %12
YILLIK_ENFLASYON_ORANLARI: List[float] = [0.296, 0.22, 0.18, 0.15, 0.12]


def enflasyon_carpanlari_hesapla(
    oranlar: Sequence[float] = YILLIK_ENFLASYON_ORANLARI,
    ilk_yil_baz: bool = False,
) -> List[float]:
    """
    5 dönemlik bileşik enflasyon çarpanlarını hesaplar.
    ilk_yil_baz=True: 1. yıldan itibaren %29.6 enflasyon uygulanır:
      Yıl 1: 1.2960, Yıl 2: 1.5811, Yıl 3: 1.8657, Yıl 4: 2.1456, Yıl 5: 2.4031
    """
    carpanlar: List[float] = []
    birikimli = 1.0
    for idx, r in enumerate(oranlar):
        if idx == 0 and ilk_yil_baz:
            birikimli = 1.0
        else:
            birikimli *= (1.0 + float(r))
        carpanlar.append(round(birikimli, 6))
    return carpanlar


# Modül 2 arayüz varsayılanları (güncel literatür kapasite, inşa ve birim maliyet referansları)
_UI_VARSAYILAN_REFERANS: Dict[str, float] = {
    "cap_j": 500000.0,              # Wang vd. (2023) — JEM, Tablo 5: 500.000 adet/yıl
    "cap_k": 1080000.0,             # Wang vd. (2023) — JEM, Tablo 5: 1.080.000 adet/yıl
    "cap_l": 525.0,                 # Yin vd. (2025): 525 ton/yıl (model içinde 525.000 kg)
    "cap_m": 1000.0,                # Wang vd. (2024): 1.000 ton/yıl (model içinde 1.000.000 kg)
    "fj": 50000.0,                  # Toplama İnşa ($) - 1. yıl baz
    "fk": 80000.0,                  # İşleme İnşa ($) - 1. yıl baz
    "fl": 130000.0,                 # İkinci Ömür İnşa ($) - 1. yıl baz
    "fm": 90000.0,                  # Geri Dönüşüm İnşa ($) - 1. yıl baz
    "cj_toplama": 8.30,             # Toplama birim işlem maliyeti (CJ): 8.30 $/hücre (Wang vd., 2020)
    "c1_binek": 350.0,              # İşleme birim işlem maliyeti (CK - Binek): 350.0 $/batarya (Wang vd., 2020)
    "c1_agir": 3200.0,              # İşleme birim işlem maliyeti (CK - Ağır): 3200.0 $/batarya (Wang vd., 2020)
    "cl1_yeniden_kullanim": 62.30,  # Farklı amaçlarla yeniden kullanım (CL1): 62.30 $/hücre (Han vd., 2025)
    "cl2_yeniden_imalat": 20.50,    # Yeniden imalat (CL2): 20.50 $/hücre (Wang vd., 2020)
    "cl3_dogrudan": 0.20,           # Doğrudan yeniden kullanım (CL3): 0.20 $/hücre (Li vd., 2018)
    "rec_binek": 5.085,             # Geri dönüşüm birim işlem maliyeti (REC - Binek): 5.085 $/kg (Han vd., 2025)
    "rec_agir": 450.0,              # Geri dönüşüm birim işlem maliyeti (REC - Ağır): 450.0 $/kg (Han vd., 2025)
    "c3_tasima": 8.0,               # Birim taşıma maliyeti - Batarya (CT1): 8.0 $/km (Wang vd., 2020)
    "c4_tasima": 0.08,              # Birim taşıma maliyeti - Hücre (CT2): 0.08 $/km (Wang vd., 2020)
    "c5_bertaraf": 5.0,
    "rev_kobalt": 50.0,
    "rev_lityum": 1.5,
    "rev_nikel": 12.0,
}


def _tez_varsayilan_parametreler() -> Dict[str, Any]:
    """
    5 dönemli tez parametreleri.
    Baz maliyet ve gelir kalemleri 1. yıldan itibaren [0.296, 0.22, 0.18, 0.15, 0.12]
    enflasyon serisinin kümülatif çarpanlarıyla 1..5. yıllara yansıtılır.
    """
    enf = enflasyon_carpanlari_hesapla(YILLIK_ENFLASYON_ORANLARI, ilk_yil_baz=True)

    def _seri(baz_deger: float) -> List[float]:
        return [round(baz_deger * c, 4) for c in enf]

    return {
        "T": list(TEZ_DONEMLER),
        "B": list(TEZ_BATARYA_TIPLERI),
        "N": list(TEZ_HAMMADDELER),
        "S": [0, 1, 2],
        "pazar_adlari": list(TEZ_PAZARLAR),
        "enflasyon_oranlari": list(YILLIK_ENFLASYON_ORANLARI),
        "enflasyon_carpanlari": list(enf),
        "H": [96.0, 1008.0],
        "G": [3.5, 0.0395],
        "R1": [0.62, 0.62],
        "R2": [0.15, 0.15],
        "R3": [0.23, 0.23],
        "R21": [0.2047, 0.2047],
        "R22": [0.7019, 0.7019],
        "R23": [0.0934, 0.0934],
        "CR": [0.16, 0.15, 0.10, 0.07, 0.07, 0.05, 0.04],
        "RR": [0.945, 0.955, 0.98, 0.965, 0.98, 0.99, 0.9845],
        "Gama": [[0.4, 0.4, 0.4, 0.4, 0.4], [0.4, 0.4, 0.4, 0.4, 0.4]],
        # Sabit tesis maliyetleri (baz: 50.000, 80.000, 130.000, 90.000 -> 1. yıldan itibaren enflasyonlu)
        "f_t": _seri(50000.0),
        "fk_t": _seri(80000.0),
        "fl_t": _seri(130000.0),
        "fm_t": _seri(90000.0),
        # Kapasiteler (Wang vd. 2023, Yin vd. 2025, Wang vd. 2024; ağırlık birimi kg)
        "Cap_j_base": [500000.0, 500000.0],
        "Cap_k_base": [1080000.0, 1080000.0],
        "Cap_l_base": 525000.0,
        "Cap_m_base": [1000000.0, 1000000.0],
        # Birim işlem ve taşıma maliyetleri (1. yıldan itibaren bileşik enflasyonlu)
        "CJ": [_seri(8.30), _seri(8.30)],
        "CK": [_seri(350.0), _seri(3200.0)],
        "CL1": [_seri(62.30), _seri(62.30)],
        "CL2": [_seri(20.50), _seri(20.50)],
        "CL3": [_seri(0.20), _seri(0.20)],
        "REC": [_seri(5.085), _seri(450.0)],
        "CT1": [_seri(8.0), _seri(8.0)],
        "CT2": [_seri(0.08), _seri(0.08)],
        "CS1": [_seri(600.0), _seri(600.0)],
        "CS2": [_seri(6.25), _seri(0.60)],
        "CB": [_seri(2.50), _seri(0.25)],
        # Gelir parametreleri (enflasyona paralel reel değer koruyacak şekilde güncellenir)
        "REV": [
            _seri(40.0),
            _seri(15.0),
            _seri(19.0),
            _seri(17.5),
            _seri(3.1),
            _seri(3.0),
            _seri(1.3),
        ],
        "P": [
            [
                _seri(62.50),
                _seri(5.9523809524),
            ]
            for _ in range(3)
        ],
        "I1_0_base": [0.0, 0.0],
        "I2_0_base": [0.0, 0.0],
        "I3_0_base": [0.0, 0.0],
        "I4_0_base": [0.0, 0.0],
        "DE_excel": {},
        "ev_baz_sayfa1": {},
        "mesafe_ij": {},
        "mesafe_jk": {},
        "mesafe_kl": {},
        "mesafe_km": {},
        "mesafe_ls": {},
        "kaynak_excel_okundu": False,
    }


def _excel_matris_oku(xl: pd.ExcelFile, sayfa: str, satir: int, sutun: int) -> Optional[np.ndarray]:
    if sayfa not in xl.sheet_names:
        return None
    try:
        df_s = pd.read_excel(xl, sheet_name=sayfa, header=None)
        mat = df_s.iloc[:satir, :sutun].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        if mat.shape == (satir, sutun) and np.all(np.isfinite(mat)):
            return mat
    except Exception:
        return None
    return None


def _excel_mesafe_sozlugu_oku(xl: pd.ExcelFile, sayfa: str) -> Dict[Tuple[str, str], float]:
    sonuc: Dict[Tuple[str, str], float] = {}
    if sayfa not in xl.sheet_names:
        return sonuc
    try:
        df_m = pd.read_excel(xl, sheet_name=sayfa)
        if df_m.empty or df_m.shape[1] < 2:
            return sonuc
        satir_kol = df_m.columns[0]
        hedef_kollar = [c for c in df_m.columns[1:] if not str(c).startswith("Unnamed")]
        for _, row in df_m.iterrows():
            kaynak = il_adini_normalize_et(row[satir_kol])
            if not kaynak:
                continue
            for col in hedef_kollar:
                hedef = il_adini_normalize_et(col)
                val = pd.to_numeric(row[col], errors="coerce")
                if hedef and pd.notna(val) and float(val) >= 0.0:
                    sonuc[(kaynak, hedef)] = float(val)
    except Exception:
        return {}
    return sonuc


def _excel_pazar_mesafe_oku(xl: pd.ExcelFile, sayfa: str = "mesafe dist_ls") -> Dict[Tuple[str, int], float]:
    sonuc: Dict[Tuple[str, int], float] = {}
    if sayfa not in xl.sheet_names:
        return sonuc
    try:
        df_m = pd.read_excel(xl, sheet_name=sayfa)
        if df_m.empty or df_m.shape[1] < 4:
            return sonuc
        satir_kol = df_m.columns[0]
        pazar_kollar = list(df_m.columns[1:4])
        for _, row in df_m.iterrows():
            kaynak = il_adini_normalize_et(row[satir_kol])
            if not kaynak:
                continue
            for s_idx, col in enumerate(pazar_kollar):
                val = pd.to_numeric(row[col], errors="coerce")
                if pd.notna(val) and float(val) >= 0.0:
                    sonuc[(kaynak, s_idx)] = float(val)
    except Exception:
        return {}
    return sonuc


def tez_milp_parametrelerini_yukle(
    excel_yolu: Optional[str] = None,
) -> Dict[str, Any]:
    """
    `seminerveriler_son.xlsx` dosyasındaki talep (DE), mesafe ve oran parametrelerini okur;
    sabit tesis maliyetleri, kapasiteler ve 1. yıldan itibaren enflasyonlu 5 dönem serilerini
    güncel model parametreleriyle uyumlu tutar.
    """
    veri = _tez_varsayilan_parametreler()
    enf = veri["enflasyon_carpanlari"]

    aday_yollar: List[Path] = []
    if excel_yolu:
        aday_yollar.append(Path(excel_yolu))
    else:
        aday_yollar.append(Path("seminerveriler_son.xlsx"))
        aday_yollar.append(Path(__file__).resolve().parent / "seminerveriler_son.xlsx")

    secilen_yol = next((p for p in aday_yollar if p.is_file()), None)
    if secilen_yol is None:
        return veri

    try:
        xl = pd.ExcelFile(secilen_yol)
    except Exception:
        return veri

    veri["kaynak_excel_okundu"] = True

    for anahtar, sayfa, r, c in [
        ("H", "H", 2, 1),
        ("G", "G", 2, 1),
        ("R1", "R1", 2, 1),
        ("R2", "R2", 2, 1),
        ("R3", "R3", 2, 1),
        ("R21", "R21", 2, 1),
        ("R22", "R22", 2, 1),
        ("R23", "R23", 2, 1),
        ("CR", "CR", 7, 1),
        ("RR", "RR", 7, 1),
    ]:
        mat = _excel_matris_oku(xl, sayfa, r, c)
        if mat is not None:
            veri[anahtar] = [float(x) for x in mat[:, 0]]

    # Birim işlem ve taşıma maliyetleri (CJ, CK, CL1..CL3, REC, CT1, CT2) güncel literatür
    # baz değerleri + 1. yıldan bileşik enflasyonla _tez_varsayilan_parametreler()'den gelir;
    # stok ve bertaraf maliyetleri (CS1, CS2, CB) Excel'den okunup enflasyonla güncellenir.
    for anahtar, sayfa in [
        ("CS1", "CS1"),
        ("CS2", "CS2"),
        ("CB", "CB"),
    ]:
        mat = _excel_matris_oku(xl, sayfa, 2, 5)
        if mat is not None:
            veri[anahtar] = [
                [round(float(mat[b, 0]) * enf[t], 4) for t in TEZ_DONEMLER]
                for b in range(2)
            ]

    rev_mat = _excel_matris_oku(xl, "REV", 7, 5)
    if rev_mat is not None:
        veri["REV"] = [
            [round(float(rev_mat[n, 0]) * enf[t], 4) for t in TEZ_DONEMLER]
            for n in range(7)
        ]

    for anahtar, sayfa in [
        ("I1_0_base", "I1_0"),
        ("I2_0_base", "I2_0"),
        ("I3_0_base", "I3_0"),
        ("I4_0_base", "I4_0"),
    ]:
        mat = _excel_matris_oku(xl, sayfa, 1, 2)
        if mat is not None:
            veri[anahtar] = [float(mat[0, 0]), float(mat[0, 1])]

    p_mat = _excel_matris_oku(xl, "P_Guncel", 6, 5)
    if p_mat is not None:
        veri["P"] = [
            [
                [round(float(p_mat[2 * s, 0]) * enf[t], 4) for t in TEZ_DONEMLER],
                [round(float(p_mat[2 * s + 1, 0]) * enf[t], 4) for t in TEZ_DONEMLER],
            ]
            for s in range(3)
        ]

    if "DE" in xl.sheet_names and "Koordinatlar" in xl.sheet_names:
        try:
            df_koord = pd.read_excel(xl, sheet_name="Koordinatlar")
            df_de = pd.read_excel(xl, sheet_name="DE")
            il_kol = "Il_Adi" if "Il_Adi" in df_koord.columns else df_koord.columns[1]
            plaka_illeri = [il_adini_normalize_et(x) for x in df_koord[il_kol].tolist()]
            de_mat = df_de.iloc[:, :5].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
            if len(plaka_illeri) * 2 <= de_mat.shape[0]:
                de_sozluk: Dict[Tuple[str, int, int], float] = {}
                for idx, il in enumerate(plaka_illeri):
                    if not il:
                        continue
                    for t in TEZ_DONEMLER:
                        de_sozluk[(il, 0, t)] = max(0.0, float(de_mat[2 * idx, t]))
                        de_sozluk[(il, 1, t)] = max(0.0, float(de_mat[2 * idx + 1, t]))
                veri["DE_excel"] = de_sozluk
        except Exception:
            pass

    if "Sayfa1" in xl.sheet_names:
        try:
            df_s1 = pd.read_excel(xl, sheet_name="Sayfa1")
            if "Şehir (İl)" in df_s1.columns and "İldeki Elektrikli Araç Sayısı" in df_s1.columns:
                baz_ev: Dict[str, float] = {}
                for _, row in df_s1.iterrows():
                    il = il_adini_normalize_et(row["Şehir (İl)"])
                    val = pd.to_numeric(row["İldeki Elektrikli Araç Sayısı"], errors="coerce")
                    if il and pd.notna(val) and float(val) >= 0.0:
                        baz_ev[il] = float(val)
                veri["ev_baz_sayfa1"] = baz_ev
        except Exception:
            pass

    veri["mesafe_ij"] = _excel_mesafe_sozlugu_oku(xl, "mesafe dist_ij")
    veri["mesafe_jk"] = _excel_mesafe_sozlugu_oku(xl, "mesafe dist_jk")
    veri["mesafe_kl"] = _excel_mesafe_sozlugu_oku(xl, "mesafe dist_kl")
    veri["mesafe_km"] = _excel_mesafe_sozlugu_oku(xl, "mesafe dist_km")
    veri["mesafe_ls"] = _excel_pazar_mesafe_oku(xl, "mesafe dist_ls")

    return veri


def _mesafe_getir(
    il1: str,
    il2: str,
    excel_sozluk: Dict[Tuple[str, str], float],
) -> float:
    if il1 == il2:
        return 0.0
    if (il1, il2) in excel_sozluk:
        return float(excel_sozluk[(il1, il2)])
    if (il2, il1) in excel_sozluk:
        return float(excel_sozluk[(il2, il1)])
    if il1 in IL_KOORDINATLARI and il2 in IL_KOORDINATLARI:
        return haversine_km(*IL_KOORDINATLARI[il1], *IL_KOORDINATLARI[il2])
    return 0.0


def _pazar_mesafe_getir(
    il: str,
    s_idx: int,
    excel_ls: Dict[Tuple[str, int], float],
) -> float:
    if (il, s_idx) in excel_ls:
        return float(excel_ls[(il, s_idx)])
    if il in IL_KOORDINATLARI and 0 <= s_idx < len(TEZ_PAZAR_KOORDINATLARI):
        return haversine_km(*IL_KOORDINATLARI[il], *TEZ_PAZAR_KOORDINATLARI[s_idx])
    return 0.0


class _LineerModelKurucu:
    def __init__(self) -> None:
        self.adlar: List[str] = []
        self.lb: List[float] = []
        self.ub: List[float] = []
        self.binary: List[bool] = []
        self.integer: List[bool] = []
        self.obj: List[float] = []
        self._satir_idx: List[int] = []
        self._sutun_idx: List[int] = []
        self._degerler: List[float] = []
        self._kisit_lb: List[float] = []
        self._kisit_ub: List[float] = []
        self._kisit_sayisi: int = 0

    def degisken_ekle(
        self,
        ad: str,
        lb: float = 0.0,
        ub: float = float("inf"),
        binary: bool = False,
        integer: bool = False,
        obj: float = 0.0,
    ) -> int:
        idx = len(self.adlar)
        self.adlar.append(ad)
        self.lb.append(0.0 if binary else float(lb))
        self.ub.append(1.0 if binary else float(ub))
        self.binary.append(bool(binary))
        self.integer.append(bool(integer or binary))
        self.obj.append(float(obj))
        return idx

    def kisit_ekle(
        self,
        terimler: Sequence[Tuple[int, float]],
        lb: float = float("-inf"),
        ub: float = float("inf"),
    ) -> None:
        birlesik: Dict[int, float] = {}
        for col, katsayi in terimler:
            k_val = float(katsayi)
            if abs(k_val) > 1e-15:
                birlesik[col] = birlesik.get(col, 0.0) + k_val
        r = self._kisit_sayisi
        for col, katsayi in birlesik.items():
            if abs(katsayi) > 1e-15:
                self._satir_idx.append(r)
                self._sutun_idx.append(col)
                self._degerler.append(katsayi)
        self._kisit_lb.append(float(lb))
        self._kisit_ub.append(float(ub))
        self._kisit_sayisi += 1

    @staticmethod
    def _cbc_log_cozumle(log_metni: str) -> Dict[str, Any]:
        bilgi: Dict[str, Any] = {
            "sure_doldu": False,
            "incumbent_var": False,
            "optimality_gap_yuzde": None,
        }
        if not log_metni:
            return bilgi

        alt = log_metni.lower()
        if "stopped on time limit" in alt or "maximum seconds" in alt:
            bilgi["sure_doldu"] = True

        no_feas = "no feasible solution" in alt or "infeasible" in alt
        if not no_feas and ("objective value:" in alt or "integer solution of" in alt):
            bilgi["incumbent_var"] = True

        obj_m = re.search(
            r"Objective value:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
            log_metni,
            flags=re.IGNORECASE,
        )
        bound_m = re.search(
            r"(?:Lower bound|Upper bound|Best possible):\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
            log_metni,
            flags=re.IGNORECASE,
        )
        gap_m = re.search(
            r"Gap:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
            log_metni,
            flags=re.IGNORECASE,
        )

        if obj_m and bound_m:
            try:
                primal_f = float(obj_m.group(1))
                bound_f = float(bound_m.group(1))
                if math.isfinite(primal_f) and math.isfinite(bound_f):
                    denom = max(1e-10, abs(primal_f))
                    bilgi["optimality_gap_yuzde"] = round(
                        max(0.0, abs(bound_f - primal_f) / denom) * 100.0, 4
                    )
            except (TypeError, ValueError):
                pass
        elif gap_m and obj_m:
            try:
                abs_gap = abs(float(gap_m.group(1)))
                primal_f = abs(float(obj_m.group(1)))
                if math.isfinite(abs_gap) and math.isfinite(primal_f):
                    bilgi["optimality_gap_yuzde"] = round(
                        max(0.0, abs_gap / max(1e-10, primal_f)) * 100.0, 4
                    )
            except (TypeError, ValueError):
                pass

        return bilgi

    def coz_scipy(
        self,
        time_limit: float = 60.0,
        mip_rel_gap: float = 1e-4,
    ) -> Dict[str, Any]:
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import csc_matrix

        eff_limit = max(1.0, float(time_limit))
        n_var = len(self.adlar)
        n_con = self._kisit_sayisi

        c = -np.asarray(self.obj, dtype=float)
        integrality = np.asarray([1 if i else 0 for i in self.integer], dtype=int)
        bounds = Bounds(
            lb=np.asarray(self.lb, dtype=float),
            ub=np.asarray(self.ub, dtype=float),
        )
        A = csc_matrix(
            (
                np.asarray(self._degerler, dtype=float),
                (np.asarray(self._satir_idx, dtype=int), np.asarray(self._sutun_idx, dtype=int)),
            ),
            shape=(n_con, n_var),
        )
        constraints = LinearConstraint(
            A,
            lb=np.asarray(self._kisit_lb, dtype=float),
            ub=np.asarray(self._kisit_ub, dtype=float),
        )

        baslangic = time.perf_counter()
        res = milp(
            c=c,
            integrality=integrality,
            bounds=bounds,
            constraints=constraints,
            options={"time_limit": eff_limit, "mip_rel_gap": float(mip_rel_gap)},
        )
        cpu_suresi = round(max(0.0, float(time.perf_counter() - baslangic)), 4)

        gap_yuzde: Optional[float] = None
        raw_gap = getattr(res, "mip_gap", None)
        if raw_gap is not None:
            try:
                raw_gap_f = float(raw_gap)
                if math.isfinite(raw_gap_f) and raw_gap_f >= 0.0:
                    gap_yuzde = round(raw_gap_f * 100.0, 4)
            except (TypeError, ValueError):
                gap_yuzde = None

        if gap_yuzde is None and getattr(res, "fun", None) is not None:
            dual_bound = getattr(res, "mip_dual_bound", None)
            if dual_bound is not None:
                try:
                    primal_f = float(res.fun)
                    dual_f = float(dual_bound)
                    if math.isfinite(primal_f) and math.isfinite(dual_f):
                        denom = max(1e-10, abs(primal_f))
                        gap_yuzde = round(
                            max(0.0, abs(dual_f - primal_f) / denom) * 100.0, 4
                        )
                except (TypeError, ValueError):
                    gap_yuzde = None

        x_arr: Optional[np.ndarray] = None
        if res.x is not None:
            try:
                aday_x = np.asarray(res.x, dtype=float)
                if aday_x.shape == (n_var,) and np.all(np.isfinite(aday_x)):
                    x_arr = aday_x
            except Exception:
                x_arr = None

        if res.status == 0 and x_arr is not None:
            amac_val = float(-res.fun) if getattr(res, "fun", None) is not None else float(np.dot(self.obj, x_arr))
            return {
                "durum": "Optimal",
                "uygun_cozum_bulundu": True,
                "sure_doldu": False,
                "x_vec": x_arr,
                "amac_degeri": amac_val,
                "optimality_gap_yuzde": 0.0 if gap_yuzde is None else gap_yuzde,
                "cpu_suresi_sn": cpu_suresi,
                "uyari_mesaji": None,
            }

        if res.status == 1:
            if x_arr is not None:
                amac_val = float(-res.fun) if getattr(res, "fun", None) is not None else float(np.dot(self.obj, x_arr))
                return {
                    "durum": "Süre Limiti (Uygun Çözüm)",
                    "uygun_cozum_bulundu": True,
                    "sure_doldu": True,
                    "x_vec": x_arr,
                    "amac_degeri": amac_val,
                    "optimality_gap_yuzde": gap_yuzde,
                    "cpu_suresi_sn": cpu_suresi,
                    "uyari_mesaji": (
                        f"Maksimum CPU süresi ({eff_limit:.0f} sn) doldu. "
                        "O ana kadar bulunan en iyi uygun (incumbent) çözüm gösterilmektedir."
                    ),
                }
            return {
                "durum": "Süre Limiti (Uygun Çözüm Bulunamadı)",
                "uygun_cozum_bulundu": False,
                "sure_doldu": True,
                "x_vec": None,
                "amac_degeri": 0.0,
                "optimality_gap_yuzde": None,
                "cpu_suresi_sn": cpu_suresi,
                "uyari_mesaji": (
                    f"Maksimum CPU süresi ({eff_limit:.0f} sn) doldu ancak bu süre içinde uygun (feasible) "
                    "bir çözüm bulunamadı. Lütfen Max CPU Time değerini artırıp tekrar deneyin."
                ),
            }

        if res.status == 2:
            return {
                "durum": "Infeasible",
                "uygun_cozum_bulundu": False,
                "sure_doldu": False,
                "x_vec": None,
                "amac_degeri": 0.0,
                "optimality_gap_yuzde": None,
                "cpu_suresi_sn": cpu_suresi,
                "uyari_mesaji": "Verilen kısıtlar ve kapasiteler altında uygun (feasible) çözüm bulunamadı (Infeasible).",
            }

        if res.status == 3:
            return {
                "durum": "Unbounded",
                "uygun_cozum_bulundu": False,
                "sure_doldu": False,
                "x_vec": None,
                "amac_degeri": 0.0,
                "optimality_gap_yuzde": None,
                "cpu_suresi_sn": cpu_suresi,
                "uyari_mesaji": "Model amaç fonksiyonu sınırsız (Unbounded).",
            }

        return {
            "durum": f"Çözüm Bulunamadı ({res.message})",
            "uygun_cozum_bulundu": False,
            "sure_doldu": False,
            "x_vec": None,
            "amac_degeri": 0.0,
            "optimality_gap_yuzde": None,
            "cpu_suresi_sn": cpu_suresi,
            "uyari_mesaji": f"Çözücü uygun bir çözüm üretemedi: {res.message}",
        }

    def coz_gurobi(
        self,
        time_limit: float = 60.0,
        mip_rel_gap: float = 1e-4,
    ) -> Dict[str, Any]:
        import gurobipy as gp
        from gurobipy import GRB

        eff_limit = max(1.0, float(time_limit))
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)

        wls_id = os.environ.get("GRB_WLSACCESSID")
        wls_secret = os.environ.get("GRB_WLSSECRET")
        lic_id = os.environ.get("GRB_LICENSEID")

        if not (wls_id and wls_secret and lic_id):
            try:
                import streamlit as st
                wls_id = wls_id or st.secrets.get("GRB_WLSACCESSID")
                wls_secret = wls_secret or st.secrets.get("GRB_WLSSECRET")
                lic_id = lic_id or st.secrets.get("GRB_LICENSEID")
            except Exception:
                pass

        if wls_id and wls_secret and lic_id:
            env.setParam("WLSAccessID", str(wls_id).strip())
            env.setParam("WLSSecret", str(wls_secret).strip())
            env.setParam("LicenseID", int(str(lic_id).strip()))

        env.start()

        model = None
        try:
            model = gp.Model("EV_5_Donem_MILP", env=env)
            model.Params.TimeLimit = eff_limit
            model.Params.MIPGap = float(mip_rel_gap)
            model.ModelSense = GRB.MAXIMIZE

            n_var = len(self.adlar)
            gp_vars = []
            for idx in range(n_var):
                lb_raw = self.lb[idx]
                ub_raw = self.ub[idx]
                lb_v = -GRB.INFINITY if (math.isinf(lb_raw) and lb_raw < 0) else (
                    GRB.INFINITY if math.isinf(lb_raw) else float(lb_raw)
                )
                ub_v = GRB.INFINITY if (math.isinf(ub_raw) and ub_raw > 0) else (
                    -GRB.INFINITY if math.isinf(ub_raw) else float(ub_raw)
                )
                if self.binary[idx]:
                    vtype = GRB.BINARY
                elif self.integer[idx]:
                    vtype = GRB.INTEGER
                else:
                    vtype = GRB.CONTINUOUS
                gp_vars.append(
                    model.addVar(
                        lb=lb_v,
                        ub=ub_v,
                        obj=float(self.obj[idx]),
                        vtype=vtype,
                        name=self.adlar[idx],
                    )
                )

            satirlar: Dict[int, List[Tuple[int, float]]] = {}
            for r, c, val in zip(self._satir_idx, self._sutun_idx, self._degerler):
                satirlar.setdefault(r, []).append((c, val))

            for r in range(self._kisit_sayisi):
                terimler_r = satirlar.get(r, [])
                expr = gp.LinExpr(
                    [float(val) for _, val in terimler_r],
                    [gp_vars[c] for c, _ in terimler_r],
                )
                lb_r = self._kisit_lb[r]
                ub_r = self._kisit_ub[r]
                if not math.isinf(lb_r) and not math.isinf(ub_r) and abs(lb_r - ub_r) <= 1e-12:
                    model.addLConstr(expr, GRB.EQUAL, float(lb_r), name=f"C_eq_{r}")
                else:
                    if not math.isinf(lb_r):
                        model.addLConstr(expr, GRB.GREATER_EQUAL, float(lb_r), name=f"C_ge_{r}")
                    if not math.isinf(ub_r):
                        model.addLConstr(expr, GRB.LESS_EQUAL, float(ub_r), name=f"C_le_{r}")

            baslangic = time.perf_counter()
            model.optimize()
            cpu_suresi = round(max(0.0, float(time.perf_counter() - baslangic)), 4)

            status = model.Status
            sol_count = int(getattr(model, "SolCount", 0))
            gap_yuzde: Optional[float] = None
            if sol_count > 0:
                try:
                    raw_gap = float(model.MIPGap)
                    if math.isfinite(raw_gap) and raw_gap < 1e20:
                        gap_yuzde = round(raw_gap * 100.0, 4)
                except Exception:
                    gap_yuzde = None

            if status == GRB.OPTIMAL:
                x_arr = np.array([float(v.X) for v in gp_vars], dtype=float)
                return {
                    "durum": "Optimal",
                    "uygun_cozum_bulundu": True,
                    "sure_doldu": False,
                    "x_vec": x_arr,
                    "amac_degeri": float(model.ObjVal),
                    "optimality_gap_yuzde": 0.0 if gap_yuzde is None else gap_yuzde,
                    "cpu_suresi_sn": cpu_suresi,
                    "uyari_mesaji": None,
                }

            if status == GRB.TIME_LIMIT:
                if sol_count > 0:
                    x_arr = np.array([float(v.X) for v in gp_vars], dtype=float)
                    return {
                        "durum": "Süre Limiti (Uygun Çözüm)",
                        "uygun_cozum_bulundu": True,
                        "sure_doldu": True,
                        "x_vec": x_arr,
                        "amac_degeri": float(model.ObjVal),
                        "optimality_gap_yuzde": gap_yuzde,
                        "cpu_suresi_sn": cpu_suresi,
                        "uyari_mesaji": (
                            f"Maksimum CPU süresi ({eff_limit:.0f} sn) doldu. "
                            "O ana kadar bulunan en iyi uygun (incumbent) çözüm gösterilmektedir."
                        ),
                    }
                return {
                    "durum": "Süre Limiti (Uygun Çözüm Bulunamadı)",
                    "uygun_cozum_bulundu": False,
                    "sure_doldu": True,
                    "x_vec": None,
                    "amac_degeri": 0.0,
                    "optimality_gap_yuzde": None,
                    "cpu_suresi_sn": cpu_suresi,
                    "uyari_mesaji": (
                        f"Maksimum CPU süresi ({eff_limit:.0f} sn) doldu ancak bu süre içinde uygun (feasible) "
                        "bir çözüm bulunamadı. Lütfen Max CPU Time değerini artırıp tekrar deneyin."
                    ),
                }

            if status == GRB.INFEASIBLE:
                return {
                    "durum": "Infeasible",
                    "uygun_cozum_bulundu": False,
                    "sure_doldu": False,
                    "x_vec": None,
                    "amac_degeri": 0.0,
                    "optimality_gap_yuzde": None,
                    "cpu_suresi_sn": cpu_suresi,
                    "uyari_mesaji": "Verilen kısıtlar ve kapasiteler altında uygun (feasible) çözüm bulunamadı (Infeasible).",
                }

            if status == GRB.UNBOUNDED:
                return {
                    "durum": "Unbounded",
                    "uygun_cozum_bulundu": False,
                    "sure_doldu": False,
                    "x_vec": None,
                    "amac_degeri": 0.0,
                    "optimality_gap_yuzde": None,
                    "cpu_suresi_sn": cpu_suresi,
                    "uyari_mesaji": "Model amaç fonksiyonu sınırsız (Unbounded).",
                }

            return {
                "durum": f"Çözüm Bulunamadı (Gurobi Status={status})",
                "uygun_cozum_bulundu": False,
                "sure_doldu": False,
                "x_vec": None,
                "amac_degeri": 0.0,
                "optimality_gap_yuzde": None,
                "cpu_suresi_sn": cpu_suresi,
                "uyari_mesaji": f"Gurobi çözücüsü uygun bir çözüm üretemedi (Status={status}).",
            }
        finally:
            if model is not None:
                try:
                    model.dispose()
                except Exception:
                    pass
            try:
                env.dispose()
            except Exception:
                pass

    def coz_pulp(self, time_limit: float = 60.0) -> Dict[str, Any]:
        import pulp

        eff_limit = max(1.0, float(time_limit))
        model = pulp.LpProblem("EV_5_Donem_MILP", pulp.LpMaximize)
        n_var = len(self.adlar)
        pulp_vars = []
        for idx in range(n_var):
            ad = self.adlar[idx]
            lb_v = None if math.isinf(self.lb[idx]) else self.lb[idx]
            ub_v = None if math.isinf(self.ub[idx]) else self.ub[idx]
            cat_v = "Integer" if self.integer[idx] else "Continuous"
            if hasattr(model, "add_variable"):
                v = model.add_variable(ad, lowBound=lb_v, upBound=ub_v, cat=cat_v)
            else:
                v = pulp.LpVariable(ad, lowBound=lb_v, upBound=ub_v, cat=cat_v)
            pulp_vars.append(v)

        model += pulp.lpSum(
            self.obj[idx] * pulp_vars[idx] for idx in range(n_var) if abs(self.obj[idx]) > 1e-15
        )

        satirlar: Dict[int, List[Tuple[int, float]]] = {}
        for r, c, val in zip(self._satir_idx, self._sutun_idx, self._degerler):
            satirlar.setdefault(r, []).append((c, val))

        for r in range(self._kisit_sayisi):
            expr = pulp.lpSum(val * pulp_vars[c] for c, val in satirlar.get(r, []))
            lb_r = self._kisit_lb[r]
            ub_r = self._kisit_ub[r]
            if not math.isinf(lb_r) and not math.isinf(ub_r) and abs(lb_r - ub_r) <= 1e-12:
                model += expr == lb_r, f"C_eq_{r}"
            else:
                if not math.isinf(lb_r):
                    model += expr >= lb_r, f"C_ge_{r}"
                if not math.isinf(ub_r):
                    model += expr <= ub_r, f"C_le_{r}"

        log_path: Optional[str] = None
        log_metni = ""
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".log") as tmp_f:
                log_path = tmp_f.name
            if hasattr(pulp, "PULP_CBC_CMD"):
                try:
                    cozucu = pulp.PULP_CBC_CMD(msg=False, timeLimit=eff_limit, logPath=log_path)
                except TypeError:
                    cozucu = pulp.PULP_CBC_CMD(msg=False, timeLimit=int(math.ceil(eff_limit)))
            else:
                cozucu = pulp.getSolver("PULP_CBC_CMD", msg=False, timeLimit=eff_limit, logPath=log_path)

            baslangic = time.perf_counter()
            status = model.solve(cozucu)
            cpu_suresi = round(max(0.0, float(time.perf_counter() - baslangic)), 4)

            if log_path and os.path.exists(log_path):
                with open(log_path, "r", encoding="utf-8", errors="ignore") as f_log:
                    log_metni = f_log.read()
        finally:
            if log_path and os.path.exists(log_path):
                try:
                    os.remove(log_path)
                except OSError:
                    pass

        log_bilgi = self._cbc_log_cozumle(log_metni)
        durum_str = status.status_str if hasattr(status, "status_str") else pulp.LpStatus.get(status, str(status))
        durum_alt = str(durum_str).lower()
        sol_status = getattr(model, "sol_status", None)
        sol_optimal = getattr(pulp, "LpSolutionOptimal", 1)
        sol_feasible = getattr(pulp, "LpSolutionIntegerFeasible", 2)

        ham_degerler = [pulp.value(v) for v in pulp_vars]
        tum_degerler_var = all(
            val is not None and math.isfinite(float(val)) for val in ham_degerler
        )
        sure_doldu = bool(log_bilgi["sure_doldu"])
        gap_yuzde = log_bilgi["optimality_gap_yuzde"]

        if durum_alt.startswith("infeasible"):
            return {
                "durum": "Infeasible",
                "uygun_cozum_bulundu": False,
                "sure_doldu": False,
                "x_vec": None,
                "amac_degeri": 0.0,
                "optimality_gap_yuzde": None,
                "cpu_suresi_sn": cpu_suresi,
                "uyari_mesaji": "Verilen kısıtlar ve kapasiteler altında uygun (feasible) çözüm bulunamadı (Infeasible).",
            }

        if durum_alt.startswith("unbounded"):
            return {
                "durum": "Unbounded",
                "uygun_cozum_bulundu": False,
                "sure_doldu": False,
                "x_vec": None,
                "amac_degeri": 0.0,
                "optimality_gap_yuzde": None,
                "cpu_suresi_sn": cpu_suresi,
                "uyari_mesaji": "Model amaç fonksiyonu sınırsız (Unbounded).",
            }

        if durum_alt.startswith("optimal") and not sure_doldu and tum_degerler_var:
            x_vec = np.array([float(val) for val in ham_degerler], dtype=float)
            obj_val = float(pulp.value(model.objective) or 0.0)
            return {
                "durum": "Optimal",
                "uygun_cozum_bulundu": True,
                "sure_doldu": False,
                "x_vec": x_vec,
                "amac_degeri": obj_val,
                "optimality_gap_yuzde": 0.0 if gap_yuzde is None else gap_yuzde,
                "cpu_suresi_sn": cpu_suresi,
                "uyari_mesaji": None,
            }

        if sure_doldu or sol_status == sol_feasible:
            incumbent_gecerli = tum_degerler_var and (
                sol_status in (sol_optimal, sol_feasible)
                or log_bilgi["incumbent_var"]
                or durum_alt.startswith("optimal")
            )
            if incumbent_gecerli:
                x_vec = np.array([float(val) for val in ham_degerler], dtype=float)
                obj_raw = pulp.value(model.objective)
                obj_val = float(obj_raw) if obj_raw is not None else float(np.dot(self.obj, x_vec))
                return {
                    "durum": "Süre Limiti (Uygun Çözüm)",
                    "uygun_cozum_bulundu": True,
                    "sure_doldu": True,
                    "x_vec": x_vec,
                    "amac_degeri": obj_val,
                    "optimality_gap_yuzde": gap_yuzde,
                    "cpu_suresi_sn": cpu_suresi,
                    "uyari_mesaji": (
                        f"Maksimum CPU süresi ({eff_limit:.0f} sn) doldu. "
                        "O ana kadar bulunan en iyi uygun (incumbent) çözüm gösterilmektedir."
                    ),
                }
            return {
                "durum": "Süre Limiti (Uygun Çözüm Bulunamadı)",
                "uygun_cozum_bulundu": False,
                "sure_doldu": True,
                "x_vec": None,
                "amac_degeri": 0.0,
                "optimality_gap_yuzde": None,
                "cpu_suresi_sn": cpu_suresi,
                "uyari_mesaji": (
                    f"Maksimum CPU süresi ({eff_limit:.0f} sn) doldu ancak bu süre içinde uygun (feasible) "
                    "bir çözüm bulunamadı. Lütfen Max CPU Time değerini artırıp tekrar deneyin."
                ),
            }

        return {
            "durum": str(durum_str),
            "uygun_cozum_bulundu": False,
            "sure_doldu": False,
            "x_vec": None,
            "amac_degeri": 0.0,
            "optimality_gap_yuzde": None,
            "cpu_suresi_sn": cpu_suresi,
            "uyari_mesaji": f"Model uygun bir çözüm bulamadı (Durum: {durum_str}).",
        }


def _ui_olcek_hesapla(params: Dict[str, Any], anahtar: str) -> float:
    if anahtar not in params or params[anahtar] is None:
        return 1.0
    ref = _UI_VARSAYILAN_REFERANS.get(anahtar, 0.0)
    if ref <= 1e-12:
        return 1.0
    return max(0.0, float(params[anahtar]) / ref)


def _de_matrisi_olustur(
    iller: List[str],
    params: Dict[str, Any],
    tez_veri: Dict[str, Any],
) -> Dict[Tuple[str, int, int], float]:
    de_excel: Dict[Tuple[str, int, int], float] = tez_veri.get("DE_excel", {})
    ev_data_raw: Dict[str, float] = params.get("ev_data", {}) or {}
    ev_data: Dict[str, float] = {
        il_adini_normalize_et(k): max(0.0, float(v))
        for k, v in ev_data_raw.items()
        if il_adini_normalize_et(k)
    }
    baz_ev: Dict[str, float] = tez_veri.get("ev_baz_sayfa1", {})

    binek_payi_ui = params.get("binek_payi", 95)
    binek_degisti = binek_payi_ui is not None and abs(float(binek_payi_ui) - 95.0) > 1e-6
    binek_orani = float(binek_payi_ui) / 100.0 if binek_payi_ui is not None else 0.95

    farkli_ev_verisi = False
    if ev_data and baz_ev:
        toplam_yeni = sum(ev_data.values())
        toplam_baz = sum(baz_ev.values())
        if toplam_baz > 0 and abs(toplam_yeni - toplam_baz) / toplam_baz > 0.05:
            farkli_ev_verisi = True

    de_sonuc: Dict[Tuple[str, int, int], float] = {}
    for il in iller:
        il_excelde = any((il, b, t) in de_excel for b in (0, 1) for t in TEZ_DONEMLER)
        if il_excelde:
            olcek = 1.0
            if farkli_ev_verisi and il in ev_data and baz_ev.get(il, 0.0) > 0.0:
                olcek = ev_data[il] / baz_ev[il]
            for t in TEZ_DONEMLER:
                d0 = de_excel.get((il, 0, t), 0.0) * olcek
                d1 = de_excel.get((il, 1, t), 0.0) * olcek
                if binek_degisti:
                    top_t = d0 + d1
                    d0 = top_t * binek_orani
                    d1 = top_t * (1.0 - binek_orani)
                de_sonuc[(il, 0, t)] = max(0.0, d0)
                de_sonuc[(il, 1, t)] = max(0.0, d1)
        else:
            ev_il = ev_data.get(il, 0.0)
            for t in TEZ_DONEMLER:
                top_t = ev_il * _TEZ_DONEM_DAGILIM_PAYI[t] * 3.0
                de_sonuc[(il, 0, t)] = max(0.0, top_t * binek_orani)
                de_sonuc[(il, 1, t)] = max(0.0, top_t * (1.0 - binek_orani))

    return de_sonuc


def milp_5_donem_coz(params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Tezdeki 5 dönemli (T = [0..4]), stoklu (I1..I4) ve kâr maksimizasyonlu tam
    tersine lojistik MILP modelini Big-M kullanmadan ve 1. yıldan itibaren bileşik
    enflasyon çarpanlarıyla çözer.
    """
    fonk_baslangic = time.perf_counter()
    tez = tez_milp_parametrelerini_yukle(params.get("excel_yolu"))

    T = list(TEZ_DONEMLER)
    B = list(TEZ_BATARYA_TIPLERI)
    N = list(TEZ_HAMMADDELER)
    S = [0, 1, 2]
    pazar_adlari = list(tez["pazar_adlari"])

    def _tekil_iller(liste: Sequence[str]) -> List[str]:
        sonuc: List[str] = []
        for x in liste:
            il = il_adini_normalize_et(x)
            if il and il not in sonuc:
                sonuc.append(il)
        return sonuc

    ev_dict_raw = params.get("ev_data", {}) or {}
    I = _tekil_iller(list(ev_dict_raw.keys()))
    if not I and tez["DE_excel"]:
        I = _tekil_iller([k[0] for k in tez["DE_excel"].keys()])
    J = _tekil_iller(params.get("aday_J", []))
    K = _tekil_iller(params.get("aday_K", []))
    L = _tekil_iller(params.get("aday_L", []))
    M = _tekil_iller(params.get("aday_M", []))

    raw_max_cpu = params.get("max_cpu_time", params.get("time_limit", 60.0))
    try:
        max_cpu_time = max(1.0, float(raw_max_cpu if raw_max_cpu is not None else 60.0))
    except (TypeError, ValueError):
        max_cpu_time = 60.0

    if not (I and J and K and L and M):
        return {
            "durum": "Infeasible",
            "uygun_cozum_bulundu": False,
            "sure_doldu": False,
            "max_cpu_time": max_cpu_time,
            "cpu_suresi_sn": round(max(0.0, float(time.perf_counter() - fonk_baslangic)), 4),
            "optimality_gap_yuzde": None,
            "uyari_mesaji": "Aday tesis kümeleri (J, K, L, M) veya talep verisi boş olduğu için model çözülemedi.",
            "cozucu": "Yok",
            "amac_degeri": 0.0,
            "toplam_net_kar": 0.0,
            "toplam_gelir": 0.0,
            "toplam_maliyet": 0.0,
            "genel_ozet": {},
            "donemler": {},
            "maliyet_kalemleri": {},
            "x_j": {}, "x_k": {}, "x_l": {}, "x_m": {},
            "x_ij": [], "z_ijb": [], "W_jkb": [], "beta_kb": [],
            "W_kmb": [], "W_klb": [], "W_kb": [], "theta_mb": [], "theta_mn": [],
        }

    DE = _de_matrisi_olustur(I, params, tez)

    H = [float(tez["H"][0]), float(tez["H"][1])]
    G = [float(tez["G"][0]), float(tez["G"][1])]  # kg / hücre

    if params.get("gamma") is not None:
        g_val = float(params["gamma"]) / 100.0
        Gama = [[g_val for _ in T] for _ in range(2)]
    else:
        Gama = [[float(tez["Gama"][b][t]) for t in T] for b in range(2)]

    R1_val = float(params["R1"]) / 100.0 if params.get("R1") is not None else float(tez["R1"][0])
    R2_val = float(params["R2"]) / 100.0 if params.get("R2") is not None else float(tez["R2"][0])
    R3_val = float(params["R3"]) / 100.0 if params.get("R3") is not None else max(0.0, 1.0 - R1_val - R2_val)
    R1 = [R1_val, R1_val]
    R2 = [R2_val, R2_val]
    R3 = [R3_val, R3_val]

    R21 = [float(tez["R21"][0]), float(tez["R21"][1])]
    R22 = [float(tez["R22"][0]), float(tez["R22"][1])]
    R23 = [float(tez["R23"][0]), float(tez["R23"][1])]
    CR = [float(x) for x in tez["CR"]]
    RR = [float(x) for x in tez["RR"]]

    enf = [float(c) for c in tez["enflasyon_carpanlari"]]

    def _param_baz_al(anahtarlar: Sequence[str], varsayilan: float) -> float:
        for anahtar in anahtarlar:
            if anahtar in params and params[anahtar] is not None:
                return max(0.0, float(params[anahtar]))
        return float(varsayilan)

    # Kapasiteler (Wang vd. 2023, Yin vd. 2025, Wang vd. 2024; L ve M kullanıcı girişi ton -> kg)
    cap_j_val = _param_baz_al(("cap_j",), float(tez["Cap_j_base"][0]))
    cap_k_val = _param_baz_al(("cap_k",), float(tez["Cap_k_base"][0]))
    cap_l_ton = _param_baz_al(("cap_l",), float(tez["Cap_l_base"]) / 1000.0)
    cap_m_ton = _param_baz_al(("cap_m",), float(tez["Cap_m_base"][0]) / 1000.0)

    Cap_j = {(j, b): cap_j_val for j in J for b in range(2)}
    Cap_k = {(k, b): cap_k_val for k in K for b in range(2)}
    Cap_l = {l: cap_l_ton * 1000.0 for l in L}
    Cap_m = {(m, b): cap_m_ton * 1000.0 for m in M for b in range(2)}

    # Yıllık eşdeğer sabit tesis maliyetleri (1. yıl baz -> 1. yıldan itibaren bileşik enflasyonlu)
    fj_baz = _param_baz_al(("fj",), _UI_VARSAYILAN_REFERANS["fj"])
    fk_baz = _param_baz_al(("fk",), _UI_VARSAYILAN_REFERANS["fk"])
    fl_baz = _param_baz_al(("fl",), _UI_VARSAYILAN_REFERANS["fl"])
    fm_baz = _param_baz_al(("fm",), _UI_VARSAYILAN_REFERANS["fm"])

    f = {(j, t): round(fj_baz * enf[t], 4) for j in J for t in T}
    fk = {(k, t): round(fk_baz * enf[t], 4) for k in K for t in T}
    fl = {(l, t): round(fl_baz * enf[t], 4) for l in L for t in T}
    fm = {(m, t): round(fm_baz * enf[t], 4) for m in M for t in T}

    # Birim işlem ve taşıma maliyetleri (kullanıcı girdisi veya literatür baz -> 1. yıldan bileşik enflasyonlu)
    cj_baz = _param_baz_al(("cj_toplama", "CJ", "cj"), _UI_VARSAYILAN_REFERANS["cj_toplama"])
    ck0_baz = _param_baz_al(("c1_binek", "ck_binek", "CK_binek"), _UI_VARSAYILAN_REFERANS["c1_binek"])
    ck1_baz = _param_baz_al(("c1_agir", "ck_agir", "CK_agir"), _UI_VARSAYILAN_REFERANS["c1_agir"])
    cl1_baz = _param_baz_al(("cl1_yeniden_kullanim", "CL1", "cl1"), _UI_VARSAYILAN_REFERANS["cl1_yeniden_kullanim"])
    cl2_baz = _param_baz_al(("cl2_yeniden_imalat", "CL2", "cl2"), _UI_VARSAYILAN_REFERANS["cl2_yeniden_imalat"])
    cl3_baz = _param_baz_al(("cl3_dogrudan", "CL3", "cl3"), _UI_VARSAYILAN_REFERANS["cl3_dogrudan"])
    rec0_baz = _param_baz_al(("rec_binek", "REC_binek"), _UI_VARSAYILAN_REFERANS["rec_binek"])
    rec1_baz = _param_baz_al(("rec_agir", "REC_agir"), _UI_VARSAYILAN_REFERANS["rec_agir"])
    ct1_baz = _param_baz_al(("c3_tasima", "ct1_tasima", "CT1"), _UI_VARSAYILAN_REFERANS["c3_tasima"])
    ct2_baz = _param_baz_al(("c4_tasima", "ct2_tasima", "CT2"), _UI_VARSAYILAN_REFERANS["c4_tasima"])
    s_cb = _ui_olcek_hesapla(params, "c5_bertaraf")
    hucre_bazli_cc = bool(params.get("hucre_bazli_cc", False))

    CJ = [
        [round(cj_baz * enf[t], 4) * ((H[b] / 96.0) if hucre_bazli_cc else 1.0) for t in T]
        for b in range(2)
    ]
    CK = [
        [round(ck0_baz * enf[t], 4) for t in T],
        [round(ck1_baz * enf[t], 4) for t in T],
    ]
    CL1 = [[round(cl1_baz * enf[t], 4) for t in T] for _ in range(2)]
    CL2 = [[round(cl2_baz * enf[t], 4) for t in T] for _ in range(2)]
    CL3 = [[round(cl3_baz * enf[t], 4) for t in T] for _ in range(2)]
    REC = [
        [round(rec0_baz * enf[t], 4) for t in T],
        [round(rec1_baz * enf[t], 4) for t in T],
    ]
    CT1 = [[round(ct1_baz * enf[t], 4) for t in T] for _ in range(2)]
    CT2 = [[round(ct2_baz * enf[t], 4) for t in T] for _ in range(2)]
    CS1 = [[float(tez["CS1"][b][t]) for t in T] for b in range(2)]
    CS2 = [[float(tez["CS2"][b][t]) for t in T] for b in range(2)]
    CB = [[float(tez["CB"][b][t]) * s_cb for t in T] for b in range(2)]

    s_rev = {
        0: _ui_olcek_hesapla(params, "rev_kobalt"),
        1: _ui_olcek_hesapla(params, "rev_lityum"),
        2: _ui_olcek_hesapla(params, "rev_nikel"),
    }
    REV = [
        [float(tez["REV"][n][t]) * s_rev.get(n, 1.0) for t in T]
        for n in range(len(N))
    ]
    P = [
        [[float(tez["P"][s][b][t]) for t in T] for b in range(2)]
        for s in S
    ]

    I1_0 = {(j, b): float(tez["I1_0_base"][b]) for j in J for b in range(2)}
    I2_0 = {(k, b): float(tez["I2_0_base"][b]) for k in K for b in range(2)}
    I3_0 = {(k, b): float(tez["I3_0_base"][b]) for k in K for b in range(2)}
    I4_0 = {(l, b): float(tez["I4_0_base"][b]) for l in L for b in range(2)}

    d_ij = {(i, j): _mesafe_getir(i, j, tez["mesafe_ij"]) for i in I for j in J}
    d_jk = {(j, k): _mesafe_getir(j, k, tez["mesafe_jk"]) for j in J for k in K}
    d_kl = {(k, l): _mesafe_getir(k, l, tez["mesafe_kl"]) for k in K for l in L}
    d_km = {(k, m): _mesafe_getir(k, m, tez["mesafe_km"]) for k in K for m in M}
    d_ls = {(l, s): _pazar_mesafe_getir(l, s, tez["mesafe_ls"]) for l in L for s in S}

    # --- Model Kurulumu (Maksimizasyon: Toplam Net Kâr) ---
    kurucu = _LineerModelKurucu()

    x1 = {(j, t): kurucu.degisken_ekle(f"x1_{j}_{t}", binary=True, obj=-f[(j, t)]) for j in J for t in T}
    x2 = {(k, t): kurucu.degisken_ekle(f"x2_{k}_{t}", binary=True, obj=-fk[(k, t)]) for k in K for t in T}
    x3 = {(l, t): kurucu.degisken_ekle(f"x3_{l}_{t}", binary=True, obj=-fl[(l, t)]) for l in L for t in T}
    x4 = {(m, t): kurucu.degisken_ekle(f"x4_{m}_{t}", binary=True, obj=-fm[(m, t)]) for m in M for t in T}

    aktif_ibt = [
        (i, b, t)
        for i in I
        for b in range(2)
        for t in T
        if DE[(i, b, t)] * Gama[b][t] > 1e-12
    ]
    sigma: Dict[Tuple[str, str, int, int], int] = {}
    Z: Dict[Tuple[str, str, int, int], int] = {}
    for i, b, t in aktif_ibt:
        for j in J:
            sigma[(i, j, b, t)] = kurucu.degisken_ekle(f"sigma_{i}_{j}_{b}_{t}", binary=True, obj=0.0)
            maliyet_z = CJ[b][t] + CT1[b][t] * d_ij[(i, j)]
            Z[(i, j, b, t)] = kurucu.degisken_ekle(f"Z_{i}_{j}_{b}_{t}", lb=0.0, integer=True, obj=-maliyet_z)

    W1 = {
        (j, k, b, t): kurucu.degisken_ekle(
            f"W1_{j}_{k}_{b}_{t}", lb=0.0, integer=True, obj=-(CT1[b][t] * d_jk[(j, k)])
        )
        for j in J for k in K for b in range(2) for t in T
    }
    beta = {
        (k, b, t): kurucu.degisken_ekle(f"beta_{k}_{b}_{t}", lb=0.0, integer=True, obj=-CK[b][t])
        for k in K for b in range(2) for t in T
    }
    W2 = {
        (k, l, b, t): kurucu.degisken_ekle(
            f"W2_{k}_{l}_{b}_{t}", lb=0.0, integer=True, obj=-(CT2[b][t] * d_kl[(k, l)])
        )
        for k in K for l in L for b in range(2) for t in T
    }
    W3 = {
        (k, m, b, t): kurucu.degisken_ekle(
            f"W3_{k}_{m}_{b}_{t}", lb=0.0, integer=True, obj=-(CT2[b][t] * d_km[(k, m)])
        )
        for k in K for m in M for b in range(2) for t in T
    }
    W4 = {
        (k, b, t): kurucu.degisken_ekle(f"W4_{k}_{b}_{t}", lb=0.0, integer=True, obj=-CB[b][t])
        for k in K for b in range(2) for t in T
    }
    Wrep = {
        (l, b, t): kurucu.degisken_ekle(f"Wrep_{l}_{b}_{t}", lb=0.0, integer=True, obj=-CL1[b][t])
        for l in L for b in range(2) for t in T
    }
    Wrem = {
        (l, b, t): kurucu.degisken_ekle(f"Wrem_{l}_{b}_{t}", lb=0.0, integer=True, obj=-CL2[b][t])
        for l in L for b in range(2) for t in T
    }
    Wreu = {
        (l, b, t): kurucu.degisken_ekle(f"Wreu_{l}_{b}_{t}", lb=0.0, integer=True, obj=-CL3[b][t])
        for l in L for b in range(2) for t in T
    }
    V = {
        (l, s, b, t): kurucu.degisken_ekle(
            f"V_{l}_{s}_{b}_{t}", lb=0.0, integer=True, obj=(P[s][b][t] - CT2[b][t] * d_ls[(l, s)])
        )
        for l in L for s in S for b in range(2) for t in T
    }
    theta = {
        (l, b, t): kurucu.degisken_ekle(f"theta_{l}_{b}_{t}", lb=0.0, obj=0.0)
        for l in L for b in range(2) for t in T
    }
    mu = {
        (m, b, t): kurucu.degisken_ekle(f"mu_{m}_{b}_{t}", lb=0.0, obj=-REC[b][t])
        for m in M for b in range(2) for t in T
    }
    delta = {
        (m, n, t): kurucu.degisken_ekle(f"delta_{m}_{n}_{t}", lb=0.0, obj=REV[n][t])
        for m in M for n in range(len(N)) for t in T
    }

    I1 = {
        (j, b, t): kurucu.degisken_ekle(f"I1_{j}_{b}_{t}", lb=0.0, obj=-CS1[b][t])
        for j in J for b in range(2) for t in T
    }
    I2 = {
        (k, b, t): kurucu.degisken_ekle(f"I2_{k}_{b}_{t}", lb=0.0, obj=-CS1[b][t])
        for k in K for b in range(2) for t in T
    }
    I3 = {
        (k, b, t): kurucu.degisken_ekle(f"I3_{k}_{b}_{t}", lb=0.0, obj=-CS2[b][t])
        for k in K for b in range(2) for t in T
    }
    I4 = {
        (l, b, t): kurucu.degisken_ekle(f"I4_{l}_{b}_{t}", lb=0.0, obj=-CS2[b][t])
        for l in L for b in range(2) for t in T
    }

    # --- Kısıtlar ---
    for t in T[:-1]:
        for j in J:
            kurucu.kisit_ekle([(x1[(j, t)], 1.0), (x1[(j, t + 1)], -1.0)], ub=0.0)
        for k in K:
            kurucu.kisit_ekle([(x2[(k, t)], 1.0), (x2[(k, t + 1)], -1.0)], ub=0.0)
        for l in L:
            kurucu.kisit_ekle([(x3[(l, t)], 1.0), (x3[(l, t + 1)], -1.0)], ub=0.0)
        for m in M:
            kurucu.kisit_ekle([(x4[(m, t)], 1.0), (x4[(m, t + 1)], -1.0)], ub=0.0)

    for t in T:
        kurucu.kisit_ekle([(x3[(l, t)], 1.0) for l in L], ub=1.0)
        kurucu.kisit_ekle([(x4[(m, t)], 1.0) for m in M], ub=1.0)

    aktif_j_map: Dict[Tuple[str, int, int], List[str]] = {}
    for i, b, t in aktif_ibt:
        talep_mik = float(math.ceil(DE[(i, b, t)] * Gama[b][t]))
        kurucu.kisit_ekle([(sigma[(i, j, b, t)], 1.0) for j in J], lb=1.0)
        kurucu.kisit_ekle([(Z[(i, j, b, t)], 1.0) for j in J], lb=talep_mik, ub=talep_mik)
        for j in J:
            kurucu.kisit_ekle([(sigma[(i, j, b, t)], 1.0), (x1[(j, t)], -1.0)], ub=0.0)
            kurucu.kisit_ekle(
                [(Z[(i, j, b, t)], 1.0), (sigma[(i, j, b, t)], -talep_mik)],
                ub=0.0,
            )
            aktif_j_map.setdefault((j, b, t), []).append(i)

    for j in J:
        for b in range(2):
            for t in T:
                i_list = aktif_j_map.get((j, b, t), [])
                terimler_denge = [(I1[(j, b, t)], 1.0)]
                terimler_denge.extend((Z[(i, j, b, t)], -1.0) for i in i_list)
                terimler_denge.extend((W1[(j, k, b, t)], 1.0) for k in K)
                if t == 0:
                    kurucu.kisit_ekle(terimler_denge, lb=I1_0[(j, b)], ub=I1_0[(j, b)])
                else:
                    terimler_denge.append((I1[(j, b, t - 1)], -1.0))
                    kurucu.kisit_ekle(terimler_denge, lb=0.0, ub=0.0)

                terimler_cap = [(Z[(i, j, b, t)], 1.0) for i in i_list]
                terimler_cap.append((x1[(j, t)], -Cap_j[(j, b)]))
                if t == 0:
                    kurucu.kisit_ekle(terimler_cap, ub=-I1_0[(j, b)])
                else:
                    terimler_cap.append((I1[(j, b, t - 1)], 1.0))
                    kurucu.kisit_ekle(terimler_cap, ub=0.0)

    for k in K:
        for b in range(2):
            for t in T:
                terimler_i2 = [(I2[(k, b, t)], 1.0), (beta[(k, b, t)], 1.0)]
                terimler_i2.extend((W1[(j, k, b, t)], -1.0) for j in J)
                if t == 0:
                    kurucu.kisit_ekle(terimler_i2, lb=I2_0[(k, b)], ub=I2_0[(k, b)])
                else:
                    terimler_i2.append((I2[(k, b, t - 1)], -1.0))
                    kurucu.kisit_ekle(terimler_i2, lb=0.0, ub=0.0)

                terimler_cap_k = [(W1[(j, k, b, t)], 1.0) for j in J]
                terimler_cap_k.append((x2[(k, t)], -Cap_k[(k, b)]))
                if t == 0:
                    kurucu.kisit_ekle(terimler_cap_k, ub=-I2_0[(k, b)] - (I3_0[(k, b)] / H[b]))
                else:
                    terimler_cap_k.append((I2[(k, b, t - 1)], 1.0))
                    terimler_cap_k.append((I3[(k, b, t - 1)], 1.0 / H[b]))
                    kurucu.kisit_ekle(terimler_cap_k, ub=0.0)

                terimler_i3 = [
                    (I3[(k, b, t)], 1.0),
                    (beta[(k, b, t)], -H[b]),
                    (W4[(k, b, t)], 1.0),
                ]
                terimler_i3.extend((W2[(k, l, b, t)], 1.0) for l in L)
                terimler_i3.extend((W3[(k, m, b, t)], 1.0) for m in M)
                if t == 0:
                    kurucu.kisit_ekle(terimler_i3, lb=I3_0[(k, b)], ub=I3_0[(k, b)])
                else:
                    terimler_i3.append((I3[(k, b, t - 1)], -1.0))
                    kurucu.kisit_ekle(terimler_i3, lb=0.0, ub=0.0)

                t_r1 = [(W3[(k, m, b, t)], 1.0) for m in M]
                t_r1.append((beta[(k, b, t)], -R1[b] * H[b]))
                if t == 0:
                    kurucu.kisit_ekle(t_r1, ub=R1[b] * I3_0[(k, b)])
                else:
                    t_r1.append((I3[(k, b, t - 1)], -R1[b]))
                    kurucu.kisit_ekle(t_r1, ub=0.0)

                t_r2 = [(W2[(k, l, b, t)], 1.0) for l in L]
                t_r2.append((beta[(k, b, t)], -R2[b] * H[b]))
                if t == 0:
                    kurucu.kisit_ekle(t_r2, ub=R2[b] * I3_0[(k, b)])
                else:
                    t_r2.append((I3[(k, b, t - 1)], -R2[b]))
                    kurucu.kisit_ekle(t_r2, ub=0.0)

                t_r3 = [(W4[(k, b, t)], 1.0), (beta[(k, b, t)], -R3[b] * H[b])]
                if t == 0:
                    kurucu.kisit_ekle(t_r3, ub=R3[b] * I3_0[(k, b)])
                else:
                    t_r3.append((I3[(k, b, t - 1)], -R3[b]))
                    kurucu.kisit_ekle(t_r3, ub=0.0)

    for l in L:
        for t in T:
            for b in range(2):
                terim_korunum = [
                    (Wrep[(l, b, t)], 1.0),
                    (Wrem[(l, b, t)], 1.0),
                    (Wreu[(l, b, t)], 1.0),
                ] + [(W2[(k, l, b, t)], -1.0) for k in K]
                kurucu.kisit_ekle(terim_korunum, lb=0.0, ub=0.0)

                for var_alt, oran in [
                    (Wrep[(l, b, t)], R21[b]),
                    (Wrem[(l, b, t)], R22[b]),
                    (Wreu[(l, b, t)], R23[b]),
                ]:
                    terim_alt = [(var_alt, 1.0)] + [(W2[(k, l, b, t)], -oran) for k in K]
                    kurucu.kisit_ekle(terim_alt, lb=-1.0, ub=1.0)

                terim_th = [(theta[(l, b, t)], 1.0)] + [(W2[(k, l, b, t)], -G[b]) for k in K]
                kurucu.kisit_ekle(terim_th, lb=0.0, ub=0.0)

                terim_i4 = [(I4[(l, b, t)], 1.0)]
                terim_i4.extend((W2[(k, l, b, t)], -1.0) for k in K)
                terim_i4.extend((V[(l, s, b, t)], 1.0) for s in S)
                if t == 0:
                    kurucu.kisit_ekle(terim_i4, lb=I4_0[(l, b)], ub=I4_0[(l, b)])
                else:
                    terim_i4.append((I4[(l, b, t - 1)], -1.0))
                    kurucu.kisit_ekle(terim_i4, lb=0.0, ub=0.0)

            kurucu.kisit_ekle(
                [(theta[(l, 0, t)], 1.0), (theta[(l, 1, t)], 1.0), (x3[(l, t)], -Cap_l[l])],
                ub=0.0,
            )

    for m in M:
        for t in T:
            for b in range(2):
                terim_mu = [(mu[(m, b, t)], 1.0)] + [(W3[(k, m, b, t)], -G[b]) for k in K]
                kurucu.kisit_ekle(terim_mu, lb=0.0, ub=0.0)
                kurucu.kisit_ekle([(mu[(m, b, t)], 1.0), (x4[(m, t)], -Cap_m[(m, b)])], ub=0.0)

            for n_idx in range(len(N)):
                kats = CR[n_idx] * RR[n_idx]
                kurucu.kisit_ekle(
                    [
                        (delta[(m, n_idx, t)], 1.0),
                        (mu[(m, 0, t)], -kats),
                        (mu[(m, 1, t)], -kats),
                    ],
                    lb=0.0,
                    ub=0.0,
                )

    tercih = str(params.get("cozucu", "auto")).lower()
    time_limit = max_cpu_time
    cozucu_adi = ""
    cozum_baslangic = time.perf_counter()

    if tercih == "pulp":
        try:
            cozum_bilgi = kurucu.coz_pulp(time_limit=time_limit)
            cozucu_adi = "PuLP CBC"
        except Exception:
            cozum_bilgi = kurucu.coz_scipy(time_limit=time_limit)
            cozucu_adi = "SciPy HiGHS (Yedek)"
    elif tercih == "scipy":
        try:
            cozum_bilgi = kurucu.coz_scipy(time_limit=time_limit)
            cozucu_adi = "SciPy HiGHS"
        except Exception:
            cozum_bilgi = kurucu.coz_pulp(time_limit=time_limit)
            cozucu_adi = "PuLP CBC (Yedek)"
    else:
        try:
            cozum_bilgi = kurucu.coz_gurobi(time_limit=time_limit)
            cozucu_adi = "Gurobi"
        except Exception:
            try:
                cozum_bilgi = kurucu.coz_scipy(time_limit=time_limit)
                cozucu_adi = "SciPy HiGHS (Yedek)"
            except Exception:
                cozum_bilgi = kurucu.coz_pulp(time_limit=time_limit)
                cozucu_adi = "PuLP CBC (Yedek)"

    olculen_cozum_suresi = max(0.0, float(time.perf_counter() - cozum_baslangic))
    durum = str(cozum_bilgi.get("durum", "Hata"))
    uygun_cozum_bulundu = bool(cozum_bilgi.get("uygun_cozum_bulundu", False))
    sure_doldu = bool(cozum_bilgi.get("sure_doldu", False))
    x_vec: Optional[np.ndarray] = cozum_bilgi.get("x_vec")
    optimality_gap_yuzde: Optional[float] = cozum_bilgi.get("optimality_gap_yuzde")
    raw_cpu_suresi = cozum_bilgi.get("cpu_suresi_sn")
    try:
        cpu_suresi_sn = (
            float(raw_cpu_suresi)
            if raw_cpu_suresi is not None and math.isfinite(float(raw_cpu_suresi))
            else olculen_cozum_suresi
        )
    except (TypeError, ValueError):
        cpu_suresi_sn = olculen_cozum_suresi
    cpu_suresi_sn = round(max(0.0, cpu_suresi_sn), 4)
    uyari_mesaji: Optional[str] = cozum_bilgi.get("uyari_mesaji")

    if not uygun_cozum_bulundu or x_vec is None:
        return {
            "durum": durum,
            "uygun_cozum_bulundu": False,
            "sure_doldu": sure_doldu,
            "max_cpu_time": max_cpu_time,
            "cpu_suresi_sn": cpu_suresi_sn,
            "optimality_gap_yuzde": optimality_gap_yuzde,
            "uyari_mesaji": uyari_mesaji,
            "cozucu": cozucu_adi,
            "amac_degeri": 0.0,
            "toplam_net_kar": 0.0,
            "toplam_gelir": 0.0,
            "toplam_maliyet": 0.0,
            "genel_ozet": {},
            "donemler": {},
            "maliyet_kalemleri": {},
            "x_j": {j: 0 for j in J},
            "x_k": {k: 0 for k in K},
            "x_l": {l: 0 for l in L},
            "x_m": {m: 0 for m in M},
            "x_ij": [], "z_ijb": [], "W_jkb": [], "beta_kb": [],
            "W_kmb": [], "W_klb": [], "W_kb": [], "theta_mb": [], "theta_mn": [],
        }

    def _val(idx: int) -> float:
        v = float(x_vec[idx])
        return 0.0 if abs(v) < 1e-9 else v

    def _bin(idx: int) -> int:
        return int(round(_val(idx)))

    donemler_cikti: Dict[int, Dict[str, Any]] = {}
    toplam_gelir_kalem = {
        "Hammadde Satış Geliri": 0.0,
        "İkinci Ömür Pazar Geliri": 0.0,
    }
    toplam_maliyet_kalem = {
        "Yıllık Eşdeğer Sabit Maliyetler": 0.0,
        "Toplama Maliyeti": 0.0,
        "İşleme Maliyeti": 0.0,
        "İkinci Ömür İşlem Maliyeti": 0.0,
        "Geri Dönüşüm İşlem Maliyeti": 0.0,
        "Taşıma Maliyeti": 0.0,
        "Bertaraf Maliyeti": 0.0,
        "Stok Tutma Maliyeti": 0.0,
    }

    tum_z_rows: List[Dict[str, Any]] = []
    tum_w1_rows: List[Dict[str, Any]] = []
    tum_beta_rows: List[Dict[str, Any]] = []
    tum_w3_rows: List[Dict[str, Any]] = []
    tum_w2_rows: List[Dict[str, Any]] = []
    tum_w4_rows: List[Dict[str, Any]] = []
    tum_mu_rows: List[Dict[str, Any]] = []
    tum_delta_rows: List[Dict[str, Any]] = []
    tum_xij_set: set = set()

    for t in T:
        t_no = t + 1

        x1_t = {j: _bin(x1[(j, t)]) for j in J}
        x2_t = {k: _bin(x2[(k, t)]) for k in K}
        x3_t = {l: _bin(x3[(l, t)]) for l in L}
        x4_t = {m: _bin(x4[(m, t)]) for m in M}

        yeni_x1 = [j for j in J if x1_t[j] == 1 and (t == 0 or _bin(x1[(j, t - 1)]) == 0)]
        yeni_x2 = [k for k in K if x2_t[k] == 1 and (t == 0 or _bin(x2[(k, t - 1)]) == 0)]
        yeni_x3 = [l for l in L if x3_t[l] == 1 and (t == 0 or _bin(x3[(l, t - 1)]) == 0)]
        yeni_x4 = [m for m in M if x4_t[m] == 1 and (t == 0 or _bin(x4[(m, t - 1)]) == 0)]

        gelir_hammadde_t = sum(
            REV[n_idx][t] * _val(delta[(m, n_idx, t)])
            for m in M for n_idx in range(len(N))
        )
        gelir_pazar_t = sum(
            P[s][b][t] * _val(V[(l, s, b, t)])
            for l in L for s in S for b in range(2)
        )

        mal_sabit_t = (
            sum(f[(j, t)] * x1_t[j] for j in J)
            + sum(fk[(k, t)] * x2_t[k] for k in K)
            + sum(fl[(l, t)] * x3_t[l] for l in L)
            + sum(fm[(m, t)] * x4_t[m] for m in M)
        )
        mal_toplama_t = sum(
            CJ[b][t] * _val(Z[(i, j, b, t)])
            for (i, b, t2) in aktif_ibt if t2 == t for j in J
        )
        mal_isleme_t = sum(
            CK[b][t] * _val(beta[(k, b, t)])
            for k in K for b in range(2)
        )
        mal_ikinci_omur_t = sum(
            CL1[b][t] * _val(Wrep[(l, b, t)])
            + CL2[b][t] * _val(Wrem[(l, b, t)])
            + CL3[b][t] * _val(Wreu[(l, b, t)])
            for l in L for b in range(2)
        )
        mal_geri_donusum_t = sum(
            REC[b][t] * _val(mu[(m, b, t)])
            for m in M for b in range(2)
        )
        mal_tasima_t = (
            sum(
                CT1[b][t] * d_ij[(i, j)] * _val(Z[(i, j, b, t)])
                for (i, b, t2) in aktif_ibt if t2 == t for j in J
            )
            + sum(
                CT1[b][t] * d_jk[(j, k)] * _val(W1[(j, k, b, t)])
                for j in J for k in K for b in range(2)
            )
            + sum(
                CT2[b][t] * d_kl[(k, l)] * _val(W2[(k, l, b, t)])
                for k in K for l in L for b in range(2)
            )
            + sum(
                CT2[b][t] * d_km[(k, m)] * _val(W3[(k, m, b, t)])
                for k in K for m in M for b in range(2)
            )
            + sum(
                CT2[b][t] * d_ls[(l, s)] * _val(V[(l, s, b, t)])
                for l in L for s in S for b in range(2)
            )
        )
        mal_bertaraf_t = sum(
            CB[b][t] * _val(W4[(k, b, t)])
            for k in K for b in range(2)
        )
        mal_stok_t = (
            sum(CS1[b][t] * _val(I1[(j, b, t)]) for j in J for b in range(2))
            + sum(CS1[b][t] * _val(I2[(k, b, t)]) for k in K for b in range(2))
            + sum(CS2[b][t] * _val(I3[(k, b, t)]) for k in K for b in range(2))
            + sum(CS2[b][t] * _val(I4[(l, b, t)]) for l in L for b in range(2))
        )

        gelir_t = gelir_hammadde_t + gelir_pazar_t
        maliyet_t = (
            mal_sabit_t + mal_toplama_t + mal_isleme_t + mal_ikinci_omur_t
            + mal_geri_donusum_t + mal_tasima_t + mal_bertaraf_t + mal_stok_t
        )
        net_kar_t = gelir_t - maliyet_t

        gelir_kalem_t = {
            "Hammadde Satış Geliri": round(gelir_hammadde_t, 2),
            "İkinci Ömür Pazar Geliri": round(gelir_pazar_t, 2),
        }
        maliyet_kalem_t = {
            "Yıllık Eşdeğer Sabit Maliyetler": round(mal_sabit_t, 2),
            "Toplama Maliyeti": round(mal_toplama_t, 2),
            "İşleme Maliyeti": round(mal_isleme_t, 2),
            "İkinci Ömür İşlem Maliyeti": round(mal_ikinci_omur_t, 2),
            "Geri Dönüşüm İşlem Maliyeti": round(mal_geri_donusum_t, 2),
            "Taşıma Maliyeti": round(mal_tasima_t, 2),
            "Bertaraf Maliyeti": round(mal_bertaraf_t, 2),
            "Stok Tutma Maliyeti": round(mal_stok_t, 2),
        }

        toplam_gelir_kalem["Hammadde Satış Geliri"] += gelir_hammadde_t
        toplam_gelir_kalem["İkinci Ömür Pazar Geliri"] += gelir_pazar_t
        toplam_maliyet_kalem["Yıllık Eşdeğer Sabit Maliyetler"] += mal_sabit_t
        toplam_maliyet_kalem["Toplama Maliyeti"] += mal_toplama_t
        toplam_maliyet_kalem["İşleme Maliyeti"] += mal_isleme_t
        toplam_maliyet_kalem["İkinci Ömür İşlem Maliyeti"] += mal_ikinci_omur_t
        toplam_maliyet_kalem["Geri Dönüşüm İşlem Maliyeti"] += mal_geri_donusum_t
        toplam_maliyet_kalem["Taşıma Maliyeti"] += mal_tasima_t
        toplam_maliyet_kalem["Bertaraf Maliyeti"] += mal_bertaraf_t
        toplam_maliyet_kalem["Stok Tutma Maliyeti"] += mal_stok_t

        z_t: List[Dict[str, Any]] = []
        for (i, b, t2) in aktif_ibt:
            if t2 != t:
                continue
            for j in J:
                val = _val(Z[(i, j, b, t)])
                if val > 0.01:
                    tum_xij_set.add((i, j))
                    row = {
                        "Dönem": t_no,
                        "İl (i)": i,
                        "Toplama Merkezi (j)": j,
                        "Batarya Tipi (b)": B[b],
                        "Miktar (Adet)": round(val, 2),
                    }
                    z_t.append(row)
                    tum_z_rows.append(row)

        w1_t: List[Dict[str, Any]] = []
        for j in J:
            for k in K:
                for b in range(2):
                    val = _val(W1[(j, k, b, t)])
                    if val > 0.01:
                        row = {
                            "Dönem": t_no,
                            "Toplama Merkezi (j)": j,
                            "İşleme Merkezi (k)": k,
                            "Batarya Tipi (b)": B[b],
                            "Miktar (Adet)": round(val, 2),
                        }
                        w1_t.append(row)
                        tum_w1_rows.append(row)

        beta_t: List[Dict[str, Any]] = []
        for k in K:
            for b in range(2):
                val = _val(beta[(k, b, t)])
                if val > 0.01:
                    row = {
                        "Dönem": t_no,
                        "İşleme Merkezi (k)": k,
                        "Batarya Tipi (b)": B[b],
                        "Toplam Batarya (Adet)": round(val, 2),
                    }
                    beta_t.append(row)
                    tum_beta_rows.append(row)

        w2_t: List[Dict[str, Any]] = []
        for k in K:
            for l in L:
                for b in range(2):
                    val = _val(W2[(k, l, b, t)])
                    if val > 0.01:
                        row = {
                            "Dönem": t_no,
                            "İşleme Merkezi (k)": k,
                            "İkinci Ömür Merkezi (l)": l,
                            "Batarya Tipi (b)": B[b],
                            "Toplam Hücre": round(val, 2),
                            "Wrep (Farklı Amaç)": round(_val(Wrep[(l, b, t)]), 2),
                            "Wrem (Yeniden İmalat)": round(_val(Wrem[(l, b, t)]), 2),
                            "Wreu (Doğrudan Kullanım)": round(_val(Wreu[(l, b, t)]), 2),
                        }
                        w2_t.append(row)
                        tum_w2_rows.append(row)

        w3_t: List[Dict[str, Any]] = []
        for k in K:
            for m in M:
                for b in range(2):
                    val = _val(W3[(k, m, b, t)])
                    if val > 0.01:
                        row = {
                            "Dönem": t_no,
                            "İşleme Merkezi (k)": k,
                            "Geri Dönüşüm Merkezi (m)": m,
                            "Batarya Tipi (b)": B[b],
                            "Hücre Sayısı": round(val, 2),
                        }
                        w3_t.append(row)
                        tum_w3_rows.append(row)

        w4_t: List[Dict[str, Any]] = []
        for k in K:
            for b in range(2):
                val = _val(W4[(k, b, t)])
                if val > 0.01:
                    row = {
                        "Dönem": t_no,
                        "İşleme Merkezi (k)": k,
                        "Batarya Tipi (b)": B[b],
                        "Bertarafa Giden Hücre": round(val, 2),
                    }
                    w4_t.append(row)
                    tum_w4_rows.append(row)

        v_t: List[Dict[str, Any]] = []
        for l in L:
            for s in S:
                for b in range(2):
                    val = _val(V[(l, s, b, t)])
                    if val > 0.01:
                        v_t.append(
                            {
                                "Dönem": t_no,
                                "İkinci Ömür Merkezi (l)": l,
                                "Pazar (s)": pazar_adlari[s],
                                "Batarya Tipi (b)": B[b],
                                "Satılan Hücre": round(val, 2),
                                "Satış Geliri ($)": round(val * P[s][b][t], 2),
                            }
                        )

        i1_t = [
            {"Dönem": t_no, "Toplama Merkezi (j)": j, "Batarya Tipi (b)": B[b], "Stok (Adet)": round(_val(I1[(j, b, t)]), 2)}
            for j in J for b in range(2) if _val(I1[(j, b, t)]) > 0.01
        ]
        i2_t = [
            {"Dönem": t_no, "İşleme Merkezi (k)": k, "Batarya Tipi (b)": B[b], "Stok (Adet)": round(_val(I2[(k, b, t)]), 2)}
            for k in K for b in range(2) if _val(I2[(k, b, t)]) > 0.01
        ]
        i3_t = [
            {"Dönem": t_no, "İşleme Merkezi (k)": k, "Batarya Tipi (b)": B[b], "Stok (Hücre)": round(_val(I3[(k, b, t)]), 2)}
            for k in K for b in range(2) if _val(I3[(k, b, t)]) > 0.01
        ]
        i4_t = [
            {"Dönem": t_no, "İkinci Ömür Merkezi (l)": l, "Batarya Tipi (b)": B[b], "Stok (Hücre)": round(_val(I4[(l, b, t)]), 2)}
            for l in L for b in range(2) if _val(I4[(l, b, t)]) > 0.01
        ]

        theta_t = [
            {"Dönem": t_no, "İkinci Ömür Merkezi (l)": l, "Batarya Tipi (b)": B[b], "İşlenen Ağırlık (kg)": round(_val(theta[(l, b, t)]), 2)}
            for l in L for b in range(2) if _val(theta[(l, b, t)]) > 0.01
        ]
        mu_t: List[Dict[str, Any]] = []
        for m in M:
            for b in range(2):
                val = _val(mu[(m, b, t)])
                if val > 0.01:
                    row = {
                        "Dönem": t_no,
                        "Geri Dönüşüm Merkezi (m)": m,
                        "Batarya Tipi (b)": B[b],
                        "Hücre Ağırlığı (kg)": round(val, 2),
                    }
                    mu_t.append(row)
                    tum_mu_rows.append(row)

        delta_t: List[Dict[str, Any]] = []
        for m in M:
            for n_idx, n_ad in enumerate(N):
                val = _val(delta[(m, n_idx, t)])
                if val > 0.01:
                    row = {
                        "Dönem": t_no,
                        "Geri Dönüşüm Merkezi (m)": m,
                        "Materyal (n)": n_ad,
                        "Geri Kazanılan Miktar (kg)": round(val, 2),
                        "Satış Geliri ($)": round(val * REV[n_idx][t], 2),
                    }
                    delta_t.append(row)
                    tum_delta_rows.append(row)

        donemler_cikti[t_no] = {
            "donem": t_no,
            "net_kar": round(net_kar_t, 2),
            "gelir": round(gelir_t, 2),
            "maliyet": round(maliyet_t, 2),
            "gelir_kalemleri": gelir_kalem_t,
            "maliyet_kalemleri": maliyet_kalem_t,
            "x1": x1_t,
            "x2": x2_t,
            "x3": x3_t,
            "x4": x4_t,
            "aktif_tesisler": {
                "x1": [j for j, v in x1_t.items() if v == 1],
                "x2": [k for k, v in x2_t.items() if v == 1],
                "x3": [l for l, v in x3_t.items() if v == 1],
                "x4": [m for m, v in x4_t.items() if v == 1],
            },
            "yeni_acilan_tesisler": {
                "x1": yeni_x1,
                "x2": yeni_x2,
                "x3": yeni_x3,
                "x4": yeni_x4,
            },
            "Z": z_t,
            "W1": w1_t,
            "W2": w2_t,
            "W3": w3_t,
            "W4": w4_t,
            "beta": beta_t,
            "V": v_t,
            "I1": i1_t,
            "I2": i2_t,
            "I3": i3_t,
            "I4": i4_t,
            "theta": theta_t,
            "mu": mu_t,
            "delta": delta_t,
        }

    toplam_gelir = sum(toplam_gelir_kalem.values())
    toplam_maliyet = sum(toplam_maliyet_kalem.values())
    toplam_net_kar = toplam_gelir - toplam_maliyet

    x_j_son = dict(donemler_cikti[5]["x1"])
    x_k_son = dict(donemler_cikti[5]["x2"])
    x_l_son = dict(donemler_cikti[5]["x3"])
    x_m_son = dict(donemler_cikti[5]["x4"])

    genel_ozet = {
        "donem_sayisi": len(T),
        "toplam_net_kar": round(toplam_net_kar, 2),
        "toplam_gelir": round(toplam_gelir, 2),
        "toplam_maliyet": round(toplam_maliyet, 2),
        "enflasyon_oranlari": list(YILLIK_ENFLASYON_ORANLARI),
        "enflasyon_carpanlari": list(tez["enflasyon_carpanlari"]),
        "gelir_kalemleri": {k: round(v, 2) for k, v in toplam_gelir_kalem.items()},
        "maliyet_kalemleri": {k: round(v, 2) for k, v in toplam_maliyet_kalem.items()},
        "acilan_tesisler": {
            "Toplama (x1)": [j for j, v in x_j_son.items() if v == 1],
            "İşleme (x2)": [k for k, v in x_k_son.items() if v == 1],
            "İkinci Ömür (x3)": [l for l, v in x_l_son.items() if v == 1],
            "Geri Dönüşüm (x4)": [m for m, v in x_m_son.items() if v == 1],
        },
    }

    birlesik_kalemler = {
        "Hammadde Satış Geliri (+)": round(toplam_gelir_kalem["Hammadde Satış Geliri"], 2),
        "İkinci Ömür Pazar Geliri (+)": round(toplam_gelir_kalem["İkinci Ömür Pazar Geliri"], 2),
        "Yıllık Eşdeğer Sabit Maliyetler (-)": -round(toplam_maliyet_kalem["Yıllık Eşdeğer Sabit Maliyetler"], 2),
        "Toplama Maliyeti (-)": -round(toplam_maliyet_kalem["Toplama Maliyeti"], 2),
        "İşleme Maliyeti (-)": -round(toplam_maliyet_kalem["İşleme Maliyeti"], 2),
        "İkinci Ömür İşlem Maliyeti (-)": -round(toplam_maliyet_kalem["İkinci Ömür İşlem Maliyeti"], 2),
        "Geri Dönüşüm İşlem Maliyeti (-)": -round(toplam_maliyet_kalem["Geri Dönüşüm İşlem Maliyeti"], 2),
        "Taşıma Maliyeti (-)": -round(toplam_maliyet_kalem["Taşıma Maliyeti"], 2),
        "Bertaraf Maliyeti (-)": -round(toplam_maliyet_kalem["Bertaraf Maliyeti"], 2),
        "Stok Tutma Maliyeti (-)": -round(toplam_maliyet_kalem["Stok Tutma Maliyeti"], 2),
    }

    return {
        "durum": durum,
        "uygun_cozum_bulundu": True,
        "sure_doldu": sure_doldu,
        "max_cpu_time": max_cpu_time,
        "cpu_suresi_sn": cpu_suresi_sn,
        "optimality_gap_yuzde": optimality_gap_yuzde,
        "uyari_mesaji": uyari_mesaji,
        "cozucu": cozucu_adi,
        "amac_tipi": "Maksimizasyon (Toplam Net Kâr)",
        "amac_degeri": round(toplam_net_kar, 2),
        "toplam_net_kar": round(toplam_net_kar, 2),
        "toplam_gelir": round(toplam_gelir, 2),
        "toplam_maliyet": round(toplam_maliyet, 2),
        "genel_ozet": genel_ozet,
        "donemler": donemler_cikti,
        "maliyet_kalemleri": birlesik_kalemler,
        "x_j": x_j_son,
        "x_k": x_k_son,
        "x_l": x_l_son,
        "x_m": x_m_son,
        "x_ij": sorted(tum_xij_set),
        "z_ijb": tum_z_rows,
        "W_jkb": tum_w1_rows,
        "beta_kb": tum_beta_rows,
        "W_kmb": tum_w3_rows,
        "W_klb": tum_w2_rows,
        "W_kb": tum_w4_rows,
        "theta_mb": tum_mu_rows,
        "theta_mn": tum_delta_rows,
    }
