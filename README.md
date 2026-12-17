<div align="center">

# 🎬 CineMood

### Ruh Hâline, Bağlama ve Zevkine Göre Kişiselleştirilmiş Hibrit Film & Dizi Öneri Sistemi

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Hybrid_ML-SVD_%2B_TF--IDF_%2B_MMR-8B5CF6?style=for-the-badge" alt="Hybrid ML" />
  <img src="https://img.shields.io/badge/PWA_%26_Android-APK_Ready-3DDC84?style=for-the-badge&logo=android&logoColor=white" alt="Android & PWA" />
  <img src="https://img.shields.io/badge/UI-TR_%7C_EN-EC4899?style=for-the-badge" alt="TR / EN" />
  <img src="https://img.shields.io/badge/Usage-Personal_%2F_Non--Commercial-F59E0B?style=for-the-badge" alt="Non-Commercial" />
</p>

<p>
  <strong>Letterboxd</strong> profilini ve uygulama içi dizi puanlarını; o anki <strong>ruh hâlin</strong>, <strong>günün saati</strong>, <strong>mevsim</strong>, <strong>anlık hava durumu</strong>, <strong>izlediğin ekran</strong> ve <strong>kiminle izlediğin</strong> ile birleştirerek <em>açıklanabilir</em> öneriler üreten uçtan uca öneri motoru.
</p>

<p>
  <a href="#-öne-çıkan-özellikler">Özellikler</a> •
  <a href="#-öneri-motoru-nasıl-çalışır">Algoritma</a> •
  <a href="#-hızlı-kurulum">Kurulum</a> •
  <a href="#-ücretsiz-tmdb-api-anahtarı-alma">TMDB API</a> •
  <a href="#-mobil-android-apk--pwa">Mobil & APK</a> •
  <a href="#-bulut-kurulumu-hugging-face-spaces">Bulut</a> •
  <a href="#-akademik-benchmark">Benchmark</a> •
  <a href="#-veri-kaynakları-ve-kullanım-şartları">Atıflar</a>
</p>

</div>

---

## ✨ Öne Çıkan Özellikler

| Kategori | Neler Sunuyor? |
|---|---|
| 🎭 **13 Ruh Hâli & Strateji** | Eğlenceli, mutlu, hüzünlü, romantik, heyecanlı, gerilim, rahat, düşündürücü, nostaljik, stresli, sıkılmış, öfkeli, maceracı — üstelik **"Moduma eşlik et"** veya **"Modumu değiştir"** seçimiyle. |
| 🌦️ **Canlı Bağlam Farkındalığı** | Günün dilimi, hafta içi/sonu, mevsim, **anlık hava durumu** (Open-Meteo, konum veya şehir), cihaz türü *(telefon / tablet / bilgisayar / TV)* ve eşlikçi *(tek / partner / arkadaş / aile)*. |
| 🎞️ **Letterboxd & Dizi Profili** | Letterboxd kullanıcı adıyla hızlı bağlantı (resmi RSS) + tam geçmiş & watchlist için **ZIP/CSV dışa aktarım** yükleme. Diziler için CSV yükleme veya uygulama içi puanlama & izleme listesi. |
| 💑 **Birlikte İzle (Watch Together)** | İki farklı Letterboxd profilini birleştirerek ikinizin de izlemediği, ortak zevkinize uyan filmleri öne çıkarır. |
| 💎 **Keşif Modu & "Farklı Öner"** | *Popüler*, *Dengeli* veya *Gizli Hazineler* modu; sağ alttaki **Farklı öner** butonu gösterilenleri dışlayarak her tıkta taze bir karışım sunar. |
| 📺 **Platform & Detaylı Filtreler** | Netflix, Prime Video, Disney+, HBO Max, tabii, TOD, Exxen, GAİN, TV+, BluTV… + süre (kısa film dahil), tür dahil/hariç, ülke, yıl aralığı, minimum puan ve **"Sadece watchlist'imden öner"**. |
| 🎬 **Zengin Detay Ekranı** | YouTube fragmanı, oyuncular, yönetmen, konu, TMDB / IMDb / MovieLens *(+ opsiyonel Rotten Tomatoes & Metacritic)* puanları, **nereden izlenir** (JustWatch), sezon/bölüm takibi. |
| 💡 **Açıklanabilir Öneriler** | Her öneri neden seçildiğini anlatır: *"Blade Runner'ı sevdiğin için"*, *"Sevdiğin yönetmen"*, *"Watchlist'inde"*, *"Yağmurlu güne yakışır"*, *"Gizli hazine"*… |
| 📊 **Kişisel İstatistikler** | İzleme geçmişi, puan dağılımı, en çok izlenen ve en yüksek puan verilen türler, dönem grafikleri. |
| 📱 **Modern Koyu Tema, PWA & APK** | Sıfır build gerektiren hızlı vanilla JS arayüzü, **TR / EN** dil desteği, PWA desteği ve hazır **Android APK** kabuğu. |

---

## 🧠 Öneri Motoru Nasıl Çalışır?

CineMood, yalnızca tek bir modele bağlı kalmaz; **işbirlikçi filtreleme (SVD)**, **içerik tabanlı benzerlik (TF-IDF)**, **TMDB graf sinyalleri** ve **bağlamsal kuralları** birleştiren çok aşamalı bir hibrit boru hattı kullanır:

```mermaid
flowchart LR
    A["👤 Kullanıcı Profili<br/>(Letterboxd / CSV / Demo)"] --> B["🎯 Aday Havuzu<br/>MovieLens + TMDB Önerileri<br/>Keşif + Trendler + Watchlist"]
    B --> C["⚙️ Hibrit Skorlama<br/>SVD Fold-In + TF-IDF<br/>TMDB Sinyali + Kalite + Popülerlik"]
    D["🌦️ Bağlam Motoru<br/>Ruh Hâli + Saat + Mevsim<br/>Hava Durumu + Cihaz + Eşlikçi"] --> E["✨ Bağlam Çarpanı<br/>Anket Öncülleri + DePaul<br/>+ Cihaz-Süre Bayes Önceliği"]
    C --> E
    E --> F["🎲 MMR Çeşitlilik<br/>+ Watchlist & Yönetmen Bonusu<br/>+ Açıklama Üretimi"]
    F --> G["🎬 Kişiselleştirilmiş<br/>Açıklanabilir Öneriler"]
```

### Skorlama Özeti
- **Hibrit Taban Skor (yüzdelik normalize):**
  `w_cf · SVD + w_cb · TF-IDF + 0.15 · TMDB Sinyali + 0.15 · Bayes Kalite + 0.05 · Popülerlik`
- **Uyarlanabilir Soğuk Başlangıç:** Katalogda eşleşen puan sayısı azsa içerik ağırlığı (`w_cb`) artar; puan sayısı arttıkça SVD ağırlığı (`w_cf`) devreye girer.
- **Hızlı SVD Fold-In:** Yeni bir Letterboxd kullanıcısı bağlandığında tüm model yeniden eğitilmeden ridge regresyon ile kullanıcı vektörü anında hesaplanır.
- **Bağlam & Çeşitlilik:** Anket öncülleri, DePaul bağlamsal veri seti öğrenicisi, cihaz-süre Bayes önceliği ve **Maximal Marginal Relevance (MMR)** ile hem moduna uygun hem de birbirini tekrar etmeyen sonuçlar üretilir.

---

## 🚀 Hızlı Kurulum

> **Gereksinimler:** Python 3.10+ ve ücretsiz bir [TMDB API anahtarı](https://www.themoviedb.org/settings/api).

```bash
git clone https://github.com/BugraAyr/Recommender-Systems.git
cd Recommender-Systems

python -m venv venv
venv\Scripts\activate            # macOS / Linux: source venv/bin/activate

pip install -r requirements.txt
copy .env.example .env           # macOS / Linux: cp .env.example .env
# .env dosyasına kendi TMDB_API_KEY=... değerini ekle

python run.py
```

Ardından tarayıcıda **[http://127.0.0.1:8000](http://127.0.0.1:8000)** adresini aç.

> 💡 **Windows notu:** `scikit-surprise` derleme hatası verirse [Visual C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) kurabilir veya `conda install -c conda-forge scikit-surprise` kullanabilirsin.

### 🪟 Windows'ta Tek Tıkla Başlatma
- **`CineMood.bat`**: Çift tıkladığında sunucuyu (`venv` varsa otomatik kullanarak) başlatır ve hazır olunca tarayıcıyı kendiliğinden açar.
- **`Masaustu-Kisayolu-Olustur.bat`**: Bir kez çalıştırıldığında masaüstüne CineMood simgesi ekler.

---

## 🔑 Ücretsiz TMDB API Anahtarı Alma

Bu repo **hiçbir kişisel API anahtarı içermez**; herkes kendi ücretsiz TMDB anahtarıyla çalıştırır:

1. [themoviedb.org/settings/api](https://www.themoviedb.org/settings/api) sayfasına girip ücretsiz hesap oluştur ve **API Key (v3)** al *(Developer / kişisel kullanım)*.
2. Anahtarını **iki kolay yoldan biriyle** ekle:
   - **Yol 1 — `.env` dosyası:** `.env.example` dosyasını `.env` olarak kopyalayıp `TMDB_API_KEY=senin_anahtarin` satırını doldur.
   - **Yol 2 — Uygulama içi kurulum çubuğu:** `.env` oluşturmadan `python run.py` ile başlatırsan arayüzün üstünde çıkan kurulum çubuğuna anahtarını yapıştırıp **Kaydet** demen yeterli *(yerel `.env` dosyasına otomatik kaydedilir)*.

> Anahtar girilmezse uygulama yerel MovieLens veri setiyle çevrimdışı modda çalışır *(posterler, fragmanlar, diziler ve güncel filmler devre dışı olur)*.

### Opsiyonel `.env` Ayarları

| Değişken | Zorunlu | Açıklama |
|---|---|---|
| `TMDB_API_KEY` | ✅ Önerilen | Ücretsiz TMDB v3 API anahtarı |
| `OMDB_API_KEY` | ➖ Opsiyonel | Rotten Tomatoes & Metacritic puanları ([omdbapi.com](https://www.omdbapi.com/apikey.aspx)) |
| `DEFAULT_REGION` | ➖ Opsiyonel | "Nereden izlenir" bölgesi (varsayılan `TR`) |
| `DOWNLOAD_IMDB_RATINGS` | ➖ Opsiyonel | Resmi IMDb puan veri setini otomatik indirir (`1` / `0`) |
| `HOST` / `PORT` | ➖ Opsiyonel | Aynı Wi-Fi'daki telefondan erişim için `HOST=0.0.0.0` |
| `APP_PASSWORD` | ➖ Opsiyonel | İnternete açık sunucularda erişim şifresi |

---

## 🎞️ Letterboxd & Dizi Geçmişi

- **Letterboxd (Hızlı):** Keşfet sayfasında kullanıcı adını yaz → son ~50 günlük girişin resmi RSS üzerinden hemen gelir.
- **Letterboxd (Tam Geçmiş + Watchlist):** `letterboxd.com → Settings → Data → Export your data` → inen ZIP dosyasını uygulama içine sürükleyip bırak.
- **Diziler:** İzlediğin dizileri CSV olarak yükleyebilir ya da herhangi bir diziyi açıp **İzledim + puan** vererek profilini doğrudan uygulama içinde oluşturabilirsin.

---

## 📱 Mobil (Android APK & PWA)

<details>
<summary><strong>📲 Telefonda PWA veya Android APK olarak kullanma adımları</strong></summary>

### PWA (Android & iOS)
1. `.env` dosyasına `HOST=0.0.0.0` ekle ve `python run.py` ile başlat.
2. Telefonunda bilgisayarın yerel IP'sini aç *(ör. `http://192.168.1.20:8000`)*.
3. Tarayıcı menüsünden **Ana ekrana ekle** seç.

### Android Uygulaması (`android/CineMood.apk`)
`android/CineMood.apk` dosyasını telefona aktarıp kur *(Bilinmeyen kaynaklara izin ver)*. Uygulama, bilgisayarında veya bulutta çalışan CineMood sunucuna bağlanan hafif bir WebView kabuğudur:
1. Bilgisayarda `.env` içine `HOST=0.0.0.0` yazıp `python run.py` başlat *(Güvenlik Duvarı sorarsa özel ağlarda izin ver)*.
2. `ipconfig` komutuyla yerel IPv4 adresini öğren *(ör. `192.168.1.20`)*.
3. Aynı Wi-Fi'dayken uygulamada `192.168.1.20:8000` yaz → **Bağlan**.

APK'yı kaynaktan yeniden derlemek için (Linux):
```bash
sudo apt install aapt apksigner zipalign dalvik-exchange android-sdk-platform-23
bash android/build.sh
```

</details>

---

## ☁️ Bulut Kurulumu (Hugging Face Spaces)

<details>
<summary><strong>🐳 Ücretsiz Docker tabanlı Hugging Face Space'e dağıtma</strong></summary>

Bilgisayarın kapalıyken de telefonundan erişmek için `deploy/huggingface/` altındaki Docker paketini kullanabilirsin:
1. `bash deploy/huggingface/build_package.sh` ile `deploy/huggingface/space/` paketini oluştur.
2. Hugging Face üzerinde **Docker SDK** seçili bir Space aç ve klasör içeriğini yükle.
3. Space ayarlarında (**Settings → Variables and secrets**) şu gizli değişkenleri ekle:
   - `TMDB_API_KEY` *(zorunlu)*
   - `APP_PASSWORD` *(zorunlu — Space'i şifreyle korur)*
   - `HF_TOKEN` + `PROFILE_REPO` *(opsiyonel — profillerin yeniden başlatmalarda kaybolmaması için özel dataset reposu)*

</details>

---

## 🗂️ Proje Yapısı

```text
├── backend/
│   ├── main.py              # FastAPI REST API + statik web/PWA sunucusu
│   ├── config.py            # .env ve ortam değişkeni yönetimi
│   ├── engine.py            # Katalog (MovieLens ⨝ TMDB meta ⨝ keywords), TF-IDF, SVD + fold-in
│   ├── recommender.py       # Film öneri servisi: aday havuzu, hibrit skor, bağlam, MMR, açıklamalar
│   ├── tv.py                # Dizi öneri servisi (içerik + TMDB grafı + bağlam)
│   ├── context.py           # Ruh hâli kuralları, anket öncülleri, DePaul öğrenicisi, Bayes öncelikleri
│   ├── filters.py           # Süre / tür / ülke / yıl / puan / platform filtreleri
│   ├── letterboxd.py        # Resmi RSS + ZIP/CSV dışa aktarım ayrıştırıcısı
│   ├── tmdb.py              # Asenkron, 7 günlük disk önbellekli TMDB v3 istemcisi
│   ├── external_ratings.py  # Resmi IMDb veri seti + opsiyonel OMDb istemcisi
│   ├── weather.py           # Open-Meteo anlık hava durumu istemcisi
│   └── storage.py           # Opsiyonel bulut profil yedekleme (HF Datasets)
├── frontend/                # Vanilla JS tek sayfa web uygulaması + PWA manifest & service worker
├── android/                 # Hafif Android WebView kabuğu + derleme betiği
├── deploy/huggingface/      # Hugging Face Spaces Docker dağıtım dosyaları
├── src/                     # Veri setleri + karşılaştırma için eski Gradio prototipi & benchmarklar
├── run.py                   # Uygulama başlatıcı (--open desteğiyle)
├── .env.example             # Örnek yapılandırma şablonu (gerçek .env git'te tutulmaz)
└── requirements.txt         # Python bağımlılıkları
```

---

## 📈 Akademik Benchmark

Eski Gradio prototipi (`src/app.py`), hibrit çekirdek (`src/hybrid.py`) ve değerlendirme deneyleri (`src/benchmark.py`) karşılaştırma amacıyla repoda korunmuştur.

<details>
<summary><strong>📊 Değerlendirme Grafiklerini Göster (Ranking Quality, ROC, Diversity, Error)</strong></summary>

| Sıralama Kalitesi | ROC Eğrisi |
|---|---|
| ![Ranking Quality](src/benchmark_result/exp2_ranking_quality.png) | ![ROC Curve](src/benchmark_result/benchmark_roc_curve.png) |

| Çeşitlilik (Diversity) | Hata Analizi (RMSE / MAE) |
|---|---|
| ![Diversity](src/benchmark_result/benchmark_diversity.png) | ![Errors](src/benchmark_result/benchmark_errors.png) |

</details>

---

## 📜 Veri Kaynakları ve Kullanım Şartları

> **⚠️ Ticari Olmayan Kullanım Bildirimi:** Bu proje **kişisel ve eğitim/ders amaçlı, tamamen ticari olmayan (non-commercial)** bir projedir; reklam, ücretli abonelik veya veri satışı içermez. Kendi kopyanı çalıştırırken ilgili API ve veri setlerinin ticari olmayan kullanım koşullarına uyman gerekir.

| Kaynak | Kullanım Alanı | Lisans / Atıf Notu |
|---|---|---|
| **TMDB** | Meta veri, poster, fragman, oyuncular, öneriler, keşif | *This product uses the TMDB API but is not endorsed or certified by TMDB.* Atıf arayüz altbilgisinde yer alır. |
| **JustWatch** *(TMDB üzerinden)* | Nereden izlenir (platform bilgisi) | Arayüzde JustWatch atfı bulunur. |
| **IMDb** | `title.ratings.tsv.gz` resmi puan veri seti | *Information courtesy of IMDb (https://www.imdb.com). Used with permission.* Yalnızca kişisel/ticari olmayan kullanım. |
| **MovieLens** | Film puanları (SVD eğitimi) | GroupLens Research, University of Minnesota. Ticari olmayan araştırma/eğitim kullanımı. |
| **Letterboxd** | Resmi herkese açık RSS + kullanıcının kendi dışa aktarımı | HTML kazıma (scraping) **yapılmaz**. Letterboxd ile resmi bağlantısı yoktur. |
| **Open-Meteo** | Anlık hava durumu (konum/şehir) | Ücretsiz, anahtarsız, ticari olmayan kullanım — *Weather data by Open-Meteo.com (CC BY 4.0)*. |
| **YouTube** | Fragman oynatıcı (`youtube-nocookie`) | Standart gömülü oynatıcı. |

---

<div align="center">
  <sub>🔐 <strong>Güvenlik Notu:</strong> API anahtarları hiçbir zaman kaynak koda yazılmaz; yalnızca <code>.gitignore</code> ile korunan yerel <code>.env</code> dosyasında saklanır.</sub>
</div>
