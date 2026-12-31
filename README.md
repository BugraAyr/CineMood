<div align="center">

# 🎬 CineMood

### Ruh Hâline, Bağlama ve Zevkine Göre Kişiselleştirilmiş Hibrit Film & Dizi Öneri Sistemi

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Hybrid_ML-SVD_%2B_TF--IDF_%2B_MMR-8B5CF6?style=for-the-badge" alt="Hybrid ML" />
  <img src="https://img.shields.io/badge/PWA-Mobile_Ready-3DDC84?style=for-the-badge&logo=pwa&logoColor=white" alt="PWA" />
  <img src="https://img.shields.io/badge/UI-TR_%7C_EN-EC4899?style=for-the-badge" alt="TR / EN" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT_(Code_Only)-10B981?style=for-the-badge" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/Data_%26_APIs-Non--Commercial-F59E0B?style=for-the-badge" alt="Non-Commercial" />
</p>

<p>
  <strong>Letterboxd</strong> profilini ve uygulama içi dizi puanlarını; o anki <strong>ruh hâlin</strong>, <strong>günün saati</strong>, <strong>mevsim</strong>, <strong>anlık hava durumu</strong>, <strong>izlediğin ekran</strong> ve <strong>kiminle izlediğin</strong> ile birleştirerek <em>açıklanabilir</em> öneriler üreten uçtan uca öneri motoru.
</p>

<p>
  <a href="#-öne-çıkan-özellikler">Özellikler</a> •
  <a href="#-öneri-motoru-nasıl-çalışır">Algoritma</a> •
  <a href="#-hızlı-kurulum">Kurulum</a> •
  <a href="#-ücretsiz-tmdb-api-anahtarı-alma">TMDB API</a> •
  <a href="#-mobil-pwa">Mobil (PWA)</a> •
  <a href="#-bulut-kurulumu-hugging-face-spaces">Bulut</a> •
  <a href="#-akademik-benchmark">Benchmark</a> •
  <a href="#-veri-kaynakları-ve-kullanım-şartları">Atıflar</a> •
  <a href="#lisans">Lisans</a>
</p>

</div>

---

## ✨ Öne Çıkan Özellikler

| Kategori | Neler Sunuyor? |
|---|---|
| ✨ **Serbest Metin AI İstek Kutusu (LLM)** | *"Yılbaşı gecesi karlı havada sıcak filmler"*, *"Ocean's Eleven gibi soygun filmleri"* veya *"Interstellar gibi ama 2 saatten kısa"* gibi doğal dil isteklerini anlar. **Google Gemini API** (`gemini-flash-lite-latest`), bilgisayarındaki **LM Studio / Ollama** yerel modelleri, **OpenAI**, **Groq** ya da anahtarsız yerleşik akıllı mod ile çalışır; arayüzdeki **⚙ AI Ayarları** panelinden tek tıkla bağlanır. |
| 🎭 **24 Ruh Hâli & İzleme Tarzı** | Komik, **Kara Mizah**, İyi Hisset, **Sıcak & Samimi**, Rahat, Romantik, Duygusal, **Ağlamak İçin**, Nostaljik, **İlham & Başarı**, Düşündürücü, **Beyin Yakan**, Gizem & Sürpriz, **Psikolojik Gerilim**, **Suç & Soygun**, Gerilim & İntikam, Aksiyon & Macera, **Hayatta Kalma**, **Bilim Kurgu & Uzay**, **Fantastik Evren**, **Gerçek Hikâye**, **Destansı & Savaş**, Korku, Fark Etmez — üstelik **"Moduma eşlik et"** veya **"Modumu değiştir"** seçimiyle. |
| 🌦️ **Canlı Bağlam Farkındalığı** | Günün dilimi, hafta içi/sonu, mevsim, **anlık hava durumu** (Open-Meteo, konum veya şehir), cihaz türü *(telefon / tablet / bilgisayar / TV)* ve eşlikçi *(tek / partner / arkadaş / aile)*. |
| 🎞️ **Otomatik Letterboxd & Dizi Profili** | Letterboxd kullanıcı adıyla hızlı bağlantı (resmi RSS), **açılışta otomatik senkronizasyon** + ana sayfada tek tıkla **`↻ Yenile`** butonu ve tam geçmiş & watchlist için **ZIP/CSV dışa aktarım** yükleme. Diziler için CSV yükleme veya uygulama içi puanlama & izleme listesi. |
| 💑 **Birlikte İzle (Watch Together)** | İki farklı Letterboxd profilini birleştirerek ikinizin de izlemediği, ortak zevkinize uyan filmleri öne çıkarır. |
| 💎 **Keşif Modu & "Farklı Öner"** | *Popüler*, *Dengeli* veya *Gizli Hazineler* modu; sağ alttaki **Farklı öner** butonu gösterilenleri dışlayarak her tıkta taze bir karışım sunar. |
| 📺 **Platform, Oyuncu & Yönetmen Filtreleri** | **İzlemek istediğin oyuncuları veya yönetmeni** seçme *(✨ Bana özel öner veya 🎞️ Tüm filmleri/dizileri filmografi modu + 4'lü sıralama)* + Netflix, Prime Video, Disney+, HBO Max, tabii, TOD, Exxen, GAİN, TV+, BluTV… + süre (kısa film dahil), tür dahil/hariç, ülke, yıl aralığı, minimum puan ve **"Sadece watchlist'imden öner"**. |
| 🎬 **Zengin Detay Ekranı** | YouTube fragmanı, oyuncular, yönetmen, konu, TMDB / IMDb / MovieLens *(+ opsiyonel Rotten Tomatoes & Metacritic)* puanları, **nereden izlenir** (JustWatch), sezon/bölüm takibi. |
| 💡 **Açıklanabilir Öneriler** | Her öneri neden seçildiğini anlatır: *"Blade Runner'ı sevdiğin için"*, *"Sevdiğin yönetmen"*, *"Watchlist'inde"*, *"Yağmurlu güne yakışır"*, *"Gizli hazine"*… |
| 📊 **Kişisel İstatistikler** | İzleme geçmişi, puan dağılımı, en çok izlenen ve en yüksek puan verilen türler, dönem grafikleri. |
| 📱 **Modern Koyu Tema & PWA** | Sıfır build gerektiren hızlı vanilla JS arayüzü, **TR / EN** dil desteği ve telefona kurulabilir **PWA** desteği. |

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
| `LLM_PROVIDER` | ➖ Opsiyonel | Doğal dil arama sağlayıcısı: `gemini`, `ollama`, `openai` *(LM Studio dâhil)*, `groq` *(arayüzdeki ⚙ panelinden de ayarlanır)* |
| `GEMINI_API_KEY` / `GEMINI_MODEL` | ➖ Opsiyonel | Ücretsiz Google Gemini API anahtarı ([aistudio.google.com/apikey](https://aistudio.google.com/apikey) · varsayılan `gemini-flash-lite-latest`) |
| `OLLAMA_MODEL` / `OLLAMA_URL` | ➖ Opsiyonel | Yerel Ollama modeli (örn. `llama3.2`, `qwen2.5:7b` · varsayılan `http://127.0.0.1:11434`) |
| `OPENAI_BASE_URL` / `OPENAI_MODEL` | ➖ Opsiyonel | OpenAI veya yerel **LM Studio** (`http://127.0.0.1:1234/v1`) sunucusu |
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

## 📱 Mobil (PWA)

<details>
<summary><strong>📲 Telefonda PWA (Ana Ekrana Ekle) olarak kullanma adımları</strong></summary>

1. `.env` dosyasına `HOST=0.0.0.0` ekle ve `python run.py` ile başlat *(Windows Güvenlik Duvarı sorarsa özel ağlarda izin ver)*.
2. Bilgisayarın yerel IP adresini öğren (`ipconfig` → *IPv4 Address*, ör. `192.168.1.20`).
3. Aynı Wi-Fi'daki telefonunda tarayıcıdan `http://192.168.1.20:8000` adresini aç.
4. Tarayıcı menüsünden **Ana ekrana ekle** seçerek uygulama gibi kullan.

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
├── deploy/huggingface/      # Hugging Face Spaces Docker dağıtım dosyaları
├── src/                     # Veri setleri + karşılaştırma için eski Gradio prototipi & benchmarklar
├── run.py                   # Uygulama başlatıcı (--open desteğiyle)
├── .env.example             # Örnek yapılandırma şablonu (gerçek .env git'te tutulmaz)
├── requirements.txt         # Python bağımlılıkları
├── LICENSE                  # Kaynak kodu için resmi MIT Lisansı
└── NOTICE                   # Marka hakları, üçüncü taraf ticari markalar ve veri seti yasal bildirimi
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

<a id="lisans"></a>

## ⚖️ Lisans, Marka Hakları ve Yasal Uyarı

Telif Hakkı / Copyright © 2025–2026 **Buğra Ayrancı**.  
Bu deponun hukuki statüsü; **özgün kaynak kodu**, **proje markası**, **üçüncü taraf ticari markalar** ve **veri setleri / API'ler** açısından aşağıda açıkça ayrılmıştır (tam metinler için bkz. [`LICENSE`](LICENSE) ve [`NOTICE`](NOTICE)):

### 1. Kaynak Kod Lisansı — [MIT License](LICENSE)
Bu depoda yazar tarafından geliştirilen **özgün yazılım kaynak kodları** [MIT Lisansı](LICENSE) kapsamında lisanslanmıştır. Yukarıdaki telif hakkı bildiriminin ve lisans metninin tüm kopyalarda korunması koşuluyla kaynak kodu inceleyebilir, değiştirebilir, çatallayabilir (*fork*) ve dağıtabilirsiniz.

### 2. Proje Adı ve Marka Hakları (`CineMood`)
MIT Lisansı yalnızca kaynak kod üzerinde telif izni sağlar; **hiçbir şekilde ticari marka (*trademark*), hizmet markası veya resmi onay (*endorsement*) hakkı devretmez**:
- **`CineMood`** proje adı, marka kimliği, özgün logo/ikon tasarımları (`frontend/assets/icon.svg`, `cinemood.ico`) ve yazarın adı (**Buğra Ayrancı**) üzerindeki isim ve marka hakları saklıdır.
- Çatallanan (*fork*) kopyalar veya değiştirilmiş/ticari türev çalışmalar; yazarın önceden yazılı izni olmaksızın resmi **CineMood** ürünüymüş gibi sunulamaz, bu ad ve logoyla ticari olarak pazarlanamaz ya da yazar tarafından onaylanmış izlenimi verecek biçimde adlandırılamaz.

### 3. Üçüncü Taraf Ticari Markalar ve Bağımsızlık Beyanı
Kod tabanında, arayüz filtrelerinde veya dokümantasyonda geçen tüm üçüncü taraf servis, veri sağlayıcı ve dijital yayın platformu isimleri ile işaretleri ilgili hak sahiplerinin tescilli ticari markalarıdır:
- **Veri & Platform Servisleri:** *TMDB (The Movie Database), IMDb, Letterboxd, JustWatch, MovieLens (GroupLens Research / University of Minnesota), Open-Meteo, YouTube.*
- **Yayın Platformu Filtre İsimleri:** *Netflix, Amazon Prime Video, Disney+, Max / HBO Max, Apple TV+, MUBI, BluTV, Exxen, GAİN, TOD, tabii, TV+* ve adı geçen diğer platformlar.

Bu isimler yalnızca **bilgilendirme, akademik referans ve API/filtreleme uyumluluğunu tanımlama (*nominative fair use*)** amacıyla kullanılmıştır. **CineMood** tamamen bağımsız bir projedir; adı geçen kurum veya markalarla herhangi bir resmi ortaklığı, bağlılığı, sponsorluğu veya sertifikasyonu **bulunmamaktadır**.

### 4. Veri Setleri ve Harici API Kısıtlamaları
Depoda akademik/eğitim amaçlı tekrarlanabilirlik için yer alan üçüncü taraf veri setleri (`src/*.csv` altındaki *MovieLens*, *DePaul bağlamsal öneri veri seti*, *TMDB/Kaggle meta verileri*) ile uygulamanın bağlandığı harici servisler **MIT Lisansı kapsamında yeniden lisanslanmamıştır**. Söz konusu veri setleri ve API yanıtları, ilgili hak sahiplerinin **ticari olmayan (*non-commercial*) / akademik / kişisel kullanım şartlarına** tabidir; ticari bir üründe kullanılmaları durumunda ilgili sağlayıcılardan ayrıca ticari lisans alınması veya bu verilerin projeden çıkarılması gerekir.

### 5. Garanti ve Sorumluluk Reddi (*AS IS*)
Bu yazılım, satılabilirlik, belirli bir amaca uygunluk ve ihlal etmeme garantileri dâhil olmak üzere açık veya zımni **hiçbir garanti verilmeksizin "OLDUĞU GİBİ" (*AS IS*)** sunulmaktadır. Yazılımı kendi ortamında çalıştıran, sunucuya dağıtan veya kendi API anahtarlarıyla kullanan kişiler; ilgili üçüncü taraf platformların kullanım koşullarına (*Terms of Service*) ve yürürlükteki mevzuata uyumdan münhasıran kendileri sorumludur.

