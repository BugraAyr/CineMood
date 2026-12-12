# 🎬 CineMood — Ruh hâline ve bağlama göre film & dizi önerisi

Recommender Systems dersi için hazırlanmış, **kişisel ve ticari olmayan** bir hibrit öneri sistemi.
Letterboxd (filmler) ve Serializd (diziler) profilini, o anki ruh hâlini, günü/saati, mevsimi,
izlediğin cihazı ve kiminle izlediğini birlikte değerlendirir.

## Özellikler

- **Letterboxd bağlantısı** — kullanıcı adıyla (resmi RSS) + Letterboxd veri dışa aktarımı (ZIP/CSV: puanlar, günlük, izlenenler, beğeniler, **watchlist**)
- **Serializd bağlantısı (diziler)** — herkese açık profil (günlük, izlenenler, watchlist) + uygulama içinden dizi puanlama
- **13 ruh hâli**, "moduma eşlik et / modumu değiştir" stratejisi
- **Bağlam**: gün dilimi, hafta içi/sonu, mevsim, **anlık hava durumu** (Open-Meteo, konum ya da şehir), cihaz (telefon/tablet/PC/TV), kiminle
- **Keşif modu**: Popüler / Dengeli / Gizli hazineler; **"Farklı öner"** butonu (sağ altta hep görünür) her seferinde gösterilenleri dışlayıp yeni bir karışım getirir
- **Platformlar**: Netflix, Amazon Prime Video, Disney+, HBO Max, tabii, beIN CONNECT, TOD, Exxen, GAİN, TV+, BluTV… (bölgede hangileri varsa; filmler ve diziler için)
- **Sadece watchlist'imden öner**, sevdiğin yönetmenlerin filmleri öne çıkar, "İlgilenmiyorum" dediklerine benzeyenler geri düşer
- **Filtreler**: süre (kısa film dahil), tür dahil/hariç, ülke, yıl aralığı, min. puan
- **Detay ekranı**: fragman (YouTube), oyuncular, yönetmen, konu, türler, etiketler, TMDB / IMDb / MovieLens (+ ops. Rotten Tomatoes, Metacritic) puanları, **nereden izlenir** (abonelik/kirala/satın al – JustWatch verisi), sezonlar, sıradaki bölüm
- **Açıklanabilir öneriler** ("Blade Runner'ı sevdiğin için", "Watchlist'inde", "Moduna uygun"…)
- **Profil sayfası**: izleme geçmişi, watchlist, puan dağılımı, en çok izlenen / en sevilen türler, dönemler
- **TR / EN** arayüz, modern koyu tema, mobil uyumlu, **PWA** (telefona "Ana ekrana ekle" ile uygulama gibi kurulur)

## Kurulum

```bash
cd Codes
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env           # macOS/Linux: cp .env.example .env
# .env içine TMDB_API_KEY=... yaz
python run.py
```

Tarayıcıda **http://127.0.0.1:8000** aç.

### Kolay başlatma (Windows)
- **`CineMood.bat`**'a çift tıkla: sunucu başlar, hazır olunca tarayıcı kendiliğinden açılır. Zaten açıksa sadece tarayıcıyı açar. Kapatmak için siyah pencereyi kapat.
- **`Masaustu-Kisayolu-Olustur.bat`**'ı bir kez çalıştır: masaüstüne CineMood simgesi eklenir, sonra sadece ona çift tıklarsın.

> `scikit-surprise` Windows'ta derleme hatası verirse: Visual C++ Build Tools kur
> ya da `conda install -c conda-forge scikit-surprise`.

### Telefonda kullanmak
`.env` içine `HOST=0.0.0.0` ekle, bilgisayarın yerel IP'sini telefonda aç
(ör. `http://192.168.1.20:8000`) ve tarayıcı menüsünden **Ana ekrana ekle** de.
API (`/api/...`) tamamen JSON olduğu için ileride Flutter / React Native bir mobil uygulama
aynı backend'i değiştirmeden kullanabilir.

## 📱 Android uygulaması (APK)

`android/CineMood.apk` dosyasını telefona at ve kur (Ayarlar → "Bilinmeyen kaynaklardan yüklemeye izin ver").
Uygulama, bilgisayarında çalışan CineMood sunucusuna bağlanan hafif bir kabuktur (tüm öneri motoru bilgisayarda çalışır):

1. Bilgisayarda `.env` dosyasına `HOST=0.0.0.0` ekle ve `python run.py` ile başlat.
   (Windows Güvenlik Duvarı sorarsa "Özel ağlarda izin ver" de.)
2. Bilgisayarın yerel IP'sini bul: `ipconfig` → *IPv4 Address* (ör. `192.168.1.20`).
3. Telefon aynı Wi-Fi'dayken uygulamayı aç, `192.168.1.20:8000` yaz → **Bağlan**.
4. Adresi sonra değiştirmek için sağ üstteki ⚙ butonu.

Uygulamada fragmanlar tam ekran oynar, Letterboxd ZIP'ini telefondan yükleyebilirsin, Letterboxd/IMDb linkleri kendi uygulamalarında açılır.
Her yerden kullanmak istersen backend'i ücretsiz bir sunucuya (Render, Fly.io, bir Raspberry Pi…) koyup o adresi girebilirsin.

APK'yı yeniden derlemek için (Linux): `sudo apt install aapt apksigner zipalign dalvik-exchange android-sdk-platform-23` → `android/build.sh`.
Kaynak: `android/src/.../MainActivity.java` (WebView kabuğu), `android/assets/setup.html` (sunucu ayar ekranı).

## Letterboxd'u bağlama
1. **Hızlı:** Keşfet sayfasında kullanıcı adını yaz → son ~50 günlük girişin (puan, beğeni) gelir.
   Letterboxd'un herkese açık RSS akışı sadece son ~50 girişi verir; **tüm filmlerin için 2. adım şart.**
2. **Tam geçmiş + watchlist:** letterboxd.com → *Settings → Data → Export your data* → inen ZIP'i
   "Dışa aktarım ZIP / CSV yükle" alanına sürükle. (Sadece watchlist için Watchlist sayfasındaki *Export* CSV'si de olur.)

## Serializd'i bağlama
Diziler sayfasında Serializd kullanıcı adını yaz. Profilinin herkese açık olması gerekir.
Hesabın yoksa ya da bağlantı çalışmazsa bir diziyi açıp **İzledim** + yıldız puanı ver; öneriler buna göre kişiselleşir.

## Mimari

```
backend/
  main.py             FastAPI – REST API + web arayüzünü sunar
  engine.py           Katalog (MovieLens ⨝ TMDB meta ⨝ keywords), TF-IDF içerik modeli, SVD + fold-in
  recommender.py      Film öneri servisi: aday havuzu, hibrit skor, bağlam, MMR, açıklamalar, detaylar
  tv.py               Dizi öneri servisi (içerik + TMDB item-item grafiği + bağlam)
  context.py          Ruh hâli kuralları, anket öncülleri, DePaul öğrenicisi, cihaz-süre Bayes önceliği
  filters.py          Süre / tür / ülke / yıl / puan filtreleri
  letterboxd.py       RSS + dışa aktarım ayrıştırma
  serializd.py        Serializd herkese açık profil okuma
  tmdb.py             TMDB istemcisi (disk önbellekli)
  external_ratings.py IMDb resmi veri seti + OMDb (opsiyonel)
frontend/             Tek sayfa web uygulaması (vanilla JS, build yok) + PWA manifest/service worker
src/                  Veri setleri (MovieLens, TMDB metadata, keywords, DePaul, anket) + eski kodlar
```

### Algoritma (özet)
1. **Profil** → Letterboxd/Serializd girişleri TMDB kimliklerine eşlenir.
2. **Aday havuzu** → yerel MovieLens kataloğu + TMDB önerileri (en sevdiğin filmlerden), keşif sorguları (mood türleri + filtreler), trendler, watchlist.
3. **Hibrit skor** (yüzdelik normalize):
   `w_cf·SVD + w_cb·TF-IDF benzerliği + 0.15·TMDB sinyali + 0.15·kalite + 0.05·popülerlik`
   Ağırlıklar katalogda eşleşen puan sayısına göre uyarlanır (soğuk başlangıçta içerik ağırlıklı).
   Letterboxd kullanıcısı için SVD **fold-in** (yeniden eğitmeden kullanıcı vektörü, ridge regresyon).
4. **Bağlam çarpanı** → ruh hâli kuralları × anket öncülleri (gün dilimi, mevsim, hafta sonu, cihaz, kişi, ruh hâli) × DePaul × cihaz-süre önceliği.
5. **Watchlist bonusu**, dönem yakınlığı, **MMR** ile çeşitlilik, her öneri için açıklama.

Eski Gradio arayüzü (`src/app.py`), `src/hybrid.py` ve `src/benchmark.py` karşılaştırma için olduğu gibi duruyor.

## Veri kaynakları ve lisans / kullanım şartları

Bu proje **kişisel, ticari olmayan** bir ders projesidir; reklam, ödeme ya da veri satışı içermez.

| Kaynak | Kullanım | Not |
|---|---|---|
| **TMDB** | meta veri, poster, fragman, oyuncular, öneriler, keşif | *This product uses the TMDB API but is not endorsed or certified by TMDB.* Atıf arayüzün alt kısmında. |
| **JustWatch** (TMDB üzerinden) | nereden izlenir | Arayüzde JustWatch atfı var. |
| **IMDb** | `title.ratings.tsv.gz` resmi veri seti | *Information courtesy of IMDb (https://www.imdb.com). Used with permission.* Yalnızca kişisel/ticari olmayan kullanım. |
| **MovieLens** | puanlar (SVD) | GroupLens Research, University of Minnesota. Ticari olmayan araştırma/eğitim kullanımı. |
| **Letterboxd** | resmi herkese açık RSS + kullanıcının kendi dışa aktarımı | HTML kazıma (scraping) **yapılmaz**. Letterboxd ile bağlantılı değildir. |
| **Serializd** | kullanıcının herkese açık profil JSON'u | Resmi bir API yoktur; dürüst User-Agent, düşük istek sayısı, 6 saat önbellek. `ENABLE_SERIALIZD=0` ile kapatılabilir. Serializd ile bağlantılı değildir. |
| **Open-Meteo** | anlık hava durumu (konum/şehir) | Ücretsiz, anahtarsız, ticari olmayan kullanım; *Weather data by Open-Meteo.com (CC BY 4.0)*. |
| **YouTube** | fragman gömme (youtube-nocookie) | Standart gömme oynatıcı. |

**API anahtarı güvenliği:** anahtar sadece `.env` dosyasında durur; `.env` `.gitignore`'da olduğu için GitHub'a gitmez.
