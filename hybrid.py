#!/usr/bin/env python
# coding: utf-8

"""
===================================================================================
CONTEXTUAL HYBRID MOVIE RECOMMENDATION SYSTEM (WITH KEYWORDS)
===================================================================================
Bu sistem kullanıcının bağlamına (zaman, cihaz, ruh hali, sosyal durum) göre
Content-Based ve Collaborative Filtering yöntemlerini birleştirerek film önerir.

Özellikler:
- Hybrid Recommendation (Content + Collaborative)
- Keywords-Enhanced Content-Based Filtering
- Bağlamsal Filtreleme (Zaman, Cihaz, Mood, Sosyal Durum)
- Genre-Based Scoring
===================================================================================
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from surprise import Reader, Dataset, KNNBaseline
from surprise.model_selection import train_test_split
from surprise import accuracy
from datetime import datetime
from collections import Counter
import warnings
import ast

warnings.filterwarnings('ignore')

print("=" * 80)
print("🎬 CONTEXTUAL HYBRID MOVIE RECOMMENDATION SYSTEM (WITH KEYWORDS)")
print("=" * 80)


# =============================================================================
# 1. VERİ YÜKLEME VE HAZIRLIK
# =============================================================================

class DataLoader:
    """Veri yükleme ve ön işleme sınıfı"""

    def __init__(self):
        self.movies = None
        self.ratings = None
        self.links = None
        self.keywords = None
        self.survey_data = None

    def load_data(self):
        """Tüm veri setlerini yükler"""
        print("\n📂 Loading datasets...")

        try:
            self.movies = pd.read_csv('movies.csv')
            print(f"   ✓ Movies: {self.movies.shape}")

            self.ratings = pd.read_csv('ratings.csv')
            print(f"   ✓ Ratings: {self.ratings.shape}")

            self.links = pd.read_csv('links_small.csv')
            print(f"   ✓ Links: {self.links.shape}")

            self.keywords = pd.read_csv('keywords.csv')
            print(f"   ✓ Keywords: {self.keywords.shape}")

            self.survey_data = pd.read_csv('ContextualRecommendationFormResult.csv')
            print(f"   ✓ Survey Data: {self.survey_data.shape}")

            return True
        except FileNotFoundError as e:
            print(f"   ✗ Error: {e}")
            print("   Please ensure all CSV files are in the current directory.")
            return False

    @staticmethod
    def parse_keywords(keyword_data):
        """Keywords JSON string'ini parse eder"""
        if pd.isna(keyword_data):
            return []

        try:
            # String'i Python object'e çevir
            keywords_list = ast.literal_eval(keyword_data)
            # 'name' field'larını al
            return [item['name'] for item in keywords_list if 'name' in item]
        except:
            return []

    def prepare_data(self):
        """Veriyi temizler ve birleştirir"""
        print("\n🔧 Preparing data...")

        # tmdbId'yi numeric yap
        self.links['tmdbId'] = pd.to_numeric(self.links['tmdbId'], errors='coerce')
        self.links = self.links.dropna(subset=['tmdbId'])
        self.links['tmdbId'] = self.links['tmdbId'].astype(int)

        # Keywords'ü parse et
        print("   ⏳ Parsing keywords...")
        self.keywords['parsed_keywords'] = self.keywords['keywords'].apply(
            self.parse_keywords
        )
        self.keywords['keyword_string'] = self.keywords['parsed_keywords'].apply(
            lambda x: ' '.join(x) if x else ''
        )

        # Movies ve Links birleştir
        self.movies = pd.merge(
            self.movies,
            self.links[['movieId', 'tmdbId']],
            on='movieId',
            how='left'
        )
        self.movies = self.movies.dropna(subset=['tmdbId'])
        self.movies['tmdbId'] = self.movies['tmdbId'].astype(int)

        # Keywords ekle
        self.movies = pd.merge(
            self.movies,
            self.keywords[['id', 'keyword_string']],
            left_on='tmdbId',
            right_on='id',
            how='left'
        )
        self.movies['keyword_string'] = self.movies['keyword_string'].fillna('')

        # Overview oluştur (genres + keywords)
        self.movies['genre_string'] = self.movies['genres'].apply(
            lambda x: str(x).replace('|', ' ')
        )

        # Genres ve Keywords'ü birleştir (keywords 2x ağırlık)
        self.movies['overview'] = (
                self.movies['genre_string'] + ' ' +
                self.movies['keyword_string'] + ' ' +
                self.movies['keyword_string']  # 2x weight for keywords
        )

        print(f"   ✓ Merged movies: {self.movies.shape}")
        print(f"   ✓ Movies with keywords: {(self.movies['keyword_string'] != '').sum()}")


# =============================================================================
# 2. KULLANICI ANALİZİ
# =============================================================================

class UserAnalyzer:
    """Kullanıcı davranışlarını analiz eden sınıf"""

    def __init__(self, ratings, movies):
        self.ratings = ratings
        self.movies = movies

    def analyze_user(self, user_id):
        """Belirli bir kullanıcıyı analiz eder"""
        print("\n" + "=" * 80)
        print(f"👤 USER ANALYSIS: userId = {user_id}")
        print("=" * 80)

        # Kullanıcının ratinglerini al
        user_ratings = self.ratings[self.ratings['userId'] == user_id].copy()

        if user_ratings.empty:
            print(f"   ✗ No ratings found for user {user_id}")
            return None

        # İstatistikler
        print(f"\n📊 Statistics:")
        print(f"   - Total rated movies: {len(user_ratings)}")
        print(f"   - Average rating: {user_ratings['rating'].mean():.2f}")
        print(f"   - Rating range: {user_ratings['rating'].min():.1f} - {user_ratings['rating'].max():.1f}")

        # Film detayları
        user_movies = pd.merge(
            user_ratings,
            self.movies[['movieId', 'title', 'genres']],
            on='movieId',
            how='left'
        )
        user_movies = user_movies.sort_values('rating', ascending=False)

        # Top filmler
        print(f"\n📽️ Top 10 Rated Movies:")
        print("-" * 80)
        for idx, row in user_movies.head(10).iterrows():
            print(f"   {row['title']:<50} | Rating: {row['rating']:.1f}")
            print(f"   Genres: {row['genres']}")

        # Favori türler
        favorite_genres = []
        for genres_str in user_movies[user_movies['rating'] >= 4.0]['genres'].dropna():
            favorite_genres.extend(genres_str.split('|'))

        genre_counts = Counter(favorite_genres)
        print(f"\n🎭 Favorite Genres:")
        for genre, count in genre_counts.most_common(5):
            print(f"   {genre:<20}: {count} movies")

        return user_movies


# =============================================================================
# 3. CONTENT-BASED FILTERING (KEYWORDS ENHANCEd)
# =============================================================================

class ContentBasedRecommender:
    """İçerik tabanlı öneri sistemi (Keywords ile güçlendirilmiş)"""

    def __init__(self, movies):
        self.movies = movies
        self.tfidf_matrix = None
        self.cosine_sim = None
        self.indices = None

    def build_model(self):
        """TF-IDF ve Cosine Similarity hesaplar"""
        print("\n🔨 Building Content-Based Model (with Keywords)...")

        # TF-IDF Matrix (genres + keywords)
        tfidf = TfidfVectorizer(
            stop_words='english',
            max_features=5000,
            ngram_range=(1, 2)  # Unigram ve bigram
        )
        self.tfidf_matrix = tfidf.fit_transform(self.movies['overview'])
        print(f"   ✓ TF-IDF Matrix: {self.tfidf_matrix.shape}")
        print(f"   ✓ Vocabulary size: {len(tfidf.vocabulary_)}")

        # Cosine Similarity
        self.cosine_sim = linear_kernel(self.tfidf_matrix, self.tfidf_matrix)

        # Index mapping
        self.indices = pd.Series(
            self.movies.index,
            index=self.movies['title']
        ).drop_duplicates()

        print(f"   ✓ Cosine Similarity computed")

    def get_similar_movies(self, title, top_n=20):
        """Benzer filmleri döndürür"""
        try:
            idx = self.indices[title]
            sim_scores = list(enumerate(self.cosine_sim[idx]))
            sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
            sim_scores = sim_scores[1:top_n + 1]
            movie_indices = [i[0] for i in sim_scores]
            return self.movies.iloc[movie_indices][['movieId', 'title', 'genres', 'tmdbId']]
        except KeyError:
            return pd.DataFrame()

    def get_similar_movies(self, title, top_n=50):
        """Benzer filmleri ve skorlarını döndürür"""
        try:
            # Tam eşleşme yoksa, en yakın eşleşmeyi bulmaya çalışalım (Opsiyonel ama iyi olur)
            # Şimdilik senin yapına sadık kalarak direkt index alıyorum:
            idx = self.indices[title]

            sim_scores = list(enumerate(self.cosine_sim[idx]))
            sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

            # Kendisi hariç en benzerleri al
            sim_scores = sim_scores[1:top_n + 1]

            movie_indices = [i[0] for i in sim_scores]
            scores = [i[1] for i in sim_scores]

            result = self.movies.iloc[movie_indices][['movieId', 'title', 'genres', 'tmdbId']].copy()

            # Cosine similarity (0-1 arası) değerini 5 üzerinden bir puana (rating'e) çeviriyoruz
            # Böylece ContextualFilter içindeki matematik (rating + boost) düzgün çalışır.
            result['Estimated Prediction'] = [s * 5.0 for s in scores]

            # Sütun isimlerini ContextualFilter'ın beklediği formata getir
            result = result.rename(columns={
                'title': 'Title',
                'genres': 'Genres',
                'movieId': 'MovieId',
                'tmdbId': 'TMDb Id'
            })

            return result

        except KeyError:
            print(f"Movie '{title}' not found.")
            return pd.DataFrame()


# =============================================================================
# 4. COLLABORATIVE FILTERING
# =============================================================================

class CollaborativeRecommender:
    """İşbirlikçi filtreleme sistemi"""

    def __init__(self, ratings):
        self.ratings = ratings
        self.algo = None
        self.trainset = None

    def build_model(self):
        """KNNBaseline modelini eğitir"""
        print("\n🔨 Building Collaborative Filtering Model...")

        # Surprise dataset
        reader = Reader(rating_scale=(
            self.ratings['rating'].min(),
            self.ratings['rating'].max()
        ))
        data = Dataset.load_from_df(
            self.ratings[['userId', 'movieId', 'rating']],
            reader
        )

        # Train-Test Split (Validation için)
        trainset, testset = train_test_split(data, test_size=0.20, random_state=42)

        # Model parametreleri
        sim_options = {
            'name': 'pearson_baseline',
            'user_based': False,
            'shrinkage': 100
        }
        bsl_options = {
            'method': 'als',
            'n_epochs': 20,
            'reg_u': 12,
            'reg_i': 5
        }

        # Model eğitimi
        self.algo = KNNBaseline(sim_options=sim_options, bsl_options=bsl_options)
        print("   ⏳ Training model (80% of data)...")
        self.algo.fit(trainset)

        # Validation
        predictions = self.algo.test(testset)
        rmse = accuracy.rmse(predictions, verbose=False)
        mae = accuracy.mae(predictions, verbose=False)

        print(f"   ✓ Model trained successfully")
        print(f"   📊 Validation Metrics:")
        print(f"      RMSE: {rmse:.4f}")
        print(f"      MAE:  {mae:.4f}")

        # Final model (tüm veriyle)
        print("   ⏳ Training final model (100% of data)...")
        full_trainset = data.build_full_trainset()
        self.algo.fit(full_trainset)
        self.trainset = full_trainset
        print("   ✓ Final model ready")

    def predict_rating(self, user_id, movie_id):
        """Belirli bir kullanıcı-film için rating tahmini"""
        return self.algo.predict(user_id, movie_id).est


# =============================================================================
# 5. BAĞLAMSAL GENRE SKORLARI
# =============================================================================

class ContextAnalyzer:
    """Survey verisinden bağlamsal genre skorları çıkarır"""

    def __init__(self, survey_data):
        self.survey_data = survey_data
        self.context_scores = {}

    def parse_genres(self, genre_string):
        """Genre string'ini parse eder"""
        if pd.isna(genre_string) or genre_string == '':
            return []
        genres = [g.strip() for g in str(genre_string).replace(';', ',').split(',')]
        return [g for g in genres if g]

    def calculate_scores(self, column_name):
        """Belirli bir bağlam için genre skorları hesaplar"""
        all_genres = []

        for genres_str in self.survey_data[column_name].dropna():
            genres = self.parse_genres(genres_str)
            all_genres.extend(genres)

        if not all_genres:
            return {}

        genre_counts = Counter(all_genres)
        total_responses = len([g for g in self.survey_data[column_name].dropna() if g])

        # Normalize (0-1)
        genre_scores = {
            genre: count / total_responses
            for genre, count in genre_counts.items()
        }

        return genre_scores

    def build_context_scores(self):
        """Tüm bağlamlar için genre skorları oluşturur"""
        print("\n🎯 Building Contextual Genre Scores...")

        context_mappings = {
            'morning': 'Genre Preference in Morning  -: ( Choose all that apply )',
            'afternoon': 'Genre Preference during Afternoon -: ( Choose all that apply )',
            'evening': 'Genre Preference in Evening -: ( Choose all that apply )',
            'night': 'Genre Preference at Night -: ( Choose all that apply )',
            'winter': 'Genre Preference during Winter -: ( Choose all that apply )',
            'summer': 'Genre Preference during Summer  -: ( Choose all that apply )',
            'rainy': 'Genre Preference during Rainy/Monsoon  -: ( Choose all that apply )',
            'autumn': 'Genre Preference during Autumn  -: ( Choose all that apply )',
            'weekend': 'Genre Preference on Weekend -: ( Choose all that apply )',
            'weekday': 'Genre Preference on Weekdays -: ( Choose all that apply )',
            'large_screen': 'Genre Preference when on Large Screen Device -: ( Choose all that apply )',
            'tablet': 'Genre Preference when on Tablet-Size Screen -: ( Choose all that apply )',
            'phone': 'Genre Preference when on Phone-Size Screen -: ( Choose all that apply )',
            'happy': 'Movie Genre when you are Happy  -: ( Choose all that apply )',
            'sad': 'Movie Genre when you are Sad -: ( Choose all that apply )',
            'angry': 'Movie Genre when you are Angry -: ( Choose all that apply )',
            'normal': 'Movie Genre when you are Normal -: ( Choose all that apply )',
            'family': 'Genre Preference when watching with Family -: ( Choose all that apply )',
            'friends': 'Genre Preference when watching with Friends -: ( Choose all that apply )'
        }

        for context, column in context_mappings.items():
            if column in self.survey_data.columns:
                self.context_scores[context] = self.calculate_scores(column)

        print(f"   ✓ Contextual scores ready for {len(self.context_scores)} contexts")


# =============================================================================
# 6. HYBRID RECOMMENDER SYSTEM
# =============================================================================

class HybridRecommender:
    """Content-Based ve Collaborative Filtering'i birleştirir"""

    def __init__(self, content_model, collab_model, movies):
        self.content_model = content_model
        self.collab_model = collab_model
        self.movies = movies

    def generate_candidate_pool(self, user_id, pool_size=150):
        """Kullanıcı için geniş aday film havuzu oluşturur"""
        print(f"\n🎬 Generating candidate pool for user {user_id}...")

        # Kullanıcının izlediği filmler
        user_ratings = self.collab_model.ratings[
            self.collab_model.ratings['userId'] == user_id
            ]
        watched_ids = set(user_ratings['movieId'].values)

        # İzlenmemiş filmler
        all_ids = set(self.movies['movieId'].values)
        unwatched_ids = list(all_ids - watched_ids)

        # Tahmin yap
        predictions = []
        sample_size = min(5000, len(unwatched_ids))
        for mid in unwatched_ids[:sample_size]:
            est = self.collab_model.predict_rating(user_id, mid)
            predictions.append((mid, est))

        pred_df = pd.DataFrame(predictions, columns=['movieId', 'est'])
        pred_df = pd.merge(
            pred_df,
            self.movies[['movieId', 'title', 'genres', 'tmdbId']],
            on='movieId',
            how='left'
        )

        # Diversity için her türden film ekle
        final_pool = pd.DataFrame()

        # 1. Genel en iyi 30
        top_general = pred_df.sort_values('est', ascending=False).head(30)
        final_pool = pd.concat([final_pool, top_general])

        # 2. Her türden top 15
        target_genres = ['Horror', 'Thriller', 'Action', 'Sci-Fi', 'Children',
                         'Romance', 'Comedy', 'Drama', 'Animation', 'Documentary']

        for genre in target_genres:
            genre_movies = pred_df[
                pred_df['genres'].str.contains(genre, na=False, case=False)
            ]
            if not genre_movies.empty:
                top_genre = genre_movies.sort_values('est', ascending=False).head(15)
                final_pool = pd.concat([final_pool, top_genre])

        final_pool = final_pool.drop_duplicates(subset=['movieId'])

        final_pool = final_pool.rename(columns={
            'title': 'Title',
            'genres': 'Genres',
            'movieId': 'MovieId',
            'tmdbId': 'TMDb Id',
            'est': 'Estimated Prediction'
        })

        print(f"   ✓ Candidate pool: {len(final_pool)} movies")
        return final_pool.head(pool_size)


# =============================================================================
# 7. BAĞLAMSAL FİLTRELEME
# =============================================================================

class ContextualFilter:
    """Bağlamsal skorlama ve filtreleme"""

    def __init__(self, context_scores):
        self.context_scores = context_scores

    @staticmethod
    def get_time_of_day():
        """Şu anki zaman dilimini döndürür"""
        now = datetime.now().time()
        morning = now.replace(hour=12, minute=0, second=0, microsecond=0)
        afternoon = now.replace(hour=16, minute=0, second=0, microsecond=0)
        evening = now.replace(hour=19, minute=0, second=0, microsecond=0)

        if now < morning:
            return "morning"
        elif now < afternoon:
            return "afternoon"
        elif now < evening:
            return "evening"
        else:
            return "night"

    @staticmethod
    def get_season():
        """Şu anki mevsimi döndürür"""
        month = datetime.now().month
        if month in [12, 1, 2]:
            return "winter"
        elif month in [3, 4, 5]:
            return "summer"
        elif month in [6, 7, 8]:
            return "rainy"
        else:
            return "autumn"

    @staticmethod
    def is_weekend():
        """Bugün hafta sonu mu?"""
        return datetime.now().isoweekday() >= 6

    @staticmethod
    def parse_genres(genre_str):
        """Genre string'ini liste yapar"""
        if pd.isna(genre_str):
            return []
        return str(genre_str).split('|')

    @staticmethod
    def normalize_genre(genre):
        """Genre isimlerini normalize eder"""
        mapping = {
            'Sci-Fi': 'Science Fiction',
            'Film-Noir': 'Film Noir',
            'IMAX': 'Action'
        }
        return mapping.get(genre, genre)

    def apply_context_boost(self, recommendations, context_key, weight=1.0, banned=None):
        """Belirli bir bağlam için skorları günceller"""
        if banned is None:
            banned = []

        if context_key not in self.context_scores:
            return recommendations

        genre_scores = self.context_scores[context_key]
        if not genre_scores:
            return recommendations

        max_score = max(genre_scores.values())
        updated = recommendations.copy()

        for idx in updated.index:
            genres = self.parse_genres(updated.loc[idx, 'Genres'])

            # Yasaklı tür kontrolü
            is_banned = any(
                self.normalize_genre(g) in banned
                for g in genres
            )

            if is_banned:
                updated.loc[idx, 'Estimated Prediction'] = -999.0
                continue

            # Skorlama
            match_score = 0
            for genre in genres:
                norm_genre = self.normalize_genre(genre)
                if norm_genre in genre_scores:
                    match_score += genre_scores[norm_genre] / max_score

            current = updated.loc[idx, 'Estimated Prediction']

            if match_score > 0:
                boost = (match_score * 1.5) * weight
                updated.loc[idx, 'Estimated Prediction'] = current + boost
            else:
                penalty = 1.5 * weight
                updated.loc[idx, 'Estimated Prediction'] = current - penalty

        return updated

    def apply_contextual_filtering(self, recommendations, mood='normal',
                                   device='desktop', watching_with='alone'):
        """Tüm bağlamsal filtreleri uygular"""
        print(f"\n🎯 Applying Contextual Filters...")
        print(f"   Time: {self.get_time_of_day()}")
        print(f"   Season: {self.get_season()}")
        print(f"   Weekend: {self.is_weekend()}")
        print(f"   Mood: {mood}")
        print(f"   Device: {device}")
        print(f"   Watching with: {watching_with}")

        result = recommendations.copy()
        base_weight = 0.8

        # Yasaklı türler
        mood_bans = {
            'happy': ['Horror', 'Thriller', 'War'],
            'sad': ['Horror', 'Action', 'Thriller'],
            'bored': ['Documentary', 'Drama'],
            'fearful': []
        }

        mood_genre_boost = {
            'thriller_seeker': ['Horror', 'Thriller', 'Mystery', 'Crime'],
            'action_seeker': ['Action', 'Adventure', 'Sci-Fi'],
            'relaxed': ['Comedy', 'Romance', 'Animation'],
            'fearful': ['Horror', 'Thriller', 'Mystery']
        }

        social_bans = {
            'family': ['Horror', 'Crime', 'Thriller']
        }

        # 1. Zaman dilimi
        time = self.get_time_of_day()
        result = self.apply_context_boost(result, time, weight=base_weight)

        # 2. Mevsim
        season = self.get_season()
        result = self.apply_context_boost(result, season, weight=base_weight)

        # 3. Hafta içi/sonu
        day_type = 'weekend' if self.is_weekend() else 'weekday'
        result = self.apply_context_boost(result, day_type, weight=base_weight)

        # 4. Cihaz
        device_map = {'phone': 'phone', 'desktop': 'large_screen', 'tv': 'large_screen'}
        device_key = device_map.get(device, 'large_screen')
        result = self.apply_context_boost(result, device_key, weight=base_weight)

        # 5. Ruh hali
        if mood in mood_genre_boost:
            boost_genres = mood_genre_boost[mood]

            for idx in result.index:
                genres = self.parse_genres(result.loc[idx, 'Genres'])
                match_count = sum(
                    1 for g in genres
                    if self.normalize_genre(g) in boost_genres
                )

                if match_count > 0:
                    extra_boost = 3.0 * match_count
                    result.loc[idx, 'Estimated Prediction'] += extra_boost

        if mood == 'fearful' and self.get_time_of_day() == 'night':
            print("   🌙 Applying Fearful + Night HARD horror boost")

            for idx in result.index:
                genres = self.parse_genres(result.loc[idx, 'Genres'])

                horror_match = sum(
                    1 for g in genres
                    if self.normalize_genre(g) in ['Horror', 'Thriller', 'Mystery']
                )

                if horror_match > 0:
                    result.loc[idx, 'Estimated Prediction'] += 5.0 * horror_match
                else:
                    result.loc[idx, 'Estimated Prediction'] -= 2.0

        result = self.apply_context_boost(
            result, mood, weight=2.5,
            banned=mood_bans.get(mood, [])
        )

        # 6. Sosyal durum
        if watching_with in ['family', 'friends']:
            result = self.apply_context_boost(
                result, watching_with, weight=2.5,
                banned=social_bans.get(watching_with, [])
            )

        # Yasaklıları çıkar
        result = result[result['Estimated Prediction'] > -100]

        # Sırala
        result = result.sort_values('Estimated Prediction', ascending=False)

        print(f"   ✓ Final recommendations: {len(result)} movies")
        return result.reset_index(drop=True)


# =============================================================================
# 8. ANA SİSTEM
# =============================================================================

class MovieRecommendationSystem:
    """Ana öneri sistemi sınıfı"""

    def __init__(self):
        self.data_loader = None
        self.content_model = None
        self.collab_model = None
        self.hybrid_model = None
        self.context_filter = None

    def initialize(self):
        """Sistemi başlatır"""
        print("\n🚀 Initializing Recommendation System...")

        # 1. Veri yükleme
        self.data_loader = DataLoader()
        if not self.data_loader.load_data():
            return False
        self.data_loader.prepare_data()

        # API için expose et
        self.ratings = self.data_loader.ratings
        self.movies = self.data_loader.movies

        # 2. Content-Based Model (Keywords ile)
        self.content_model = ContentBasedRecommender(self.data_loader.movies)
        self.content_model.build_model()

        # 3. Collaborative Model
        self.collab_model = CollaborativeRecommender(self.data_loader.ratings)
        self.collab_model.build_model()

        # 4. Hybrid Model
        self.hybrid_model = HybridRecommender(
            self.content_model,
            self.collab_model,
            self.data_loader.movies
        )

        # 5. Context Analyzer
        context_analyzer = ContextAnalyzer(self.data_loader.survey_data)
        context_analyzer.build_context_scores()

        # 6. Contextual Filter
        self.context_filter = ContextualFilter(context_analyzer.context_scores)

        print("\n✅ System Ready!")
        return True

    def recommend(self, user_id, mood='normal', device='desktop',
                  watching_with='alone', top_n=10):
        """Bağlamsal öneriler üretir"""
        print("\n" + "=" * 80)
        print(f"🎬 GENERATING RECOMMENDATIONS FOR USER {user_id}")
        print("=" * 80)

        # Kullanıcı analizi
        analyzer = UserAnalyzer(self.data_loader.ratings, self.data_loader.movies)
        analyzer.analyze_user(user_id)

        # Aday havuzu oluştur
        candidates = self.hybrid_model.generate_candidate_pool(user_id, pool_size=150)

        if candidates.empty:
            print("   ✗ No recommendations available")
            return pd.DataFrame()

        # Bağlamsal filtreleme
        final_recs = self.context_filter.apply_contextual_filtering(
            candidates,
            mood=mood,
            device=device,
            watching_with=watching_with
        )

        return final_recs.head(top_n)

    def display_recommendations(self, recommendations, scenario_name=""):
        """Önerileri güzel formatta gösterir"""
        print("\n" + "=" * 80)
        print(f"📋 {scenario_name}")
        print("=" * 80)

        if recommendations.empty:
            print("   No recommendations available")
            return

        print(f"\n{'#':<3} {'Title':<45} {'Genres':<30} {'Score'}")
        print("-" * 90)

        for idx, row in recommendations.iterrows():
            title = str(row['Title'])[:42] + '..' if len(str(row['Title'])) > 42 else str(row['Title'])
            genres = str(row['Genres'])[:28] + '..' if len(str(row['Genres'])) > 28 else str(row['Genres'])
            score = row['Estimated Prediction']

            print(f"{idx + 1:<3} {title:<45} {genres:<30} {score:.2f}")

        print("-" * 90)

    def recommend_by_movie(self, movie_title, user_id=1, mood='normal', device='desktop',
                           watching_with='alone', top_n=10):
        """
        Hem Seçilen Filme Benzeyen, Hem de Kullanıcının Seveceği Filmleri Önerir.
        Weighted Hybrid: %60 Content Similarity + %40 User Preference
        """
        print("\n" + "=" * 80)
        print(f"🎬 HYBRID MOVIE SEARCH: '{movie_title}' for User {user_id}")
        print("=" * 80)

        # 1. Filme benzeyen adayları bul (Content-Based)
        # Content skoru zaten 5 üzerinden bir puana çevrilmişti (get_similar_movies içinde)
        candidates = self.content_model.get_similar_movies(movie_title, top_n=50)

        if candidates.empty:
            print(f"   ✗ Movie '{movie_title}' not found or no recommendations.")
            return pd.DataFrame()

        # 2. Collaborative Filtering ile Kullanıcı Etkisini Ekle
        print(f"   ⚖️ Applying User {user_id} preferences to candidates...")

        hybrid_scores = []

        for idx, row in candidates.iterrows():
            movie_id = row['MovieId']
            content_score = row['Estimated Prediction']  # Bu filmin benzerlik puanı (0-5 arası)

            # Kullanıcının bu filme vereceği tahmini puan (1-5 arası)
            user_pred = self.collab_model.predict_rating(user_id, movie_id)

            # === HİBRİT FORMÜL ===
            # %60 Benzerlik + %40 Kişisel Zevk
            # Neden %60 Benzerlik? Çünkü kullanıcı özellikle "Buna benzer film" istedi.
            final_score = (content_score * 0.6) + (user_pred * 0.4)

            hybrid_scores.append(final_score)

        # Skoru güncelle
        candidates['Estimated Prediction'] = hybrid_scores

        # 3. Bağlamsal filtreleme (Mood, Device vb.) uygula
        # Bu kısım hibrit skoru alıp bir de Mood'a göre boost edecek.
        final_recs = self.context_filter.apply_contextual_filtering(
            candidates,
            mood=mood,
            device=device,
            watching_with=watching_with
        )

        return final_recs.head(top_n)

    # Yardımcı fonksiyon: Film listesini almak için (Dropdown için gerekli)
    def get_all_movie_titles(self):
        """
        Sadece Content Modelin tanıdığı ve önerebileceği filmleri döndürür.
        Böylece 'KeyError' hatasının önüne geçeriz.
        """
        if self.content_model is not None and self.content_model.indices is not None:
            # Modelin indekslediği film isimlerini liste olarak al
            return self.content_model.indices.index.tolist()

        # Eğer model hazır değilse boş liste yerine veritabanından çekmeyi dene (fallback)
        if self.movies is not None:
            return self.movies['title'].sort_values().unique().tolist()

        return []

    def search_movies(self, query, limit=20):
        """
        Kullanıcının girdiği kelimeye göre film arar.
        Browser'ı kitlememek için sadece ilk 20 sonucu döndürür.
        """
        if not query or len(query) < 2:
            return []

        # Tüm başlıkları al (Cache'lenmiş listeden)
        all_titles = self.get_all_movie_titles()

        # Python tarafında hızlı filtreleme (Case insensitive)
        query = query.lower()
        matches = [
            title for title in all_titles
            if query in str(title).lower()
        ]

        # Sadece ilk 'limit' kadarını döndür (Örn: 20 tane)
        return matches[:limit]


# =============================================================================
# 9. ANA PROGRAM
# =============================================================================

def main():
    """Ana program"""

    # Sistem başlat
    system = MovieRecommendationSystem()
    if not system.initialize():
        print("\n✗ System initialization failed. Exiting...")
        return

    # Hedef kullanıcı
    TARGET_USER = 1

    # Farklı senaryolar için öneriler
    scenarios = [
        {
            'name': '🌅 Sabah - Kahve İçerken (Telefon)',
            'mood': 'normal',
            'device': 'phone',
            'watching_with': 'alone'
        },
        {
            'name': '🌆 Akşam - Aile ile (TV)',
            'mood': 'happy',
            'device': 'tv',
            'watching_with': 'family'
        },
        {
            'name': '🌙 Gece - Yalnız (Horror/Thriller)',
            'mood': 'fearful',
            'device': 'desktop',
            'watching_with': 'alone'
        },
        {
            'name': '🎉 Hafta Sonu - Arkadaşlarla (Action)',
            'mood': 'excited',
            'device': 'tv',
            'watching_with': 'friends'
        }
    ]

    # Her senaryo için öneri üret
    for scenario in scenarios:
        recommendations = system.recommend(
            user_id=TARGET_USER,
            mood=scenario['mood'],
            device=scenario['device'],
            watching_with=scenario['watching_with'],
            top_n=10
        )

        system.display_recommendations(recommendations, scenario['name'])

    print("\n" + "=" * 80)
    print("✅ ALL RECOMMENDATIONS COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    main()