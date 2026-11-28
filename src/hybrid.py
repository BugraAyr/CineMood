#!/usr/bin/env python
# coding: utf-8

"""
===================================================================================
CONTEXTUAL HYBRID MOVIE RECOMMENDATION SYSTEM (SVD + ROBUST CONTEXT + DIVERSITY)
===================================================================================
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
# SVD IMPORTS
from surprise import Reader, Dataset, SVD
from surprise.model_selection import train_test_split
from datetime import datetime
from collections import Counter
import warnings
import ast

warnings.filterwarnings('ignore')

print("=" * 80)
print("🎬 CONTEXTUAL HYBRID SYSTEM (SVD + AGGRESSIVE BAYES + DIVERSITY)")
print("=" * 80)


# =============================================================================
# 1. VERİ YÜKLEME VE HAZIRLIK
# =============================================================================

class DataLoader:
    def __init__(self):
        self.movies = None
        self.ratings = None
        self.links = None
        self.keywords = None
        self.survey_data = None
        self.movies_metadata = None
        self.depaul_data = None

    def load_data(self):
        print("\n📂 Loading datasets...")
        try:
            self.movies = pd.read_csv('movies.csv')
            self.ratings = pd.read_csv('ratings.csv')
            self.links = pd.read_csv('links_small.csv')
            self.keywords = pd.read_csv('keywords.csv')
            self.survey_data = pd.read_csv('ContextualRecommendationFormResult.csv')
            self.movies_metadata = pd.read_csv('movies_metadata.csv')
            self.depaul_data = pd.read_csv('DePaul_dataset.csv')
            print("   ✓ All datasets loaded.")
            return True
        except FileNotFoundError as e:
            print(f"   ✗ Error: {e}")
            return False

    @staticmethod
    def parse_keywords(keyword_data):
        if pd.isna(keyword_data): return []
        try:
            keywords_list = ast.literal_eval(keyword_data)
            return [item['name'] for item in keywords_list if 'name' in item]
        except:
            return []

    @staticmethod
    def categorize_runtime(minutes):
        """Dakikayı kategoriye çevirir (Daha hassas ayarlandı)"""
        if pd.isna(minutes): return 'Medium'
        if minutes < 85:
            return 'Short'  # 85 dk altı kısa
        elif minutes <= 110:
            return 'Medium'  # 85-110 arası standart
        else:
            return 'Long'  # 110 üstü uzun

    def prepare_data(self):
        print("\n🔧 Preparing data & Merging Runtime...")
        self.links['tmdbId'] = pd.to_numeric(self.links['tmdbId'], errors='coerce').fillna(0).astype(int)

        meta_clean = self.movies_metadata[['id', 'runtime']].copy()
        meta_clean['id'] = pd.to_numeric(meta_clean['id'], errors='coerce').fillna(0).astype(int)
        meta_clean = meta_clean.drop_duplicates(subset=['id'])

        self.movies = pd.merge(self.movies, self.links[['movieId', 'tmdbId']], on='movieId', how='left')
        self.movies = pd.merge(self.movies, meta_clean, left_on='tmdbId', right_on='id', how='left')

        if 'id' in self.movies.columns: self.movies = self.movies.drop(columns=['id'])

        avg_runtime = self.movies['runtime'].mean()
        self.movies['runtime'] = self.movies['runtime'].fillna(avg_runtime)
        # Kritik: Runtime kategorisini oluştur
        self.movies['runtime_category'] = self.movies['runtime'].apply(self.categorize_runtime)

        self.movies = self.movies.dropna(subset=['tmdbId'])
        self.keywords['parsed_keywords'] = self.keywords['keywords'].apply(self.parse_keywords)
        self.keywords['keyword_string'] = self.keywords['parsed_keywords'].apply(lambda x: ' '.join(x) if x else '')

        self.movies = pd.merge(self.movies, self.keywords[['id', 'keyword_string']], left_on='tmdbId', right_on='id',
                               how='left')
        self.movies['keyword_string'] = self.movies['keyword_string'].fillna('')
        self.movies['genre_string'] = self.movies['genres'].apply(lambda x: str(x).replace('|', ' '))

        self.movies['overview'] = (
                self.movies['genre_string'] + ' ' +
                self.movies['keyword_string'] + ' ' +
                self.movies['keyword_string']
        )
        print(f"   ✓ Data Preparation Complete.")


# =============================================================================
# 2. KULLANICI ANALİZİ
# =============================================================================

class UserAnalyzer:
    def __init__(self, ratings, movies):
        self.ratings = ratings
        self.movies = movies

    def analyze_user(self, user_id):
        print(f"\n👤 USER ANALYSIS: userId = {user_id}")
        user_ratings = self.ratings[self.ratings['userId'] == user_id].copy()
        if user_ratings.empty: return None
        print(f"   - Total rated movies: {len(user_ratings)}")
        print(f"   - Average rating: {user_ratings['rating'].mean():.2f}")


# =============================================================================
# 3. CONTENT-BASED FILTERING
# =============================================================================

class ContentBasedRecommender:
    def __init__(self, movies):
        self.movies = movies
        self.tfidf_matrix = None
        self.cosine_sim = None
        self.indices = None

    def build_model(self):
        print("\n🔨 Building Content-Based Model (TF-IDF)...")
        tfidf = TfidfVectorizer(stop_words='english', max_features=5000, ngram_range=(1, 2))
        self.tfidf_matrix = tfidf.fit_transform(self.movies['overview'])
        self.cosine_sim = linear_kernel(self.tfidf_matrix, self.tfidf_matrix)
        self.indices = pd.Series(self.movies.index, index=self.movies['title']).drop_duplicates()
        print(f"   ✓ Content model ready.")

    def get_similar_movies(self, title, top_n=100):
        # top_n artırıldı (100) ki araya farklı sürelerde filmler girebilsin
        try:
            if title not in self.indices: return pd.DataFrame()
            idx = self.indices[title]
            if isinstance(idx, pd.Series): idx = idx.iloc[0]

            sim_scores = list(enumerate(self.cosine_sim[idx]))
            sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
            sim_scores = sim_scores[1:top_n + 1]

            movie_indices = [i[0] for i in sim_scores]
            scores = [i[1] for i in sim_scores]

            result = self.movies.iloc[movie_indices][
                ['movieId', 'title', 'genres', 'tmdbId', 'runtime_category']].copy()
            result['Estimated Prediction'] = [s * 5.0 for s in scores]
            result = result.rename(
                columns={'title': 'Title', 'genres': 'Genres', 'movieId': 'MovieId', 'tmdbId': 'TMDb Id'})
            return result
        except KeyError:
            return pd.DataFrame()


# =============================================================================
# 4. SVD RECOMMENDER (MATRIX FACTORIZATION)
# =============================================================================

class SVDRecommender:
    def __init__(self, ratings):
        self.ratings = ratings
        self.algo = None
        self.trainset = None

    def build_model(self):
        print("\n🔨 Building SVD Model (Matrix Factorization)...")
        reader = Reader(rating_scale=(self.ratings['rating'].min(), self.ratings['rating'].max()))
        data = Dataset.load_from_df(self.ratings[['userId', 'movieId', 'rating']], reader)
        self.trainset = data.build_full_trainset()

        self.algo = SVD(n_factors=100, n_epochs=20, random_state=42)
        self.algo.fit(self.trainset)
        print("   ✓ SVD Model trained successfully.")

    def predict_rating(self, user_id, movie_id):
        return self.algo.predict(user_id, movie_id).est


# =============================================================================
# 5. CONTEXT & PHYSICS ENGINES (AGRESSIVE & SMART)
# =============================================================================

class DePaulContextLearner:
    def __init__(self, depaul_df, movies_df, links_df):
        self.context_data = depaul_df
        self.movies = movies_df
        self.links = links_df
        self.probability_matrix = {}

    def train(self):
        print("\n🧠 Training Context Model with DePaul Data...")
        self.context_data.columns = self.context_data.columns.str.strip().str.lower()
        clean_data = self.context_data.dropna(subset=['time', 'companion', 'itemid']).copy()
        clean_data['rating'] = pd.to_numeric(clean_data['rating'], errors='coerce')
        liked_context = clean_data[clean_data['rating'] >= 4.0].copy()

        try:
            liked_context['clean_imdb'] = liked_context['itemid'].astype(str).str.replace('tt', '', regex=False)
            liked_context['clean_imdb'] = pd.to_numeric(liked_context['clean_imdb'], errors='coerce')
        except Exception:
            return

        merged_links = pd.merge(liked_context, self.links[['movieId', 'imdbId']], left_on='clean_imdb',
                                right_on='imdbId', how='inner')
        final_merge = pd.merge(merged_links, self.movies[['movieId', 'genres']], on='movieId', how='inner')

        if 'time' in final_merge.columns and 'companion' in final_merge.columns:
            grouped = final_merge.groupby(['time', 'companion'])
            for (time_val, comp_val), group in grouped:
                if str(time_val).strip() == 'NA' or str(comp_val).strip() == 'NA': continue

                genre_counts = Counter()
                for genres_str in group['genres']:
                    if pd.isna(genres_str): continue
                    genre_counts.update(genres_str.split('|'))

                if not genre_counts: continue
                max_count = genre_counts.most_common(1)[0][1]

                weights = {}
                for genre, count in genre_counts.items():
                    weights[genre] = (count / max_count) * 1.5

                key = (str(time_val).lower().strip(), str(comp_val).lower().strip())
                self.probability_matrix[key] = weights
            print(f"   ✓ Learned {len(self.probability_matrix)} context patterns.")

    def get_dynamic_boost(self, time_ctx, comp_ctx, genre):
        key = (str(time_ctx).lower().strip(), str(comp_ctx).lower().strip())
        if key in self.probability_matrix:
            return self.probability_matrix[key].get(genre, 0.8)
        return 1.0


class BayesDeviceOptimizer:
    """Fiziksel Kısıtlar (Agresif Mod)"""

    def __init__(self):
        self.priors = {
            # Telefon: Uzun filmi öldür (x0.25), kısayı ödüllendir (x1.5)
            'phone': {'Short': 1.5, 'Medium': 0.7, 'Long': 0.25},

            # Tablet: Dengeli ama uzun riskli
            'tablet': {'Short': 1.2, 'Medium': 1.0, 'Long': 0.6},

            # TV: Uzun film keyfi (x1.5)
            'tv': {'Short': 0.9, 'Medium': 1.1, 'Long': 1.5},

            # Masaüstü: Nötr
            'desktop': {'Short': 1.0, 'Medium': 1.0, 'Long': 1.0}
        }

    def get_bayes_modifier(self, user_id, device, runtime_category):
        device = device.lower()
        if device not in self.priors: return 1.0
        return self.priors[device].get(runtime_category, 1.0)


# =============================================================================
# 6. FILTERING & HYBRID LOGIC
# =============================================================================

class ContextualFilter:
    def __init__(self, depaul_learner, bayes_optimizer):
        self.depaul_learner = depaul_learner
        self.bayes_optimizer = bayes_optimizer

    def get_time_context(self):
        is_weekend = datetime.now().isoweekday() >= 6
        return 'Weekend' if is_weekend else 'Weekday'

    def map_companion(self, watching_with):
        watching_with = watching_with.lower()
        mapping = {'alone': 'Alone', 'family': 'Family', 'friends': 'Partner', 'partner': 'Partner'}
        return mapping.get(watching_with, 'Alone')

    def normalize_genre(self, g):
        mapping = {'Sci-Fi': 'Science Fiction', 'IMAX': 'Action'}
        return mapping.get(g, g)

    def apply_contextual_filtering(self, recommendations, user_id, mood='normal', device='desktop',
                                   watching_with='alone'):
        print(f"\n🎯 Applying ROBUST Contextual Filters...")

        current_time = self.get_time_context()
        current_comp = self.map_companion(watching_with)

        # --- MOOD KURALLARI (Reward & Penalty) ---
        mood_rules = {
            'happy': ['Comedy', 'Animation', 'Family', 'Adventure'],
            'sad': ['Drama', 'Romance', 'Documentary'],
            'fearful': ['Horror', 'Thriller', 'Mystery', 'Crime'],
            'excited': ['Action', 'Adventure', 'Sci-Fi', 'Fantasy'],
            'bored': ['Documentary', 'Mystery', 'Sci-Fi'],
            'normal': []
        }
        target_genres = mood_rules.get(mood, [])

        result = recommendations.copy()

        for idx, row in result.iterrows():
            if pd.isna(row['Genres']): continue
            genres = str(row['Genres']).split('|')

            # A) MOOD ETKİSİ
            if mood != 'normal' and len(target_genres) > 0:
                match = any(g in target_genres for g in genres)
                if match:
                    result.loc[idx, 'Estimated Prediction'] *= 1.50  # Ödül
                else:
                    result.loc[idx, 'Estimated Prediction'] *= 0.50  # Ceza

            # B) DEPAUL (Sosyal)
            total_boost = 0
            count = 0
            for genre in genres:
                boost = self.depaul_learner.get_dynamic_boost(current_time, current_comp, self.normalize_genre(genre))
                total_boost += boost
                count += 1
            avg_boost = total_boost / count if count > 0 else 1.0
            result.loc[idx, 'Estimated Prediction'] *= avg_boost

            # C) BAYES (Cihaz)
            rt_cat = row.get('runtime_category', 'Medium')
            modifier = self.bayes_optimizer.get_bayes_modifier(user_id, device, rt_cat)
            result.loc[idx, 'Estimated Prediction'] *= modifier

        return result.sort_values('Estimated Prediction', ascending=False).reset_index(drop=True)


class HybridRecommender:
    def __init__(self, content_model, svd_model, movies):
        self.content_model = content_model
        self.svd_model = svd_model
        self.movies = movies

    def generate_candidate_pool(self, user_id, pool_size=150):
        print(f"\n🎬 Generating candidate pool (SVD + Content + Diversity)...")

        user_ratings = self.svd_model.ratings[self.svd_model.ratings['userId'] == user_id]
        watched_ids = set(user_ratings['movieId'].values)
        all_ids = set(self.movies['movieId'].values)
        unwatched_ids = list(all_ids - watched_ids)
        sample_ids = unwatched_ids[:4000]

        predictions = []
        for mid in sample_ids:
            est = self.svd_model.predict_rating(user_id, mid)
            predictions.append((mid, est))

        pred_df = pd.DataFrame(predictions, columns=['movieId', 'est'])
        pred_df = pd.merge(pred_df, self.movies[['movieId', 'title', 'genres', 'tmdbId', 'runtime_category']],
                           on='movieId', how='left')

        final_pool = pd.DataFrame()

        # 1. En iyi 40 (Genel)
        final_pool = pd.concat([final_pool, pred_df.sort_values('est', ascending=False).head(40)])

        # 2. Tür Çeşitliliği
        target_genres = ['Horror', 'Comedy', 'Action', 'Drama', 'Sci-Fi']
        for genre in target_genres:
            g_movies = pred_df[pred_df['genres'].str.contains(genre, na=False, case=False)]
            if not g_movies.empty:
                final_pool = pd.concat([final_pool, g_movies.sort_values('est', ascending=False).head(5)])

        # 3. SÜRE ÇEŞİTLİLİĞİ (Bayes'in çalışması için şart)
        for r_cat in ['Short', 'Long']:
            r_movies = pred_df[pred_df['runtime_category'] == r_cat]
            if not r_movies.empty:
                final_pool = pd.concat([final_pool, r_movies.sort_values('est', ascending=False).head(10)])

        final_pool = final_pool.drop_duplicates(subset=['movieId'])
        final_pool = final_pool.rename(columns={'title': 'Title', 'genres': 'Genres', 'est': 'Estimated Prediction'})
        return final_pool.head(pool_size)


# =============================================================================
# 7. MAIN SYSTEM CONTROLLER
# =============================================================================

class MovieRecommendationSystem:
    def initialize(self):
        print("\n🚀 Initializing SVD-POWERED Recommendation System...")

        self.data_loader = DataLoader()
        if not self.data_loader.load_data(): return False
        self.data_loader.prepare_data()
        self.ratings = self.data_loader.ratings
        self.movies = self.data_loader.movies

        # Engines
        self.content_model = ContentBasedRecommender(self.movies)
        self.content_model.build_model()

        self.svd_model = SVDRecommender(self.ratings)
        self.svd_model.build_model()

        self.hybrid_model = HybridRecommender(self.content_model, self.svd_model, self.movies)

        # Context
        if hasattr(self.data_loader, 'depaul_data'):
            self.depaul_learner = DePaulContextLearner(
                self.data_loader.depaul_data, self.movies, self.data_loader.links)
            self.depaul_learner.train()
        else:
            return False

        self.bayes_optimizer = BayesDeviceOptimizer()
        self.context_filter = ContextualFilter(self.depaul_learner, self.bayes_optimizer)

        print("\n✅ System Ready!")
        return True

    def recommend(self, user_id, mood='normal', device='desktop', watching_with='alone', top_n=10):
        print(f"\n🎬 Recommendations for User {user_id}")
        analyzer = UserAnalyzer(self.data_loader.ratings, self.data_loader.movies)
        analyzer.analyze_user(user_id)

        candidates = self.hybrid_model.generate_candidate_pool(user_id, pool_size=150)
        if candidates.empty: return pd.DataFrame()

        final = self.context_filter.apply_contextual_filtering(
            candidates, user_id, mood, device, watching_with)
        return final.head(top_n)

    def recommend_by_movie(self, movie_title, user_id=1, mood='normal', device='desktop', watching_with='alone',
                           top_n=10):
        """
        Film Benzerliği + Kullanıcı Zevki + Dinamik Ağırlıklandırma
        User'ın geçmişine bakar:
        - Az verisi varsa (%80 Content)
        - Çok verisi varsa (%70 SVD) ağırlığı verir.
        """
        print(f"\n🎬 Hybrid Search: '{movie_title}'")

        # 1. Geniş Aday Havuzu (Content-Based)
        # top_n=100 yapıldı ki Bayes ve Mood filtreleri çalışınca elenecek film kalsın.
        candidates = self.content_model.get_similar_movies(movie_title, top_n=100)

        if candidates.empty:
            print("   ⚠️ Film bulunamadı veya benzerlik kurulamadı.")
            return pd.DataFrame()

        # =========================================================
        # 2. DİNAMİK AĞIRLIK HESAPLAMA (YENİ ÖZELLİK)
        # =========================================================
        # Kullanıcının kaç oy verdiğini kontrol et
        try:
            user_rating_count = len(self.svd_model.ratings[self.svd_model.ratings['userId'] == user_id])
        except:
            user_rating_count = 0  # Hata olursa yeni kullanıcı say

        print(f"   📊 User Maturity: {user_rating_count} past ratings found.")

        # Strateji Belirle
        if user_rating_count < 20:
            # Yeni Kullanıcı (Cold Start): SVD güvenilmez, İçeriğe güven.
            w_content = 0.8
            w_svd = 0.2
            print("   ⚖️ Strategy: Cold Start (Trusting Content 80%)")
        elif user_rating_count < 50:
            # Orta Seviye: Dengeli karışım.
            w_content = 0.5
            w_svd = 0.5
            print("   ⚖️ Strategy: Balanced (Mix 50-50)")
        else:
            # Eski Kullanıcı: Zevkini biliyoruz, SVD'ye güven.
            w_content = 0.3
            w_svd = 0.7
            print("   ⚖️ Strategy: Expert User (Trusting SVD 70%)")

        # =========================================================
        # 3. HİBRİT SKORLAMA
        # =========================================================
        hybrid_scores = []
        for idx, row in candidates.iterrows():
            # Content Skoru (0-5 arası)
            content_score = row['Estimated Prediction']

            # SVD Skoru (Kullanıcı bu filmi sever mi?)
            user_pred = self.svd_model.predict_rating(user_id, row['MovieId'])

            # Dinamik Formül
            final_score = (content_score * w_content) + (user_pred * w_svd)
            hybrid_scores.append(final_score)

        # Listeyi güncelle
        candidates['Estimated Prediction'] = hybrid_scores

        # =========================================================
        # 4. BAĞLAM VE FİZİKSEL FİLTRELEME (Mood + Bayes + DePaul)
        # =========================================================
        final = self.context_filter.apply_contextual_filtering(
            candidates,
            user_id=user_id,
            mood=mood,
            device=device,
            watching_with=watching_with
        )

        return final.head(top_n)

    def search_movies(self, query, limit=20):
        if not query or len(query) < 2: return []
        if self.movies is None: return []
        all_titles = self.movies['title'].sort_values().unique().tolist()
        query = query.lower()
        matches = [t for t in all_titles if query in str(t).lower()]
        return matches[:limit]


if __name__ == "__main__":
    sys = MovieRecommendationSystem()
    if sys.initialize():
        recs = sys.recommend(1, mood='happy', device='tv', watching_with='family')
        print(recs[['Title', 'Genres', 'Estimated Prediction']])