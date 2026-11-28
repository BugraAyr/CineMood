import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from collections import Counter
from hybrid import MovieRecommendationSystem

# Scientific Libraries
from surprise import accuracy
from surprise.model_selection import KFold
from surprise import Reader, Dataset
from sklearn.metrics import roc_curve, auc

# =============================================================================
# CONFIGURATION
# =============================================================================
plt.style.use('seaborn-v0_8-paper')
sns.set_theme(style="whitegrid", font_scale=1.2)
RESULTS_DIR = "academic_results"

if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR)

print("=" * 80)
print("🔬 ACADEMIC BENCHMARK: DIVERSITY & NOVELTY FOCUS")
print("=" * 80)

# Initialize System
system = MovieRecommendationSystem()
if not system.initialize():
    raise RuntimeError("System initialization failed.")


# =============================================================================
# HELPER METRICS
# =============================================================================
def calculate_novelty(recommended_items, item_popularity):
    """
    Calculates Mean Self-Information (Novelty).
    High Novelty = System recommends niche/unpopular items.
    Low Novelty = System recommends blockbusters.
    """
    novelty_scores = []
    for iid in recommended_items:
        # Probability of the item being observed in the training set
        # We add a small epsilon to avoid log(0)
        p_i = item_popularity.get(iid, 0.0)
        if p_i > 0:
            self_info = -np.log2(p_i)
        else:
            self_info = 0  # Should not happen if item exists
        novelty_scores.append(self_info)

    return np.mean(novelty_scores) if novelty_scores else 0.0


def calculate_shannon_entropy(genres_list):
    """
    Calculates Shannon Entropy for Genre Diversity.
    High Entropy = Balanced distribution across many genres.
    Low Entropy = Dominated by one genre (e.g., only Drama).
    """
    counts = Counter(genres_list)
    total = sum(counts.values())
    entropy = 0.0
    for count in counts.values():
        p = count / total
        if p > 0:
            entropy -= p * np.log2(p)
    return entropy


# =============================================================================
# EXPERIMENT: COMPREHENSIVE DIVERSITY ANALYSIS
# =============================================================================
def exp_detailed_diversity():
    print("\n[Analysis] Generating Detailed Diversity & Novelty Table...")

    # 1. Pre-calculate Item Popularity (Probability Distribution)
    # Count how many times each movie was rated in the dataset
    item_counts = system.ratings['movieId'].value_counts(normalize=True).to_dict()

    # 2. Simulate Recommendations for a population (e.g., 50 Users)
    sample_users = system.ratings['userId'].unique()[:50]

    all_rec_movie_ids = []
    all_rec_genres = []
    unique_movies = set()

    print(f"   ⏳ Sampling {len(sample_users)} users...")

    for uid in sample_users:
        recs = system.recommend(uid, top_n=10)
        if not recs.empty:
            # Collect Movie IDs (We need to map Titles back to IDs for Novelty)
            # Note: The UI returns Titles, so we do a reverse lookup or use the dataframe index if available.
            # Here we assume the system can return IDs or we map roughly.
            # For accuracy, we will pull IDs from the internal candidate generation step if possible,
            # but here we will approximate using titles from the main dataframe.

            for title in recs['Movie Title' if 'Movie Title' in recs.columns else 'Title']:
                # Find ID
                match = system.movies[system.movies['title'] == title]
                if not match.empty:
                    mid = match.iloc[0]['movieId']
                    all_rec_movie_ids.append(mid)
                    unique_movies.add(mid)

            # Collect Genres
            for g_str in recs['Genres']:
                all_rec_genres.extend(str(g_str).split('|'))

    # 3. Calculate Metrics

    # A) Catalog Coverage
    total_items = len(system.movies)
    coverage = len(unique_movies) / total_items

    # B) Novelty (Mean Self-Information)
    novelty_score = calculate_novelty(all_rec_movie_ids, item_counts)

    # C) Diversity (Shannon Entropy)
    entropy_score = calculate_shannon_entropy(all_rec_genres)

    # 4. Create the TABLE
    metrics_data = {
        "Metric": ["Catalog Coverage", "Novelty (Self-Info)", "Genre Entropy"],
        "Score": [coverage, novelty_score, entropy_score],
        "Ideal Trend": ["Higher is better", "Higher = Niche Items", "Higher = More Diverse"],
        "Interpretation": [
            f"{(coverage * 100):.2f}% of catalog used",
            "Surprise factor (Bits)",
            "Distribution balance"
        ]
    }

    df_metrics = pd.DataFrame(metrics_data)

    # PRINT TABLE TO CONSOLE
    print("\n" + "=" * 60)
    print("📊 DIVERSITY & NOVELTY TABLE")
    print("=" * 60)
    print(df_metrics.to_string(index=False))
    print("=" * 60 + "\n")

    # 5. VISUALIZATION
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Plot A: Bar Chart for Normalized Metrics
    # Normalize Novelty (typically 0-15) and Entropy (typically 0-5) for visualization comparison
    # Coverage is 0-1.
    sns.barplot(x="Metric", y="Score", data=df_metrics, ax=axes[0], palette="viridis")
    axes[0].set_title("Diversity Indicators (Raw Scores)")
    axes[0].set_ylim(0, max(novelty_score, entropy_score) + 2)

    for i, v in enumerate(df_metrics["Score"]):
        axes[0].text(i, v + 0.1, f"{v:.4f}", ha='center', fontweight='bold')

    # Plot B: Genre Distribution (The Source of Entropy)
    top_genres = pd.Series(all_rec_genres).value_counts().head(10)
    axes[1].pie(top_genres, labels=top_genres.index, autopct='%1.1f%%', startangle=140,
                colors=sns.color_palette("pastel"))
    axes[1].set_title(f"Genre Distribution (Entropy: {entropy_score:.2f})")

    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/Exp3_Detailed_Diversity.png", dpi=300)
    print(f"   ✅ Graph Saved: {RESULTS_DIR}/Exp3_Detailed_Diversity.png")


# =============================================================================
# STANDARD CHECKS (Keep Accuracy & Context for completeness)
# =============================================================================
def quick_checks():
    # Context Check (Godfather)
    godfather = system.movies[system.movies['title'].str.contains("Godfather", na=False)].iloc[0]
    base_df = pd.DataFrame({
        'Title': [godfather['title']], 'Genres': [godfather['genres']],
        'runtime_category': [godfather['runtime_category']], 'Estimated Prediction': [4.0]
    })

    print("\n[Check] Context Robustness...")
    scenarios = [("Sad+TV (Boost)", "sad", "tv"), ("Fear+Phone (Penalty)", "fearful", "phone")]
    for label, m, d in scenarios:
        res = system.context_filter.apply_contextual_filtering(base_df.copy(), 1, m, d, 'alone')
        print(f"   {label}: {res.iloc[0]['Estimated Prediction']:.2f}")


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    exp_detailed_diversity()
    quick_checks()