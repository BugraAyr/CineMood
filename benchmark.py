#!/usr/bin/env python
# coding: utf-8

"""
===================================================================================
BENCHMARK SUITE FOR HYBRID MOVIE RECOMMENDATION SYSTEM
===================================================================================
Bu script, hybrid.py içerisindeki öneri sisteminin performansını ölçer.

Ölçülen Metrikler:
1. RMSE (Root Mean Squared Error)
2. MAE (Mean Absolute Error)
3. Precision@K
4. Recall@K
5. F1-Score
6. ROC - AUC Curve
===================================================================================
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from collections import defaultdict
from surprise import accuracy
from surprise.model_selection import KFold, train_test_split
from sklearn.metrics import roc_curve, auc, precision_recall_curve

# hybrid.py dosyasından sınıfları içe aktar
try:
    from hybrid import MovieRecommendationSystem
except ImportError:
    print("HATA: 'hybrid.py' dosyası bulunamadı veya import edilemedi.")
    exit()


class BenchmarkRunner:
    def __init__(self):
        print("📊 Benchmark Suite Başlatılıyor...")
        self.system = MovieRecommendationSystem()

        # Sistemi sadece verileri yüklemek için initialize et
        # (Tam model eğitimi benchmark fonksiyonlarında yapılacak)
        if not self.system.data_loader:
            self.system.initialize()

        self.algo = self.system.collab_model.algo
        self.data = self.system.collab_model.algo.trainset  # Bu trick, veriye erişim sağlar

        # Surprise dataset objesini yeniden oluştur (Validation için)
        from surprise import Reader, Dataset
        reader = Reader(rating_scale=(0.5, 5.0))
        self.dataset = Dataset.load_from_df(
            self.system.data_loader.ratings[['userId', 'movieId', 'rating']],
            reader
        )

    def evaluate_prediction_accuracy(self):
        """RMSE ve MAE hesaplar (5-Fold Cross Validation)"""
        print("\n" + "=" * 60)
        print("1️⃣ PREDICTION ACCURACY (RMSE & MAE)")
        print("=" * 60)

        kf = KFold(n_splits=5, random_state=42)
        rmse_scores = []
        mae_scores = []

        for i, (trainset, testset) in enumerate(kf.split(self.dataset)):
            self.algo.fit(trainset)
            predictions = self.algo.test(testset)

            rmse = accuracy.rmse(predictions, verbose=False)
            mae = accuracy.mae(predictions, verbose=False)

            rmse_scores.append(rmse)
            mae_scores.append(mae)
            print(f"   Fold {i + 1}: RMSE={rmse:.4f}, MAE={mae:.4f}")

        avg_rmse = np.mean(rmse_scores)
        avg_mae = np.mean(mae_scores)

        print("-" * 60)
        print(f"✅ Average RMSE: {avg_rmse:.4f}")
        print(f"✅ Average MAE:  {avg_mae:.4f}")

        return avg_rmse, avg_mae

    def get_top_n_predictions(self, predictions, n=10):
        """Her kullanıcı için Top-N tahminlerini döndürür"""
        top_n = defaultdict(list)
        for uid, iid, true_r, est, _ in predictions:
            top_n[uid].append((iid, est, true_r))

        # Sırala ve ilk n tanesini al
        for uid, user_ratings in top_n.items():
            user_ratings.sort(key=lambda x: x[1], reverse=True)
            top_n[uid] = user_ratings[:n]

        return top_n

    def evaluate_ranking_metrics(self, k=10, threshold=3.5):
        """Precision@K, Recall@K ve F1-Score hesaplar"""
        print("\n" + "=" * 60)
        print(f"2️⃣ RANKING METRICS (@K={k}, Threshold={threshold})")
        print("=" * 60)

        # Train/Test Split (%80 Train, %20 Test)
        trainset, testset = train_test_split(self.dataset, test_size=0.20, random_state=42)
        self.algo.fit(trainset)
        predictions = self.algo.test(testset)

        top_n = self.get_top_n_predictions(predictions, n=k)

        precisions = dict()
        recalls = dict()

        for uid, user_ratings in top_n.items():
            # İlgili filmler (Gerçek puanı threshold üstü olanlar)
            n_rel = sum((true_r >= threshold) for (_, _, true_r) in user_ratings)

            # Toplam test setindeki ilgili filmlerin sayısı
            # (Bu kullanıcı için test setindeki toplam pozitif film sayısı)
            user_history = [r for u, i, r in testset if u == uid]
            n_rel_total = sum((r >= threshold) for r in user_history)

            # Precision: Önerilenlerin kaçı ilgili?
            precisions[uid] = n_rel / k if k > 0 else 0

            # Recall: İlgili filmlerin kaçını yakaladık?
            recalls[uid] = n_rel / n_rel_total if n_rel_total > 0 else 0

        avg_precision = sum(precisions.values()) / len(precisions)
        avg_recall = sum(recalls.values()) / len(recalls)

        # F1 Score
        if (avg_precision + avg_recall) > 0:
            f1_score = 2 * (avg_precision * avg_recall) / (avg_precision + avg_recall)
        else:
            f1_score = 0

        print(f"✅ Precision@{k}: {avg_precision:.4f}")
        print(f"✅ Recall@{k}:    {avg_recall:.4f}")
        print(f"✅ F1-Score:      {f1_score:.4f}")

        return avg_precision, avg_recall, f1_score

    def plot_roc_curve(self, threshold=3.5):
        """ROC Curve ve AUC hesaplar ve çizer"""
        print("\n" + "=" * 60)
        print("3️⃣ ROC CURVE & AUC ANALYSIS")
        print("=" * 60)

        # Train/Test Split
        trainset, testset = train_test_split(self.dataset, test_size=0.20, random_state=42)
        self.algo.fit(trainset)
        predictions = self.algo.test(testset)

        y_true = []
        y_scores = []

        for _, _, true_r, est, _ in predictions:
            # Binary Classification: Threshold üstü 1, altı 0
            y_true.append(1 if true_r >= threshold else 0)
            y_scores.append(est)

        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)

        print(f"✅ AUC Score: {roc_auc:.4f}")

        # Plot
        plt.figure(figsize=(10, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC)')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.savefig('benchmark_roc_curve.png')
        print("   📈 ROC Curve saved as 'benchmark_roc_curve.png'")
        plt.show()

    def run_full_benchmark(self):
        """Tüm testleri çalıştırır"""

        # 1. Doğruluk Testleri
        rmse, mae = self.evaluate_prediction_accuracy()

        # 2. Sıralama Testleri
        prec, rec, f1 = self.evaluate_ranking_metrics(k=10, threshold=3.5)

        # 3. ROC Analizi
        self.plot_roc_curve(threshold=3.5)

        # 4. Özet Raporu Görselleştir
        self.plot_summary(rmse, mae, prec, rec, f1)

    def plot_summary(self, rmse, mae, prec, rec, f1):
        """Sonuçları Bar Chart olarak çizer"""
        metrics = ['RMSE (Lower is better)', 'MAE (Lower is better)',
                   'Precision@10', 'Recall@10', 'F1-Score']
        values = [rmse, mae, prec, rec, f1]
        colors = ['#e74c3c', '#e74c3c', '#2ecc71', '#2ecc71', '#3498db']

        plt.figure(figsize=(12, 6))
        bars = plt.bar(metrics, values, color=colors)

        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2., height,
                     f'{height:.4f}',
                     ha='center', va='bottom')

        plt.title('System Performance Metrics Summary')
        plt.ylim(0, max(values) * 1.2)
        plt.grid(axis='y', alpha=0.3)
        plt.savefig('benchmark_summary.png')
        print("\n   📊 Summary chart saved as 'benchmark_summary.png'")
        plt.show()


if __name__ == "__main__":
    benchmark = BenchmarkRunner()
    benchmark.run_full_benchmark()