import gradio as gr
import pandas as pd
from hybrid import MovieRecommendationSystem

# ==========================================
# SİSTEM BAŞLATMA
# ==========================================
print("🚀 Initializing Recommendation System...")
system = MovieRecommendationSystem()
is_initialized = system.initialize()


# ==========================================
# FONKSİYONLAR
# ==========================================

def format_results(recs):
    if recs.empty:
        return pd.DataFrame({"Message": ["Kriterlere uygun film bulunamadı."]})
    recs['Estimated Prediction'] = recs['Estimated Prediction'].round(2)
    return recs[['Title', 'Genres', 'Estimated Prediction']]


def update_movie_dropdown(query):
    """Kullanıcı yazdıkça çalışır ve Dropdown'ı günceller"""
    if not query:
        return gr.Dropdown(choices=[])

    # Backend'den arama yap
    matches = system.search_movies(query, limit=20)

    # Dropdown'ın içeriğini güncelle, otomatik olarak ilkini seçme (value=None)
    # interactive=True önemli, böylece listeden seçilebilir.
    return gr.Dropdown(choices=matches, value=None, interactive=True)


def recommend_by_movie_ui(movie_title, user_id, mood, device, watching_with, top_n):
    # user_id parametresi eklendi ^
    if not movie_title:
        return pd.DataFrame({"Uyarı": ["Lütfen arama yaptıktan sonra listeden bir film seçiniz."]})

    try:
        recs = system.recommend_by_movie(
            movie_title=movie_title,
            user_id=int(user_id),  # Backend'e gönderiyoruz
            mood=mood,
            device=device,
            watching_with=watching_with,
            top_n=int(top_n)
        )
        return format_results(recs)
    except KeyError:
        return pd.DataFrame({"Hata": ["Seçilen film veritabanında bulunamadı."]})
    except Exception as e:
        return pd.DataFrame({"Hata": [f"Sistem hatası: {str(e)}"]})


def recommend_by_user_ui(user_id, mood, device, watching_with, top_n):
    try:
        recs = system.recommend(
            user_id=int(user_id),
            mood=mood,
            device=device,
            watching_with=watching_with,
            top_n=int(top_n)
        )
        return format_results(recs)
    except Exception as e:
        return pd.DataFrame({"Error": [str(e)]})


# ==========================================
# ARAYÜZ
# ==========================================

custom_css = """
#heading {text-align: center; color: #2d3748;}
#subheading {text-align: center; color: #718096; margin-bottom: 20px;}
"""

with gr.Blocks(theme=gr.themes.Soft(), css=custom_css, title="🎬 Contextual Recommender") as demo:
    gr.Markdown("# 🎬 Contextual Hybrid Movie Recommendation System", elem_id="heading")
    gr.Markdown("**Hybrid | Context-Aware | Personalized**", elem_id="subheading")

    # --- ORTAK AYARLAR ---
    with gr.Row(variant="panel"):
        gr.Markdown("### 🌍 Context (Bağlam) Ayarları")

    with gr.Row():
        mood = gr.Dropdown(["normal", "happy", "sad", "fearful", "excited", "bored"], value="normal", label="Mood")
        device = gr.Dropdown(["phone", "desktop", "tv"], value="desktop", label="Device")
        watching_with = gr.Dropdown(["alone", "family", "friends"], value="alone", label="Watching With")
        top_n = gr.Slider(5, 30, value=10, step=1, label="Öneri Sayısı")

    with gr.Tabs():
        # TAB 1: USER ID
        with gr.TabItem("👤 By User ID"):
            with gr.Row():
                user_input = gr.Number(label="User ID", value=1, precision=0)
                btn_user = gr.Button("🎯 Recommend for User", variant="primary")

            output_user = gr.Dataframe(headers=["Title", "Genres", "Estimated Prediction"], label="Recommendations")

            btn_user.click(
                recommend_by_user_ui,
                inputs=[user_input, mood, device, watching_with, top_n],
                outputs=output_user
            )

        # TAB 2: MOVIE NAME (DÜZELTİLMİŞ KISIM)
        with gr.TabItem("🎥 By Movie Name + User Preference"):
            gr.Markdown(
                "Seçtiğiniz filme benzeyen, **ama aynı zamanda sizin (User ID) zevkinize de uyan** filmleri önerir.")

            with gr.Row():
                # Hem Film Arama Kutusu
                with gr.Column(scale=2):
                    search_box = gr.Textbox(label="🔍 Film Ara", placeholder="Film ismi yazın...", lines=1)
                    movie_dropdown = gr.Dropdown(label="📽️ Filmi Seçin", choices=[], interactive=True)

                # Hem de User ID Kutusu
                with gr.Column(scale=1):
                    user_input_2 = gr.Number(label="Senin User ID'n", value=1, precision=0)

            # Arama fonksiyonu tetikleyici
            search_box.change(fn=update_movie_dropdown, inputs=search_box, outputs=movie_dropdown)

            btn_movie = gr.Button("🎬 Recommend (Hybrid)", variant="primary")
            output_movie = gr.Dataframe(headers=["Title", "Genres", "Estimated Prediction"], label="Recommendations")

            # Click olayına user_input_2 eklendi
            btn_movie.click(
                recommend_by_movie_ui,
                inputs=[movie_dropdown, user_input_2, mood, device, watching_with, top_n],
                outputs=output_movie
            )

if __name__ == "__main__":
    demo.launch()