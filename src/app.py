import gradio as gr
import pandas as pd
from hybrid import MovieRecommendationSystem

# ==========================================
# 1. SYSTEM INITIALIZATION
# ==========================================
print("🚀 STARTING INTERFACE...")
system = MovieRecommendationSystem()

try:
    is_ready = system.initialize()
except Exception as e:
    print(f"⚠️ CRITICAL ERROR: {e}")
    is_ready = False

if is_ready:
    print("✅ Interface Ready!")
else:
    print("❌ Error: System failed to load.")


# ==========================================
# 2. UI LOGIC FUNCTIONS
# ==========================================

def format_df(df):
    """Formats the dataframe for display."""
    if df.empty:
        return pd.DataFrame(columns=["Status"], data=[["No movies found matching criteria."]])

    # Rename columns to English for the UI
    df = df.rename(columns={
        'Title': 'Movie Title',
        'Genres': 'Genres',
        'Estimated Prediction': 'Hybrid Score'
    })

    # Round the score
    df['Hybrid Score'] = df['Hybrid Score'].round(2)
    return df[['Movie Title', 'Genres', 'Hybrid Score']]


def ui_recommend_user(user_id, mood, device, watching_with, top_n):
    """User-based recommendation logic."""
    if not is_ready:
        return pd.DataFrame([["System Not Loaded"]], columns=["Error"])

    try:
        recs = system.recommend(int(user_id), mood, device, watching_with, int(top_n))
        return format_df(recs)
    except Exception as e:
        return pd.DataFrame([[str(e)]], columns=["Error"])


def ui_recommend_hybrid(movie_name, user_id, mood, device, watching_with, top_n):
    """Hybrid (Item+User) recommendation logic."""
    if not is_ready:
        return pd.DataFrame([["System Not Loaded"]], columns=["Error"])

    if not movie_name:
        return pd.DataFrame([["Please select a movie."]], columns=["Warning"])

    try:
        recs = system.recommend_by_movie(movie_name, int(user_id), mood, device, watching_with, int(top_n))
        return format_df(recs)
    except Exception as e:
        return pd.DataFrame([[str(e)]], columns=["Error"])


def ui_search_movie(query):
    """Dynamic search dropdown logic."""
    if not is_ready or not query:
        return gr.Dropdown(choices=[])

    matches = system.search_movies(query, limit=20)
    return gr.Dropdown(choices=matches, value=matches[0] if matches else None)


# ==========================================
# 3. GRADIO UI DESIGN
# ==========================================
theme = gr.themes.Soft(primary_hue="indigo")

with gr.Blocks(theme=theme, title="🎬 Robust Recommender") as demo:
    gr.Markdown("# 🎬 Context-Aware Movie Recommender")

    # --- Context Bar ---
    with gr.Row(variant="panel"):
        gr.Markdown("### 🌍 Environment & Context Settings")

    with gr.Row():
        mood_in = gr.Dropdown(
            choices=["normal", "happy", "sad", "fearful", "excited", "bored"],
            value="normal",
            label="Mood"
        )
        device_in = gr.Dropdown(
            choices=["phone", "desktop", "tv", "tablet"],
            value="desktop",
            label="Device"
        )
        partner_in = gr.Dropdown(
            choices=["alone", "family", "friends", "partner"],
            value="alone",
            label="Companion"
        )
        top_n_in = gr.Slider(
            minimum=1,
            maximum=30,
            value=10,
            step=1,
            label="Count (Top N)"
        )

    # --- Tabs ---
    with gr.Tabs():
        # TAB 1: PERSONAL
        with gr.TabItem("👤 Personal (User-Based)"):
            with gr.Row():
                user_id_in = gr.Number(value=1, label="User ID")
                btn_user = gr.Button("🎲 Recommend", variant="primary")

            output_user = gr.Dataframe(label="Results")

            btn_user.click(
                ui_recommend_user,
                inputs=[user_id_in, mood_in, device_in, partner_in, top_n_in],
                outputs=output_user
            )

        # TAB 2: HYBRID
        with gr.TabItem("🎥 Hybrid (Movie + User)"):
            with gr.Row():
                with gr.Column(scale=2):
                    search_box = gr.Textbox(
                        placeholder="Search movie...",
                        label="Search Movie"
                    )
                    movie_dropdown = gr.Dropdown(
                        label="Selected Movie",
                        interactive=True
                    )
                with gr.Column(scale=1):
                    user_id_hybrid = gr.Number(value=1, label="User ID")
                    btn_hybrid = gr.Button("🔍 Analyze & Recommend", variant="primary")

            output_hybrid = gr.Dataframe(label="Results")

            # Interactions
            search_box.change(ui_search_movie, inputs=search_box, outputs=movie_dropdown)
            btn_hybrid.click(
                ui_recommend_hybrid,
                inputs=[movie_dropdown, user_id_hybrid, mood_in, device_in, partner_in, top_n_in],
                outputs=output_hybrid
            )

if __name__ == "__main__":
    demo.launch()