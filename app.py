import streamlit as st
import pandas as pd
import joblib
from scraper import scrape_steam_game # Import our scraper

# 1. PAGE CONFIG
st.set_page_config(page_title="AI Game Lab", page_icon="🧪", layout="wide")

# 2. LOAD RESOURCES
@st.cache_resource
def load_ai_model():
    try:
        return joblib.load('fps_ai_model.pkl')
    except:
        return None

@st.cache_data
def load_csv_data():
    try:
        c = pd.read_csv('components.csv')
        g = pd.read_csv('games.csv')
        return c, g
    except:
        return None, None

model = load_ai_model()
df_comps, df_games = load_csv_data()

# 3. SIDEBAR - PC BUILDER
with st.sidebar:
    st.header("🖥️ Your AI Rig")
    if df_comps is not None:
        cpu_list = df_comps[df_comps['Type'] == 'CPU']['Part_Name'].tolist()
        gpu_list = df_comps[df_comps['Type'] == 'GPU']['Part_Name'].tolist()
        
        sel_cpu = st.selectbox("CPU", cpu_list)
        sel_gpu = st.selectbox("GPU", gpu_list)
        ram_gb = st.slider("RAM (GB)", 4, 64, 16)
        
        # Get Scores
        u_cpu_score = df_comps[df_comps['Part_Name'] == sel_cpu]['Benchmark_Score'].values[0]
        u_gpu_score = df_comps[df_comps['Part_Name'] == sel_gpu]['Benchmark_Score'].values[0]
        
        st.caption(f"Hardware Power: GPU {u_gpu_score} | CPU {u_cpu_score}")
    else:
        st.error("Data missing.")
        st.stop()

# 4. TABS INTERFACE
tab1, tab2 = st.tabs(["🎮 FPS Predictor", "🌐 Web Scraper"])

# --- TAB 1: AI PREDICTION ---
with tab1:
    st.title("🤖 AI Performance Predictor")
    
    if df_games is not None:
        game_choice = st.selectbox("Select a Game", df_games['Title'].tolist())
        game_data = df_games[df_games['Title'] == game_choice].iloc[0]
        
        if st.button("Run AI Prediction"):
            if model:
                # Prepare input for AI: [User_GPU, User_CPU, Game_Rec_GPU, Game_Rec_CPU]
                input_data = pd.DataFrame({
                    'User_GPU': [u_gpu_score],
                    'User_CPU': [u_cpu_score],
                    'Game_Req_GPU': [game_data['Rec_GPU_Score']],
                    'Game_Req_CPU': [game_data['Rec_CPU_Score']]
                })
                
                # Predict
                predicted_fps = model.predict(input_data)[0]
                
                # Display
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Predicted FPS", f"{int(predicted_fps)} FPS")
                    st.progress(min(int(predicted_fps)/144, 1.0))
                with col2:
                    if predicted_fps > 60:
                        st.success("Result: Smooth Gameplay")
                    elif predicted_fps > 30:
                        st.warning("Result: Playable")
                    else:
                        st.error("Result: Laggy")
            else:
                st.error("AI Model not found! Run 'train_ai.py' first.")

# --- TAB 2: WEB SCRAPER ---
with tab2:
    st.title("🌐 Steam Requirement Scraper")
    st.write("Paste a Steam Store URL to fetch raw system requirements.")
    
    url_input = st.text_input("Steam URL", placeholder="https://store.steampowered.com/app/...")
    
    if st.button("Scrape Data"):
        if "store.steampowered.com" in url_input:
            with st.spinner("Scraping Steam..."):
                title, raw_data = scrape_steam_game(url_input)
                
                if raw_data:
                    st.success(f"Scraped: {title}")
                    st.text_area("Raw Requirements Found:", raw_data, height=300)
                    st.info("💡 You can now manually parse this text to add it to your games.csv file!")
                else:
                    st.error("Could not find requirements section.")
        else:
            st.warning("Please enter a valid Steam URL.")