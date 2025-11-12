import streamlit as st
from transformers import pipeline
import emoji
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import altair as alt
from wordcloud import WordCloud
import io
import base64
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import sqlite3
import hashlib

# --- Load models once at startup ---
@st.cache_resource
def load_emotion_model():
    return pipeline("text-classification", model="bhadresh-savani/distilbert-base-uncased-emotion")

@st.cache_resource
def load_summarizer_model():
    return pipeline("summarization", model="facebook/bart-large-cnn")

emotion_model = load_emotion_model()
summarizer_model = load_summarizer_model()

# --- Emotion Mapping ---
emoji_map = {
    "Joy": "😄",
    "Sadness": "😢",
    "Anger": "😠",
    "Fear": "😨",
    "Love": "❤",
    "Surprise": "😮"
}

tips_map = {
    "Joy": "Great job! Keep doing what makes you happy. Share your positivity with others.",
    "Sadness": "It's okay to feel sad. Try talking to a friend or doing something you enjoy. Consider journaling more to process your feelings.",
    "Anger": "Take a deep breath. Physical activity or meditation can help manage anger. Reflect on what triggered it.",
    "Fear": "Fear is natural. Break down the issue into smaller steps. Seek support if needed.",
    "Love": "Cherish these feelings! Express gratitude to those you care about.",
    "Surprise": "Surprises can be exciting. Embrace the unexpected and see where it leads."
}

# --- Database Setup (SQLite) ---
conn = sqlite3.connect('journal.db', check_same_thread=False)
c = conn.cursor()
c.execute('''CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY, password TEXT)''')
c.execute('''CREATE TABLE IF NOT EXISTS entries 
             (id INTEGER PRIMARY KEY, username TEXT, date DATETIME, entry TEXT, emotion TEXT, score REAL, summary TEXT)''')
conn.commit()

# --- Helper Functions ---
def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def register_user(username, password):
    hashed = hash_password(password)
    try:
        c.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, hashed))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False

def login_user(username, password):
    hashed = hash_password(password)
    c.execute("SELECT * FROM users WHERE username=? AND password=?", (username, hashed))
    return c.fetchone() is not None

def save_entry(username, entry, emotion, score, summary):
    date = datetime.now()
    c.execute("INSERT INTO entries (username, date, entry, emotion, score, summary) VALUES (?, ?, ?, ?, ?, ?)",
              (username, date, entry, emotion, score, summary))
    conn.commit()

def load_entries(username):
    c.execute("SELECT * FROM entries WHERE username=? ORDER BY date DESC", (username,))
    columns = ['id', 'username', 'date', 'entry', 'emotion', 'score', 'summary']
    rows = c.fetchall()
    if not rows:
        return pd.DataFrame(columns=columns)
    df = pd.DataFrame(rows, columns=columns)
    df['date'] = pd.to_datetime(df['date'])
    return df

def delete_entry(entry_id):
    c.execute("DELETE FROM entries WHERE id=?", (entry_id,))
    conn.commit()

def generate_pdf_report(df):
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter
    pdf.drawString(100, height - 50, "Mental Health Journal Report")
    y = height - 80
    for _, row in df.iterrows():
        date_str = row['date'].strftime('%Y-%m-%d %H:%M:%S') if not pd.isna(row['date']) else 'Unknown'
        pdf.drawString(100, y, f"Date: {date_str}")
        pdf.drawString(100, y-20, f"Emotion: {row.get('emotion','')} ({row.get('score','')}%)")
        pdf.drawString(100, y-40, f"Entry: {str(row.get('entry',''))[:100]}...")
        pdf.drawString(100, y-60, f"Summary: {row.get('summary','')}")
        y -= 100
        if y < 120:
            pdf.showPage()
            y = height - 50
    pdf.save()
    buffer.seek(0)
    return buffer

def generate_wordcloud(text):
    if not text:
        text = "no data"
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.axis("off")
    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format='png')
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.getvalue()).decode()

# --- Session State ---
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'username' not in st.session_state:
    st.session_state.username = None
if 'theme' not in st.session_state:
    st.session_state.theme = 'light'

# --- Theme Switcher ---
def set_theme(theme):
    st.session_state.theme = theme
    st.rerun()

# --- Streamlit Config ---
st.set_page_config(page_title="AI Mental Health Journal Analyzer", page_icon="🧠", layout="wide")

# --- Login/Register ---
if not st.session_state.logged_in:
    st.title("Welcome to AI Mental Health Journal Analyzer 🇮🇳")
    tab1, tab2 = st.tabs(["Login", "Register"])
    
    with tab1:
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.button("Login"):
            if login_user(username, password):
                st.session_state.logged_in = True
                st.session_state.username = username
                st.success("Logged in successfully!")
                st.rerun()
            else:
                st.error("Invalid username or password")
    
    with tab2:
        new_username = st.text_input("New Username")
        new_password = st.text_input("New Password", type="password")
        if st.button("Register"):
            if register_user(new_username, new_password):
                st.success("Registered successfully! Please login.")
            else:
                st.error("Username already exists")

else:
    # Sidebar
    st.sidebar.title(f"Welcome, {st.session_state.username}")
    if st.sidebar.button("Logout"):
        st.session_state.logged_in = False
        st.session_state.username = None
        st.rerun()

    st.sidebar.selectbox("Theme", ['light', 'dark'], index=0 if st.session_state.theme == 'light' else 1, on_change=set_theme, args=(st.session_state.theme,))
    page = st.sidebar.radio("Navigation", ["Dashboard", "Journal Analyzer", "Journal History", "Emotion Trends", "Insights & Word Cloud", "Tips & Resources", "About"])

    # Apply simple dark theme CSS if chosen
    if st.session_state.theme == 'dark':
        st.markdown("""
        <style>
            section[data-testid="stSidebar"] {background-color: #333;}
            .stApp {background-color: #111; color: #eee;}
            .stTextInput, .stTextArea {background-color: #222; color: #eee;}
        </style>
        """, unsafe_allow_html=True)

    # --- Dashboard ---
    if page == "Dashboard":
        st.title("📊 Dashboard")
        df = load_entries(st.session_state.username)
        if not df.empty:
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Entries", len(df))
            dominant = df['emotion'].mode()[0] if not df['emotion'].mode().empty else "N/A"
            col2.metric("Dominant Emotion", dominant)
            col3.metric("Average Confidence", f"{df['score'].mean():.2f}%" if not df['score'].empty else "N/A")
            st.subheader("Most Recent Entry")
            recent = df.iloc[0]
            date_str = recent['date'].strftime('%Y-%m-%d %H:%M:%S') if not pd.isna(recent['date']) else 'Unknown'
            st.write(f"🗓️ {date_str}")
            st.write(f"Emotion: {recent.get('emotion','')} {emoji_map.get(recent.get('emotion',''), '🧠')}")
            st.write(recent.get('entry','')[:200] + "...")
        else:
            st.info("Start journaling to view insights here!")

    # --- Journal Analyzer ---
    elif page == "Journal Analyzer":
        st.title("🧠 Journal Analyzer")
        prompts = ["What made you smile today?", "What challenges did you face?", "What are you grateful for?"]
        st.info(f"Daily Prompt: {prompts[datetime.now().day % 3]}")
        user_input = st.text_area("📝 Write about your day:", height=200, placeholder="e.g., I felt anxious about my project but proud I finished it.")
        if st.button("Analyze & Save"):
            if user_input.strip():
                with st.spinner("Analyzing..."):
                    try:
                        result = emotion_model(user_input)[0]
                        label = result.get("label", "Unknown").capitalize()
                        score = round(result.get("score", 0) * 100, 2)
                    except Exception as e:
                        st.error(f"Emotion model error: {e}")
                        label = "Unknown"
                        score = 0.0
                    try:
                        summary = summarizer_model(user_input, max_length=100, min_length=30, do_sample=False)[0]['summary_text']
                    except Exception:
                        summary = ""
                    st.subheader(f"Detected Emotion: {label} {emoji_map.get(label, '🧠')}")
                    st.progress(score / 100 if score else 0)
                    st.caption(f"Confidence: {score}%")
                    if summary:
                        st.write("**Summary:**", summary)
                    save_entry(st.session_state.username, user_input, label, score, summary)
                    st.success("Entry saved successfully!")
                    st.info(tips_map.get(label, "Keep journaling to track your moods!"))
            else:
                st.warning("Please enter your journal entry first!")

    # --- Journal History Page ---
    elif page == "Journal History":
        st.title("📚 Journal History")
        st.write("View, edit, or delete your past journal entries.")
        df = load_entries(st.session_state.username)
        if not df.empty:
            for _, row in df.iterrows():
                date_str = row['date'].strftime('%Y-%m-%d %H:%M:%S') if not pd.isna(row['date']) else 'Unknown'
                with st.expander(f"Entry on {date_str} - {row.get('emotion','')} {emoji_map.get(row.get('emotion',''), '🧠')}"):
                    entry_text = st.text_area("Edit Entry", row.get('entry',''), key=f"edit_{row['id']}")
                    st.caption(f"Confidence: {row.get('score','')}%")
                    st.write("Summary:", row.get('summary',''))
                    col1, col2 = st.columns(2)
                    if col1.button("Update", key=f"update_{row['id']}"):
                        c.execute("UPDATE entries SET entry=? WHERE id=?", (entry_text, row['id']))
                        conn.commit()
                        st.success("Updated!")
                        st.rerun()
                    if col2.button("Delete", key=f"delete_{row['id']}"):
                        delete_entry(row['id'])
                        st.success("Deleted!")
                        st.rerun()
            col1, col2 = st.columns(2)
            if col1.button("Export to CSV"):
                csv = df.to_csv(index=False)
                st.download_button("Download CSV", csv, "journal_history.csv", "text/csv")
            if col2.button("Export to PDF"):
                pdf_buffer = generate_pdf_report(df)
                st.download_button("Download PDF", pdf_buffer, "journal_report.pdf", "application/pdf")
            uploaded_file = st.file_uploader("Import from CSV", type="csv")
            if uploaded_file:
                import_df = pd.read_csv(uploaded_file)
                for _, r in import_df.iterrows():
                    entry = r.get('entry','')
                    emotion = r.get('emotion','Unknown')
                    score = float(r.get('score', 0))
                    summary = r.get('summary','')
                    save_entry(st.session_state.username, entry, emotion, score, summary)
                st.success("Imported successfully!")
                st.rerun()
        else:
            st.info("No journal entries yet. Start journaling!")

    # --- Emotion Trends Page ---
    elif page == "Emotion Trends":
        st.title("📈 Emotion Trends")
        st.write("Visualize your emotion trends, scores, and patterns over time.")
        df = load_entries(st.session_state.username)
        if not df.empty:
            # Line chart
            line_chart = alt.Chart(df).mark_line(point=True).encode(
                x=alt.X('date:T', title='Date'),
                y=alt.Y('score:Q', title='Confidence (%)'),
                color=alt.Color('emotion:N', title='Emotion'),
                tooltip=['date', 'emotion', 'score', 'entry']
            ).properties(title="Emotion Scores Over Time")
            st.altair_chart(line_chart, use_container_width=True)

            # Emotion distribution
            bar_chart = alt.Chart(df).mark_bar().encode(
                x=alt.X('emotion:N', sort='-y', title='Emotion'),
                y=alt.Y('count()', title='Count'),
                color='emotion:N',
                tooltip=['emotion', alt.Tooltip('count()', title='Count')]
            ).properties(title="Emotion Distribution")
            st.altair_chart(bar_chart, use_container_width=True)

            # Heatmap day vs emotion
            df['day'] = df['date'].dt.day_name()
            heatmap_data = df.groupby(['day', 'emotion']).size().reset_index(name='count')
            days = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
            heatmap = alt.Chart(heatmap_data).mark_rect().encode(
                x=alt.X('day:O', sort=days, title='Day of Week'),
                y=alt.Y('emotion:O', title='Emotion'),
                color=alt.Color('count:Q', title='Count'),
                tooltip=['day', 'emotion', 'count']
            ).properties(title="Emotion Heatmap by Day of Week")
            st.altair_chart(heatmap, use_container_width=True)
        else:
            st.info("No data available yet. Add entries from the Journal Analyzer page.")

    # --- Insights & Word Cloud Page ---
    elif page == "Insights & Word Cloud":
        st.title("🔍 Insights & Word Cloud")
        st.write("Get AI-generated insights from your journal and visualize common words.")
        df = load_entries(st.session_state.username)
        if not df.empty:
            all_text = ' '.join(df['entry'].astype(str))
            # Word Cloud
            st.subheader("Word Cloud")
            wc_img = generate_wordcloud(all_text)
            st.image(f"data:image/png;base64,{wc_img}", use_column_width=True)

            # Overall Insights using summarizer (limit input length)
            st.subheader("Overall Journal Summary")
            with st.spinner("Generating insights..."):
                try:
                    overall_summary = summarizer_model(all_text[:2000], max_length=200, min_length=50, do_sample=False)[0]['summary_text']
                except Exception:
                    overall_summary = "Not enough text or summarizer failed to generate a summary."
            st.write(overall_summary)

            # Trend Insights
            st.subheader("Trend Insights")
            if len(df) > 1:
                emotion_counts = df['emotion'].value_counts().to_dict()
                most_common = max(emotion_counts, key=emotion_counts.get)
                st.write(f"Your most common emotion is **{most_common}** ({emotion_counts[most_common]} times).")
                avg_conf = df['score'].mean()
                st.write(f"Average detection confidence: **{avg_conf:.2f}%**.")
                if avg_conf > 70:
                    st.write("Overall, the model detects emotions with high confidence.")
                else:
                    st.write("Consider writing slightly longer or clearer entries for better analysis.")
            else:
                st.info("Add more entries for deeper insights.")
        else:
            st.info("No journal entries yet. Start journaling to see insights and word clouds here.")

    # --- Tips & Resources (India-specific) ---
    elif page == "Tips & Resources":
        st.title("💡 Tips & Resources (India)")
        st.subheader("General Tips")
        st.markdown("""
        - *Journal Regularly*: Consistency helps in tracking emotional patterns.
        - *Practice Mindfulness*: Try yoga or meditation for balance.
        - *Exercise*: Engage in daily physical activity.
        - *Sleep Well*: Maintain a regular sleep routine.
        - *Seek Professional Help*: If feelings persist or worsen, reach out for support.
        """)
        st.subheader("Emotion-Specific Tips")
        for emotion, tip in tips_map.items():
            st.write(f"{emotion} {emoji_map.get(emotion, '🧠')}: {tip}")

        st.subheader("🇮🇳 Mental Health Resources in India")
        st.markdown("""
        - **[AASRA Helpline](https://aasra.info/)** – 24x7 emotional support  
          📞 **91-9820466726**

        - **[Snehi](http://www.snehi.org/)** – Mental health and suicide prevention  
          📞 **91-9582208181**

        - **[iCall (TISS)](https://icallhelpline.org/)** – Counselling by trained professionals  
          📞 **9152987821** (Mon–Sat, 10 am–8 pm)  
          📧 icall@tiss.edu

        - **[Vandrevala Foundation Helpline](https://www.vandrevalafoundation.com/helpline.html)** – Free multilingual support  
          📞 **1860 2662 345** or **9999 666 555**

        ---
        ### Additional Support
        - [Mental Health Foundation India](https://www.mentalhealthindia.com/)  
        - [NIMHANS](https://nimhans.ac.in/)  
        - [YourDOST](https://yourdost.com/)
        """)
        st.warning("⚠️ This app is not a substitute for professional medical advice. If you are in distress or crisis, please contact one of the helplines above immediately.")

    # --- About Page ---
    elif page == "About":
        st.title("ℹ About This App")
        st.write("""
        This AI-powered Mental Health Journal Analyzer helps you understand your emotions through journaling.
        It uses advanced Natural Language Processing (NLP) to detect emotions, summarize your thoughts,
        and provide personalized well-being tips.

        **Features:**
        - Emotion detection with confidence scores  
        - AI-generated summaries  
        - Personal journal history (save, edit, delete)  
        - Visual analytics and word clouds  
        - Indian mental health helplines and resources  

        Built with ❤ using Streamlit, Hugging Face Transformers, Altair, WordCloud, and SQLite.
        """)

# --- Footer ---
st.markdown("---")
st.markdown("*Disclaimer:* This tool is for informational purposes only. Please consult a qualified mental health professional for any serious concerns.")
