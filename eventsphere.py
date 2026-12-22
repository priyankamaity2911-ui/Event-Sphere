# ============================================================
# EVENTSPHERE - COMPLETE AI POWERED EVENT PLATFORM
# Poster OCR + CNN + Event Analysis
# ============================================================

!apt-get install -y tesseract-ocr -qq
!pip install -q gradio pytesseract tensorflow pillow scikit-learn

import gradio as gr
import pandas as pd
import numpy as np
import pytesseract
import tensorflow as tf
import os

from PIL import Image
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input,
    decode_predictions
)

# ============================================================
# STEP 1: SAMPLE DATA
# ============================================================

events = pd.DataFrame({
    "event": [
        "AI & Machine Learning Workshop",
        "Python Coding Bootcamp",
        "Web Development Seminar",
        "Data Science Conference",
        "Music and Cultural Festival",
        "Startup Networking Event"
    ],
    "city": [
        "Ahmedabad", "Mumbai", "Ahmedabad",
        "Delhi", "Mumbai", "Bangalore"
    ],
    "registrations": [120, 85, 150, 200, 300, 95],
    "rating": [4.8, 4.5, 4.6, 4.9, 4.3, 4.7],
    "description": [
        "Artificial Intelligence and Machine Learning",
        "Python programming and coding",
        "Web development HTML CSS JavaScript",
        "Data science analytics and AI",
        "Music dance and cultural activities",
        "Business startup and networking"
    ]
})

users = pd.DataFrame({
    "name": ["Aarav", "Priya", "Rahul", "Neha", "Riya"],
    "interests": [
        "AI Python Technology",
        "Music Dance",
        "Python Coding",
        "Business Networking",
        "AI Machine Learning"
    ]
})

# ============================================================
# STEP 2: LOAD PRE-TRAINED CNN MODEL
# ============================================================

print("Loading MobileNetV2 model...")

cnn_model = MobileNetV2(
    weights="imagenet",
    include_top=True,
    input_shape=(224, 224, 3)
)

print("CNN model loaded successfully!")

# ============================================================
# STEP 3: EVENT RECOMMENDATION
# ============================================================

def recommend_events(interest, city):

    result = events.copy()

    if city != "Any":
        result = result[result["city"] == city]

    keywords = str(interest).lower().split()

    text_data = (
        result["event"].astype(str) + " " +
        result["description"].astype(str)
    ).str.lower()

    result["Match_Score"] = text_data.apply(
        lambda x: sum(word in x for word in keywords)
    )

    return result.sort_values(
        "Match_Score", ascending=False
    ).head(10)


# ============================================================
# STEP 4: REGISTRATION PREDICTION
# ============================================================

def predict_registration(match, distance, rating, popularity):

    score = (
        int(match) * 40 +
        (50 - float(distance)) * 0.5 +
        float(rating) * 8 +
        float(popularity) * 0.1
    )

    if score >= 80:
        result = "High Registration Probability"
    elif score >= 50:
        result = "Moderate Registration Probability"
    else:
        result = "Low Registration Probability"

    return (
        f"Prediction: {result}\n"
        f"Estimated Score: {score:.2f}\n"
        "This is an indicative model score."
    )


# ============================================================
# STEP 5: ATTENDANCE PREDICTION
# ============================================================

def predict_attendance(event_name):

    row = events[events["event"] == event_name]

    if row.empty:
        return "Event not found."

    registrations = float(row.iloc[0]["registrations"])

    return (
        f"Event: {event_name}\n"
        f"Expected Attendance: {registrations:.0f}\n"
        "Based on available registration data."
    )


# ============================================================
# STEP 6: TEXT ANALYSIS
# ============================================================

def predict_text(description):

    text = str(description).lower()

    categories = {
        "Technology": [
            "ai", "python", "coding", "technology",
            "software", "programming"
        ],
        "Business": [
            "business", "startup", "marketing",
            "finance", "entrepreneur"
        ],
        "Entertainment": [
            "music", "dance", "festival",
            "concert", "celebration"
        ],
        "Education": [
            "workshop", "seminar", "learning",
            "training", "education"
        ]
    }

    scores = {
        category: sum(word in text for word in words)
        for category, words in categories.items()
    }

    best = max(scores, key=scores.get)

    if scores[best] == 0:
        best = "Other / Unknown"

    return (
        f"Predicted Category: {best}\n"
        f"Category Scores: {scores}"
    )


# ============================================================
# STEP 7: POSTER OCR
# ============================================================

def extract_text(file):

    if not file:
        return "Please upload an event poster."

    try:
        image = Image.open(file).convert("RGB")

        extracted_text = pytesseract.image_to_string(image)

        if not extracted_text.strip():
            return "No readable text found in the poster."

        return extracted_text.strip()

    except Exception as e:
        return f"OCR Error: {str(e)}"


# ============================================================
# STEP 8: POSTER CNN + AI ANALYSIS
# ============================================================

def predict_poster(file):

    if not file:
        return "Please upload an event poster."

    try:

        # Load poster
        img = Image.open(file).convert("RGB")

        # ---------------- OCR ----------------

        extracted_text = pytesseract.image_to_string(img)
        text = extracted_text.lower()

        if extracted_text.strip():
            poster_text = extracted_text.strip()
        else:
            poster_text = "No readable text detected."

        # ---------------- CNN ----------------

        resized_img = img.resize((224, 224))

        image_array = np.array(resized_img)

        image_array = np.expand_dims(
            image_array, axis=0
        )

        image_array = preprocess_input(image_array)

        predictions = cnn_model.predict(
            image_array, verbose=0
        )

        results = decode_predictions(
            predictions, top=3
        )[0]

        visual_result = "\n".join([
            f"{label.replace('_', ' ').title()}: {score * 100:.2f}%"
            for _, label, score in results
        ])

        # ---------------- EVENT CATEGORY ----------------

        categories = {
            "Technology": [
                "technology", "tech", "coding",
                "software", "ai", "artificial intelligence",
                "hackathon", "programming", "developer",
                "machine learning", "data science"
            ],

            "Business": [
                "business", "startup", "entrepreneur",
                "marketing", "finance", "management",
                "investment", "networking"
            ],

            "Entertainment": [
                "music", "dance", "concert",
                "celebration", "festival", "comedy",
                "movie", "cultural"
            ],

            "Education": [
                "education", "workshop", "seminar",
                "training", "lecture", "college",
                "course", "learning"
            ]
        }

        scores = {
            category: sum(
                keyword in text for keyword in keywords
            )
            for category, keywords in categories.items()
        }

        if max(scores.values()) > 0:
            event_category = max(scores, key=scores.get)
            category_method = "OCR text keyword analysis"
        else:
            event_category = "Other / Unknown"
            category_method = "No matching event keywords found"

        # ---------------- FINAL RESULT ----------------

        return f"""
====================================
       EVENT POSTER ANALYSIS
====================================

EVENT CATEGORY:
{event_category}

CATEGORY DETECTION METHOD:
{category_method}

------------------------------------
EXTRACTED POSTER TEXT:
------------------------------------

{poster_text}

------------------------------------
CNN VISUAL ANALYSIS:
------------------------------------

{visual_result}

------------------------------------
ANALYSIS COMPLETED
------------------------------------
"""

    except Exception as e:

        return f"Poster Analysis Error: {str(e)}"


# ============================================================
# STEP 9: SMART NETWORKING
# ============================================================

def find_connections(person):

    selected = users[users["name"] == person]

    if selected.empty:
        return "User not found."

    interests = set(
        str(selected.iloc[0]["interests"]).lower().split()
    )

    results = []

    for _, user in users.iterrows():

        if user["name"] == person:
            continue

        other = set(
            str(user["interests"]).lower().split()
        )

        common = interests.intersection(other)

        if common:
            results.append(
                f"{user['name']} | Common Interests: "
                f"{', '.join(common)}"
            )

    return (
        "\n".join(results)
        if results else "No similar profiles found."
    )


# ============================================================
# STEP 10: PROFESSIONAL CSS
# ============================================================

custom_css = """
.gradio-container {
    max-width: 1450px !important;
    margin: auto !important;
    background: #f5f7fb !important;
    color: #1e293b !important;
    font-family: Arial, sans-serif !important;
}

#hero {
    background: linear-gradient(120deg, #ffffff, #eaf2ff);
    padding: 35px;
    border-radius: 14px;
    margin-bottom: 25px;
    text-align: center;
    border: 1px solid #dbeafe;
    box-shadow: 0 3px 12px rgba(15,23,42,0.05);
}

#hero h1 {
    color: #163b70 !important;
    font-size: 38px;
    font-weight: 800;
}

#hero p {
    color: #475569 !important;
    font-size: 16px;
}

.stat-card {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 22px;
    text-align: center;
    min-height: 105px;
    box-shadow: 0 3px 10px rgba(15,23,42,0.04);
}

.stat-card p {
    color: #64748b;
    font-size: 14px;
}

.stat-card h2 {
    color: #2563eb;
    font-size: 30px;
    font-weight: 700;
}

h1, h2, h3 {
    color: #163b70 !important;
}

button.primary {
    background: #2563eb !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 10px 18px !important;
}

.gradio-tabs {
    background: white !important;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 12px;
}

input, textarea {
    border-radius: 8px !important;
}

footer {
    display: none !important;
}
"""


# ============================================================
# STEP 11: EVENTSPHERE WEBSITE
# ============================================================

with gr.Blocks(
    title="EventSphere | AI Event Platform"
) as app:

    # HERO SECTION

    gr.HTML("""
    <div id="hero">
        <h1>🎟️ EventSphere</h1>
        <p>AI-Powered Event Discovery, Management
        & Smart Networking Platform</p>
        <p>Discover • Participate • Connect • Manage</p>
    </div>
    """)

    # DASHBOARD STATISTICS

    with gr.Row():

        gr.HTML(f"""
        <div class="stat-card">
            <p>📅 Total Events</p>
            <h2>{len(events)}</h2>
        </div>
        """)

        gr.HTML(f"""
        <div class="stat-card">
            <p>👥 Total Registrations</p>
            <h2>{events['registrations'].sum():,.0f}</h2>
        </div>
        """)

        gr.HTML(f"""
        <div class="stat-card">
            <p>⭐ Average Rating</p>
            <h2>{events['rating'].mean():.1f}</h2>
        </div>
        """)

        gr.HTML(f"""
        <div class="stat-card">
            <p>🌆 Cities</p>
            <h2>{events['city'].nunique()}</h2>
        </div>
        """)

    gr.Markdown("## 🚀 Explore EventSphere")

    with gr.Tabs():

        # TAB 1: DASHBOARD

        with gr.Tab("🏠 Dashboard"):

            gr.Markdown("## Welcome to EventSphere")

            gr.Markdown(
                "Your intelligent event management dashboard."
            )

            gr.Markdown("### 📊 Available Events")

            gr.Dataframe(
                events,
                interactive=False,
                wrap=True
            )

        # TAB 2: EVENT DISCOVERY

        with gr.Tab("🔍 Discover Events"):

            gr.Markdown("## Find Your Perfect Event")

            with gr.Row():

                with gr.Column():

                    interest = gr.Textbox(
                        label="Your Interests",
                        placeholder="Enter AI, Python, music, business...",
                        value="AI Python technology coding",
                        lines=3
                    )

                    city = gr.Dropdown(
                        choices=["Any"] + sorted(
                            events["city"].unique().tolist()
                        ),
                        value="Any",
                        label="Select Your City"
                    )

                    recommend_btn = gr.Button(
                        "✨ Find Recommended Events",
                        variant="primary"
                    )

                with gr.Column():

                    gr.Markdown("""
                    ### 🎯 Smart Recommendations

                    Find events matching your interests
                    and selected city.
                    """)

            recommendation_output = gr.Dataframe(
                label="Recommended Events",
                interactive=False
            )

            recommend_btn.click(
                recommend_events,
                inputs=[interest, city],
                outputs=recommendation_output
            )

        # TAB 3: AI PREDICTIONS

        with gr.Tab("🤖 AI Predictions"):

            gr.Markdown("## AI Registration Prediction")

            with gr.Row():

                with gr.Column():

                    match = gr.Dropdown(
                        choices=[0, 1],
                        value=1,
                        label="Interest Match"
                    )

                    distance = gr.Slider(
                        1, 50,
                        value=10,
                        label="Distance (KM)"
                    )

                    rating = gr.Slider(
                        1, 5,
                        value=4.5,
                        label="Event Rating"
                    )

                    popularity = gr.Slider(
                        10, 500,
                        value=150,
                        label="Event Popularity"
                    )

                    predict_btn = gr.Button(
                        "🔮 Predict Registration",
                        variant="primary"
                    )

                with gr.Column():

                    prediction_output = gr.Textbox(
                        label="AI Prediction Result",
                        lines=5
                    )

            predict_btn.click(
                predict_registration,
                inputs=[
                    match,
                    distance,
                    rating,
                    popularity
                ],
                outputs=prediction_output
            )

            gr.Markdown("---")
            gr.Markdown("## 📈 Attendance Forecast")

            event_name = gr.Dropdown(
                choices=events["event"].tolist(),
                label="Select Event"
            )

            attendance_btn = gr.Button(
                "Predict Attendance",
                variant="primary"
            )

            attendance_output = gr.Textbox(
                label="Attendance Forecast"
            )

            attendance_btn.click(
                predict_attendance,
                inputs=event_name,
                outputs=attendance_output
            )

        # TAB 4: TEXT ANALYSIS

        with gr.Tab("📝 Text Analysis"):

            gr.Markdown("## AI Event Description Analyzer")

            description = gr.Textbox(
                label="Enter Event Description",
                placeholder="Describe your event...",
                value="AI technology and Python machine learning workshop",
                lines=5
            )

            text_btn = gr.Button(
                "🧠 Analyze Description",
                variant="primary"
            )

            text_output = gr.Textbox(
                label="Classification Results",
                lines=5
            )

            text_btn.click(
                predict_text,
                inputs=description,
                outputs=text_output
            )

        # TAB 5: POSTER OCR & CNN

        with gr.Tab("🖼️ Poster OCR & CNN"):

            gr.Markdown(
                "## Intelligent Event Poster Analysis"
            )

            gr.Markdown(
                "Upload an event poster to extract its text "
                "and analyse its visual content."
            )

            poster = gr.File(
                label="Upload Your Event Poster",
                file_types=[".png", ".jpg", ".jpeg"],
                type="filepath"
            )

            with gr.Row():

                ocr_btn = gr.Button(
                    "📄 Extract Poster Text",
                    variant="primary"
                )

                cnn_btn = gr.Button(
                    "🔍 Analyse Poster",
                    variant="primary"
                )

            with gr.Row():

                with gr.Column():

                    ocr_output = gr.Textbox(
                        label="Extracted Poster Text",
                        lines=10
                    )

                with gr.Column():

                    cnn_output = gr.Textbox(
                        label="CNN & AI Analysis",
                        lines=12
                    )

            ocr_btn.click(
                extract_text,
                inputs=poster,
                outputs=ocr_output
            )

            cnn_btn.click(
                predict_poster,
                inputs=poster,
                outputs=cnn_output
            )

        # TAB 6: SMART NETWORKING

        with gr.Tab("🤝 Smart Networking"):

            gr.Markdown(
                "## Connect With Like-Minded People"
            )

            gr.Markdown(
                "Discover users with similar interests."
            )

            person = gr.Dropdown(
                choices=users["name"].tolist(),
                label="Select Your Profile"
            )

            network_btn = gr.Button(
                "👥 Find Connections",
                variant="primary"
            )

            network_output = gr.Textbox(
                label="Recommended Connections",
                lines=8
            )

            network_btn.click(
                find_connections,
                inputs=person,
                outputs=network_output
            )

            gr.Markdown("### 👤 Community Members")

            gr.Dataframe(
                users,
                interactive=False
            )

    # FOOTER

    gr.Markdown("""
    ---

    <center>
        <h3>🎟️ EventSphere</h3>
        AI-Driven Event Discovery & Management Ecosystem
        <br>
        Built with Python | TensorFlow | Gradio
        <br><br>
        © 2026 EventSphere. All Rights Reserved.
    </center>
    """)


# ============================================================
# STEP 12: LAUNCH WEBSITE
# ============================================================

app.launch(
    share=True,
    debug=True,
    theme=gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="slate",
        neutral_hue="slate"
    ),
    css=custom_css
)
