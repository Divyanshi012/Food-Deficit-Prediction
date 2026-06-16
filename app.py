# Streamlit app for Food Deficit and Surplus Prediction
# Run using: streamlit run app.py

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(page_title="Food Deficit and Surplus Prediction", layout="wide")

# Some basic styling to make it look nicer
st.markdown("""
<style>
.stApp { background-color: #0F172A; color: #F1F5F9; }
section[data-testid="stSidebar"] { background-color: #1E293B; }
section[data-testid="stSidebar"] * { color: #CBD5E1 !important; }
.box { background-color: #1E293B; border: 1px solid #334155; border-radius: 10px; padding: 15px; margin-bottom: 12px; }
.title { text-align:center; font-size:34px; font-weight:bold; color:#38BDF8; }
.subtitle { text-align:center; color:#94A3B8; margin-bottom:20px; }
.kpi { background-color:#1E293B; border:1px solid #334155; border-radius:10px; padding:15px; text-align:center; }
.kpi h3 { color:#38BDF8; font-size:26px; margin:0; }
.kpi p { color:#94A3B8; margin:0; font-size:13px; }
.surplus { background-color:#064E3B; border:1px solid #22C55E; border-radius:10px; padding:20px; text-align:center; }
.deficit { background-color:#450A0A; border:1px solid #EF4444; border-radius:10px; padding:20px; text-align:center; }
.balanced { background-color:#422006; border:1px solid #F59E0B; border-radius:10px; padding:20px; text-align:center; }

div[data-testid="stButton"] button {
    background: #000000;
    color: #FFFFFF;
    font-size: 18px;
    font-weight: bold;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 14px 0px;
    width: 100%;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
div[data-testid="stButton"] button:hover {
    transform: scale(1.01);
    box-shadow: 0px 4px 14px rgba(0,0,0,0.6);
    color: #FFFFFF;
    border-color: #475569;
}
div[data-testid="stButton"] button:active {
    transform: scale(0.99);
}
</style>
""", unsafe_allow_html=True)


# This function loads the data, cleans it, and trains the model
# we use st.cache_data so this doesn't run every time the page reloads
# This function loads the data and loads trained model
@st.cache_data
def prepare_data():

    food = pd.read_csv("data/food_data.csv")
    pop = pd.read_csv("data/population_data.csv")

    # filling missing values using each state's own average
    for col in ["TOTAL_FOOD", "FOOD_STORAGE_CAPACITY"]:
        food[col] = food.groupby("STATE")[col].transform(lambda x: x.fillna(x.mean()))

    for col in ["POPULATION", "FOOD_DEMAND"]:
        pop[col] = pop.groupby("STATE")[col].transform(lambda x: x.fillna(x.mean()))

    food = food.drop_duplicates()
    pop = pop.drop_duplicates()

    # Merge datasets
    data = pd.merge(food, pop, on=["STATE", "YEAR", "MONTH"])

    # Feature engineering
    data["food_per_capita"] = data["TOTAL_FOOD"] / data["POPULATION"]
    data["storage_ratio"] = data["FOOD_STORAGE_CAPACITY"] / data["TOTAL_FOOD"]
    data["demand_gap"] = data["TOTAL_FOOD"] - data["FOOD_DEMAND"]

    # Create category column
    def get_category(value):
        if value < 0.012:
            return "Deficit"
        elif value < 0.018:
            return "Balanced"
        else:
            return "Surplus"

    data["category"] = data["food_per_capita"].apply(get_category)

    # Load trained model, scaler and encoder
    model = pickle.load(open("model/model.pkl", "rb"))
    scaler = pickle.load(open("model/scaler.pkl", "rb"))
    le = pickle.load(open("model/encoder.pkl", "rb"))
    
    # Print model hyperparameters in terminal
    
    print("\n========== MODEL DETAILS ==========")
    print("Model Type:", type(model).__name__)
    print("\nHyperparameters Used:")
    print("n_estimators       :", model.n_estimators)
    print("max_depth          :", model.max_depth)
    print("min_samples_split  :", model.min_samples_split)
    print("max_features       :", model.max_features)
    print("bootstrap          :", model.bootstrap)
    print("random_state       :", model.random_state)
    print("criterion          :", model.criterion)


    # Encode labels for charts/confusion matrix
    data["category_encoded"] = le.transform(data["category"])

    features = ["food_per_capita", "storage_ratio", "demand_gap"]

    X = scaler.transform(data[features])
    y = data["category_encoded"]

    # Same split as main.py
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.4,
        random_state=42,
        stratify=y
    )

    # Accuracy of loaded model
    acc = accuracy_score(y_test, model.predict(X_test))
    
    print("Model Accuracy:", round(acc * 100, 2), "%")
    print("Train Size:", len(X_train))
    print("Test Size:", len(X_test))

    return data, model, scaler, le, acc, X_test, y_test, features

data, model, scaler, le, acc, X_test, y_test, features = prepare_data()

states = sorted(data["STATE"].unique())
colors = {"Deficit":"#EF4444", "Balanced":"#F59E0B", "Surplus":"#22C55E"}


# Sidebar navigation
st.sidebar.title("🌾 Navigation")
page = st.sidebar.radio("Go to", ["🏠 Home", "🔮 Predict", "📊 Charts", "📋 Dataset", "ℹ️ About"])

st.sidebar.markdown("---")
st.sidebar.write("👩‍🎓 Divyanshi Nagar")
st.sidebar.write("🆔 PES1PG25CA059")
st.sidebar.write("🏛️ PES University")
st.sidebar.write("🎯 SDG 2 - Zero Hunger")


if page != "🏠 Home":
    st.markdown('<div class="title">🌾 Food Deficit and Surplus Prediction</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">AI/ML Project - PES University</div>', unsafe_allow_html=True)


# ---------------- HOME PAGE ----------------
if page == "🏠 Home":

    # show the banner image only on the home page
    with open("images/banner.svg", "r") as f:
        svg_content = f.read()
    st.markdown(f'<div style="border-radius:14px; overflow:hidden; margin-bottom:10px;">{svg_content}</div>', unsafe_allow_html=True)

    st.write("")

    surplus_count = data[data["category"]=="Surplus"]["STATE"].nunique()
    deficit_count = data[data["category"]=="Deficit"]["STATE"].nunique()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="kpi"><h3>🗺️ {data["STATE"].nunique()}</h3><p>States</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="kpi"><h3>📦 {len(data)}</h3><p>Total Records</p></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="kpi"><h3>✅ {surplus_count}</h3><p>Surplus States</p></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="kpi"><h3>🎯 {acc*100:.1f}%</h3><p>Model Accuracy</p></div>', unsafe_allow_html=True)

    st.write("")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📊 Category Distribution")
        counts = data["category"].value_counts().reset_index()
        counts.columns = ["category", "count"]
        fig = px.pie(counts, names="category", values="count", color="category", color_discrete_map=colors, hole=0.4)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#CBD5E1")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("📈 Monthly Food Production Trend")
        month_order = ["JAN","FEB","MAR","APR","MAY","JUN","JUL","AUG","SEP","OCT","NOV","DEC"]
        monthly = data.groupby("MONTH")["TOTAL_FOOD"].mean().reindex(month_order).reset_index()
        fig2 = px.line(monthly, x="MONTH", y="TOTAL_FOOD", markers=True)
        fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#CBD5E1")
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("""
    <div class="box">
    📌 This project classifies each state into <b>✅ Surplus</b>, <b>⚖️ Balanced</b> or <b>❌ Deficit</b>
    based on its food production and population data, using a Random Forest model.
    The goal is to identify which states might need food support, which is related to
    🎯 SDG 2 - Zero Hunger.
    </div>
    """, unsafe_allow_html=True)


# ---------------- PREDICT PAGE ----------------
elif page == "🔮 Predict":

    st.subheader("🔮 Predict the Food Status of a State")
    st.write("Choose a state below. Its real values get filled in automatically and you can adjust them using the sliders.")

    selected_state = st.selectbox("Select State", states)

    row = data[data["STATE"] == selected_state].iloc[0]

    base_food = int(row["TOTAL_FOOD"])
    base_population = int(row["POPULATION"])
    base_demand = int(row["FOOD_DEMAND"])
    storage = row["FOOD_STORAGE_CAPACITY"]

    col1, col2, col3 = st.columns(3)
    with col1:
        total_food = st.slider("Food Production (tonnes)", int(base_food*0.5), int(base_food*1.5), base_food)
    with col2:
        population = st.slider("Population", int(base_population*0.5), int(base_population*1.5), base_population)
    with col3:
        food_demand = st.slider("Food Demand (tonnes)", int(base_demand*0.5), int(base_demand*1.5), base_demand)

    st.markdown('<div style="margin-top:20px;"></div>', unsafe_allow_html=True)
    
    if st.button("⚡ Predict Food Status", use_container_width=True):

        food_per_capita = total_food / population
        storage_ratio = storage / total_food
        demand_gap = total_food - food_demand

        input_data = scaler.transform([[food_per_capita, storage_ratio, demand_gap]])
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        label = le.inverse_transform([prediction])[0]

        col1, col2 = st.columns(2)

        with col1:
            css_class = label.lower()
            icons = {"Surplus": "✅", "Deficit": "❌", "Balanced": "⚖️"}
            st.markdown(f"""
            <div class="{css_class}">
            <p>Prediction for {selected_state}</p>
            <h2>{icons[label]} {label}</h2>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            fig = go.Figure(go.Bar(x=list(le.classes_), y=[p*100 for p in probabilities],
                                    marker_color=["#EF4444","#F59E0B","#22C55E"]))
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#CBD5E1", title="Confidence (%)")
            st.plotly_chart(fig, use_container_width=True)


# ---------------- CHARTS PAGE ----------------
elif page == "📊 Charts":

    st.subheader("📊 State-wise Food per Capita")
    state_avg = data.groupby(["STATE","category"])["food_per_capita"].mean().reset_index()
    fig = px.bar(state_avg, x="STATE", y="food_per_capita", color="category", color_discrete_map=colors)
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#CBD5E1", xaxis_tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🔑 Feature Importance")
        importance = model.feature_importances_
        feat_df = pd.DataFrame({"feature":features, "importance":importance})
        fig2 = px.bar(feat_df, x="importance", y="feature", orientation="h")
        fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#CBD5E1")
        st.plotly_chart(fig2, use_container_width=True)

    with col2:
        st.subheader("🎯 Confusion Matrix")
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        fig3 = px.imshow(cm, text_auto=True, x=list(le.classes_), y=list(le.classes_),
                         labels=dict(x="Predicted", y="Actual"), color_continuous_scale="Blues")
        fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#CBD5E1")
        st.plotly_chart(fig3, use_container_width=True)

    st.subheader("📋 Classification Report")
    report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
    report_df = pd.DataFrame(report).T.round(2)
    st.dataframe(report_df, use_container_width=True)


# ---------------- DATASET PAGE ----------------
elif page == "📋 Dataset":

    st.subheader("📋 Dataset")

    selected_states = st.multiselect("Filter by State", states, default=states[:5])

    if selected_states:
        filtered = data[data["STATE"].isin(selected_states)]
    else:
        filtered = data

    st.write(f"Showing {len(filtered)} rows")

    cols_to_show = ["STATE","MONTH","YEAR","TOTAL_FOOD","FOOD_STORAGE_CAPACITY","POPULATION",
                    "FOOD_DEMAND","food_per_capita","storage_ratio","demand_gap","category"]
    st.dataframe(filtered[cols_to_show], use_container_width=True)

    csv = filtered[cols_to_show].to_csv(index=False).encode("utf-8")
    st.download_button("Download CSV", csv, "filtered_data.csv")


# ---------------- ABOUT PAGE ----------------
elif page == "ℹ️ About":

    st.subheader("ℹ️ About this Project")

    st.markdown(f"""
    <div class="box">
    🎯 <b>Objective:</b> To predict whether a state has a surplus, deficit or balanced
    food supply using machine learning, based on food production and population data.
    </div>

    <div class="box">
    📊 <b>Dataset:</b> NFSA food allocation data from data.gov.in combined with population data.
    36 states/UTs, 429 total records after merging.
    </div>

    <div class="box">
    ⚙️ <b>Steps followed:</b><br>
    1️⃣ Load and clean both datasets<br>
    2️⃣ Merge on State, Year, Month<br>
    3️⃣ Create new features - food per capita, storage ratio, demand gap<br>
    4️⃣ Label each record as Deficit, Balanced or Surplus based on food per capita<br>
    5️⃣ Scale the features<br>
    6️⃣ Train on 60% data and test on remaining 40%<br>
    7️⃣ Apply Hyperparameter Tuning using GridSearchCV
    </div>

    <div class="box">
    🤖 <b>Model:</b> Random Forest Classifier with Hyperparameter Tuning<br>
    ⚙️ <b>Method:</b> GridSearchCV<br>
    🎯 <b>Accuracy:</b> {acc*100:.2f}%
    </div>

    <div class="box">
    🏷️ <b>Category rules:</b><br>
    ❌ Deficit: food per capita less than 0.012<br>
    ⚖️ Balanced: between 0.012 and 0.018<br>
    ✅ Surplus: greater than 0.018
    </div>
    """, unsafe_allow_html=True)