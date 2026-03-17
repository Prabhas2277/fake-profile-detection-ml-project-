import streamlit as st
import pandas as pd
import pickle
import plotly.graph_objects as go

# Load model
model = pickle.load(open("fake_account_model.pkl","rb"))

st.set_page_config(page_title="AI Fake Profile Detector", layout="wide")

# ---------------------------
# Custom UI Styling
# ---------------------------

st.markdown("""
<style>

.stApp {
background: linear-gradient(135deg,#0f2027,#203a43,#2c5364);
color:white;
}

.card {
background: rgba(255,255,255,0.1);
padding:20px;
border-radius:20px;
backdrop-filter: blur(10px);
box-shadow:0 8px 32px rgba(0,0,0,0.3);
margin-bottom:20px;
}

.big-font {
font-size:28px;
font-weight:bold;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------
# Header
# ---------------------------

st.markdown('<p class="big-font">🚀 AI Fake Social Media Account Detector</p>', unsafe_allow_html=True)

st.write("Machine Learning based system to detect suspicious social media accounts.")

# ---------------------------
# Tabs
# ---------------------------

tab1, tab2, tab3 = st.tabs(["🔎 Profile Analysis","📊 Dashboard","📈 Model Insights"])

# ==================================================
# TAB 1 — PROFILE ANALYSIS
# ==================================================

with tab1:

    st.subheader("Account Feature Input")

    col1,col2,col3 = st.columns(3)

    followers = col1.number_input("Followers",0,100000,500)
    following = col2.number_input("Following",0,100000,200)
    username_length = col3.slider("Username Length",1,20,8)

    col4,col5,col6 = st.columns(3)

    username_has_number = col4.selectbox("Username Has Number",[0,1])
    full_name_has_number = col5.selectbox("Full Name Has Number",[0,1])
    is_private = col6.selectbox("Private Account",[0,1])

    col7,col8,col9 = st.columns(3)

    is_business = col7.selectbox("Business Account",[0,1])
    has_url = col8.selectbox("External URL",[0,1])
    full_name_length = col9.slider("Full Name Length",1,20,10)

    if st.button("🔍 Analyze Account"):

        data = pd.DataFrame([{
            "edge_followed_by":followers,
            "edge_follow":following,
            "username_length":username_length,
            "username_has_number":username_has_number,
            "full_name_has_number":full_name_has_number,
            "full_name_length":full_name_length,
            "is_private":is_private,
            "is_joined_recently":0,
            "has_channel":0,
            "is_business_account":is_business,
            "has_guides":0,
            "has_external_url":has_url
        }])

        prediction = model.predict(data)[0]
        probability = model.predict_proba(data)[0][1]

        st.subheader("Fake Probability Score")

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability*100,
            title={'text':"Fake Account Risk %"},
            gauge={
                'axis':{'range':[0,100]},
                'bar':{'color':"red"},
            }
        ))

        st.plotly_chart(fig,use_container_width=True)

        if prediction == 1:
            st.error("⚠ This account looks suspicious.")
        else:
            st.success("✅ This account appears genuine.")

# ==================================================
# TAB 2 — DASHBOARD
# ==================================================

with tab2:

    st.subheader("Account Metrics Dashboard")

    col1,col2,col3 = st.columns(3)

    col1.metric("Followers",followers)
    col2.metric("Following",following)
    col3.metric("Username Length",username_length)

    chart_data = pd.DataFrame({
        "Metric":["Followers","Following"],
        "Value":[followers,following]
    })

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=chart_data["Metric"],
        y=chart_data["Value"]
    ))

    fig.update_layout(
        title="Account Activity Comparison",
        template="plotly_dark"
    )

    st.plotly_chart(fig,use_container_width=True)

# ==================================================
# TAB 3 — MODEL INSIGHTS
# ==================================================

with tab3:

    st.subheader("How the AI Detects Fake Accounts")

    st.write("""
The model analyzes patterns such as:

• Followers vs Following ratio  
• Suspicious usernames  
• Account privacy status  
• External links in profile  
• Business account indicators  

Machine Learning identifies patterns that commonly appear in fake accounts.
""")

    st.info("Model Used: Random Forest Classifier")
