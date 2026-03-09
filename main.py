# uv run streamlit run main.py
# .venv\Scripts\activate.bat

import streamlit as st
import pandas as pd
import numpy as np
from file_uploder import file_uploder
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import io, os
import joblib


# Regression models
from sklearn.linear_model import LinearRegression, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from ML_Model import MLModels

st.set_page_config(
    page_title="Build your own ML project",       # Browser tab title
    page_icon="📊",                 # Optional icon
    layout="wide",                  # Make layout wide
    initial_sidebar_state="expanded" # Sidebar starts expanded
)
st.sidebar.markdown(
    "**🧠 Welcome to ML Builder.**  \n"
    "*Build 🚀, train 🔍, and optimize 💡 multiple regression and classification models in one place.*  \n"
    ""
)

st.sidebar.header("Login")

# Input fields
email = st.sidebar.text_input("Enter your email")
password = st.sidebar.text_input("Enter your password", type="password")

if st.sidebar.button("Login"):
    if email == "user@example.com" and password == "12345678":
        st.success(f"Logged in as {email}")
    else:
        st.error("Invalid email or password")


# --- Add footer at bottom using CSS ---
footer_html = """
<style>
/* Make sidebar footer stick to the bottom */
.sidebar .sidebar-content {
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    height: 100%;
}

.sidebar-footer {
    margin-top: auto;
    padding: 10px;
    text-align: center;
    font-size: 0.9em;
    color: gray;
}
</style>

<div class="sidebar-footer">
    <hr>
    <strong>✨ Sunil Gupta</strong><br>
    📧 gsunil601@gmail.com
</div>
"""

st.sidebar.markdown(footer_html, unsafe_allow_html=True)

st.title("You Can build your own ML project. 🤖")

ML_type = st.radio(
    'What type of Machine Learning algoritham you want to build? 🚀',
    ( 'Regression', 'Classification'), horizontal=True
)

st.header(f"You are going to build {ML_type} model. ")

uploaded_file = st.file_uploader( "Choose a CSV file",type=["csv"])

df = None

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success("File uploaded successfully!")
    with st.expander("Data Preview (Click to Open)", expanded=False):
        st.dataframe(df)
    with st.expander("Descriptive Statistics (Click to Open)", expanded=False):
        st.dataframe(df.describe())


default_features = None
target = None

if df is not None:
    temp = "Feature Selection for " + ML_type
    st.header(temp)
    col1, col2 = st.columns(2)
    
    with col1:
        # Automatically select all remaining columns as Features (X)
        # User can adjust if needed
        default_features = df.columns[:-1].tolist()  # all columns initially
        features = st.multiselect(
            "Features (X)",
            options=df.columns,
            default=default_features
        )

    with col2:
        remaining_for_target = [col for col in df.columns if col not in features]
        default_target = remaining_for_target[-1] if remaining_for_target else None

        # Target column selection (Y)
        target = st.selectbox(
            "Target (Y)",   
            options=remaining_for_target,
            index=remaining_for_target.index(default_target) if default_target else 0
        )


#type_code = st.selectbox("Your Favourate ML", ['Regression', "Classification", "cluster"])
if default_features is not None:
    with st.expander("Correlation Matrix of all featurees", expanded=False):
        
        if ML_type == "Classification":
            
            if df[target].dtype not in ['int64', 'float64']:
                df[target] = df[target].astype('category').cat.codes
                #print(f"Target column '{target}' encoded to numeric codes.")

            # 2️⃣ Select numeric features only (excluding target)
            numeric_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
            
            if target in numeric_features:
                numeric_features.remove(target)

            # 3️⃣ Calculate correlation of numeric features with target
            corr = df[numeric_features + [target]].corr()

        else:  # Regression case
            # Compute correlation for numeric features only
            corr = df.corr(numeric_only=True)
        
        fig, ax = plt.subplots(figsize=(4, 4))
        
        sns.heatmap(corr,annot=True,fmt=".2f",cmap="coolwarm", ax=ax, annot_kws={"size": 4}, cbar_kws={
        "shrink": 0.6,         # reduce height of colorbar
        "aspect": 20           # thinner bar (higher = thinner)
        })
        ax.tick_params(axis='x', labelsize=5, rotation=45)
        ax.tick_params(axis='y', labelsize=5)
        cbar = ax.collections[0].colorbar
        cbar.ax.tick_params(labelsize=4)
        st.pyplot(fig)

    with st.expander("Correlation only related to target variables", expanded=False):
        target_corr = corr[target].sort_values(ascending=False)
        # Small horizontal figure
        fig, ax = plt.subplots(figsize=(3,3))  # width x height
        # Horizontal bar plot
        bars = ax.barh(target_corr.index, target_corr.values, color='skyblue')

        # Axis labels and ticks (small font)
        ax.set_xlabel(f"Correlation with {target}", fontsize=3)
        ax.set_ylabel("Feature", fontsize=3)
        ax.tick_params(axis='x', labelsize=3)
        ax.tick_params(axis='y', labelsize=3)

        # Add values on bars, small font
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in target_corr.values], fontsize=3)
        ax.set_xlim([-1, 1]) # X-axis limits
        ax.invert_yaxis() # Invert y-axis so the highest correlation is on top
        st.pyplot(fig)
    
    os.makedirs("top_models", exist_ok=True)

    # -------------------------------
    # 1️⃣ Train models once
    # -------------------------------
    if "ml_trained" not in st.session_state:
        st.session_state.ml_trained = False

    if st.button("Run Model Creation", help="Click to start model training", type="primary", use_container_width=True):
        st.session_state.running = True

        # Train models
        ml = MLModels(df=df, features=features, target=target, task=ML_type)
        results = ml.run_models()

        # Save top 3 models to disk and store file paths in session state
        model_files = []
        for i in range(3):
            model_name = results.iloc[i]['Model']
            file_path = f"top_models/{model_name.replace(' ', '_')}.joblib"
            ml.save_model(model_name, filename=file_path)
            model_files.append((model_name, file_path))

        # Save everything in session state
        st.session_state.ml_trained = True
        st.session_state.results = results
        st.session_state.model_files = model_files

        st.session_state.running = False
        st.success("Models trained and top 3 saved!")

    # -------------------------------
    # 2️⃣ Display top 3 models in columns
    # -------------------------------
    if st.session_state.ml_trained:
        results = st.session_state.results
        model_files = st.session_state.model_files

        st.markdown("### **Top 3 Best Models**")

        # 3 columns side by side
        col1, col2, col3 = st.columns(3)
        columns = [col1, col2, col3]
        labels = ["🥇 1st Place", "🥈 2nd Place", "🥉 3rd Place"]

        for i in range(3):
            with columns[i]:
                model_name, file_path = model_files[i]

                st.caption(labels[i])
                st.subheader(model_name)

                # Display metrics
                if ML_type.lower() == "regression":
                    st.metric("R² Score", f"{results.iloc[i]['R2']*100:.1f}%")
                    st.metric("RMSE", f"{results.iloc[i]['RMSE']:.2f}")
                    st.metric("Explained Var", f"{results.iloc[i]['Explained Var']*100:.2f}%")
                    st.metric("Runtime", f"{results.iloc[i]['runtime']:.2f}s")
                else:
                    st.metric("Accuracy", f"{results.iloc[i]['Accuracy']*100:.2f}%")
                    st.metric("F1 Score", f"{results.iloc[i]['F1 Score']*100:.2f}%")
                    st.metric("Precision", f"{results.iloc[i]['Precision']*100:.2f}%")
                    st.metric("Recall", f"{results.iloc[i]['Recall']*100:.2f}%")

                # Download button reads the saved file
                with open(file_path, "rb") as f:
                    st.download_button(label=f"Download {model_name}",
                        data=f, 
                        file_name=os.path.basename(file_path),
                        mime="application/octet-stream",
                        key=f"download_{i}"
                    )

        st.divider()

        st.markdown("### **Remaining Model Details**")
        with st.expander("You can see other models details here !", expanded=False):
            st.dataframe(results[3:], hide_index=True)
        