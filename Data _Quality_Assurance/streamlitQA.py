import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import plotly.express as px
import time

st.markdown("""
<div style="
    position: relative;
    text-align: center;
    padding: 80px 20px;
    margin-bottom: 40px;
    border-radius: 20px;
    background: rgba(255, 255, 255, 0.1);
    box-shadow: 0 8px 30px rgba(0,0,0,0.3);
    backdrop-filter: blur(8px);
    animation: slideDown 1.5s ease-out;
">
    <h1 style="
        font-size: 64px; 
        font-weight: 900; 
        color: #fff; 
        text-shadow: 3px 3px 15px #000000aa;
        animation: bounceText 2s infinite;
    ">🚀 Welcome to QA Project! 🚀</h1>
    <p style="
        font-size: 24px; 
        color: #fff; 
        text-shadow: 1px 1px 10px #00000088;
    ">
        Clean, Explore & Model Your Data with Style ✨
    </p>
</div>

<style>
@keyframes slideDown {
  0% {transform: translateY(-100px); opacity: 0;}
  100% {transform: translateY(0); opacity: 1;}
}

@keyframes bounceText {
  0%, 100% {transform: translateY(0);}
  50% {transform: translateY(-15px);}
}
</style>
""", unsafe_allow_html=True)

#   goz2 el style CSS
st.markdown("""
<style>
/* Animated background gradient */
@keyframes gradientBG {
  0% {background-position: 0% 50%;}
  50% {background-position: 100% 50%;}
  100% {background-position: 0% 50%;}
}
body {
  background: linear-gradient(-45deg, #f093fb, #f5576c, #4facfe, #00f2fe);
  background-size: 400% 400%;
  animation: gradientBG 20s ease infinite;
}
.stApp {
  font-family: 'Segoe UI', sans-serif;
  color: #222;
}

/* Headers */
h1 {
  color: #fff !important;
  font-size: 48px;
  text-align: center;
  font-weight: bold;
  text-shadow: 2px 2px 8px #00000088;
}
h3 {
  color: #fffb;
  text-align: center;
  font-weight: 600;
  text-shadow: 1px 1px 6px #00000066;
}

/* Buttons */
.big-button {
  background: linear-gradient(45deg, #ff6f61, #ff3d2e) !important;
  color: white !important;
  font-size: 20px !important;
  padding: 12px 28px !important;
  border-radius: 15px !important;
  border: none !important;
  box-shadow: 2px 4px 15px rgba(0,0,0,0.35);
  cursor: pointer;
  transition: 0.4s;
}
.big-button:hover {
  background: linear-gradient(45deg, #ff3d2e, #ff6f61) !important;
  transform: scale(1.08);
}

/* Expanders */
.streamlit-expanderHeader {
  font-size: 20px !important;
  color: #ffe066 !important;
  font-weight: bold;
}

/* Dataframes hover effect */
.dataframe th {
  background-color: #ff5722 !important;
  color: white !important;
}
.dataframe td:hover {
  background-color: #ffe0b2 !important;
}

/* Sidebar */
.css-1d391kg {
  background-color: #a1c4fd !important;
  background-image: linear-gradient(315deg, #a1c4fd 0%, #c2e9fb 74%);
}
</style>
""", unsafe_allow_html=True)

st.markdown("##  Project Goal")
st.write("""
This project aims to evaluate and enhance data quality by applying 
data cleaning, preprocessing, exploratory data analysis, and basic modeling 
to ensure reliable decision-making.
""")

# goz2 el  App Header
st.markdown("<h1>Welcome Eng Rofa </h1>", unsafe_allow_html=True)
st.markdown("<h3>Data Quality Assurance Dashboard</h3>", unsafe_allow_html=True)

#  1️- Upload CSV
uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])
if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.success(" File successfully loaded!")
    #  2️- Preview Dataset
    with st.expander("Preview Dataset "):
        col1, col2 = st.columns(2)
        with col1:
            if st.checkbox("Show head"):
                st.dataframe(data.head(5).style.background_gradient(cmap='coolwarm'))
            if st.checkbox("Show tail"):
                st.dataframe(data.tail(5).style.background_gradient(cmap='coolwarm'))
        with col2:
            if st.checkbox("Show all data"):
                st.dataframe(data)
        if st.checkbox("Show Column Names"):
            st.markdown(f"<span style='color:#FFD700'>{data.columns.tolist()}</span>", unsafe_allow_html=True)
        if st.checkbox("Show Dimensions"):
            st.markdown(f"<span style='color:#00ffcc'>{data.shape}</span>", unsafe_allow_html=True)
        if st.checkbox("Show Summary Statistics (Before Handling Missing Values)"):
            st.dataframe(data.describe().style.background_gradient(cmap='plasma'))

            st.markdown("###  Preview Custom Number of Rows")
            number = st.slider("Select No of Rows", 1, data.shape[0])
            st.write(data.head(number))
    st.subheader("🧹 Start Cleaning")

    col_option = st.selectbox(
        "Choose your option",
        (
            "Check all numeric Features are numeric",
            "Show Unique values of categorical Features"
        )
    )

    numeric_columns = list(data.select_dtypes(include=np.number).columns)


    if col_option == "Check all numeric Features are numeric":
        if st.button("Run Numeric Check"):
            for col in numeric_columns:
                data[col] = pd.to_numeric(data[col], errors='coerce')
            st.success("✔ All numeric features converted to numeric successfully!")

    elif col_option == "Show Unique values of categorical Features":
        if st.button("Show Unique Values"):
            for column in data.columns:
                if data[column].dtype == object:
                    st.write(f"### 🔸 {column}")
                    st.write(data[column].unique())
                    st.write("--------------------------------")
    #  3- Handle Missing Values
    with st.expander("Handle Missing Values ️"):

        if st.checkbox("Show Missing Values"):
            missing_df = data.isna().sum().to_frame(name="Missing Values")
            st.dataframe(missing_df.style.background_gradient(cmap='magma'))

        col_option = st.selectbox("Select Column to Treat Missing Values", data.columns)
        strategy = st.selectbox("Missing Value Strategy", ("Mean", "Median", "Mode"))

        if st.button("Apply Missing Value Strategy"):
            if strategy == "Mode":
                data[col_option].fillna(data[col_option].mode()[0], inplace=True)
            elif strategy == "Mean":
                data[col_option].fillna(data[col_option].mean(), inplace=True)
            elif strategy == "Median":

                data[col_option].fillna(data[col_option].median(), inplace=True)


            st.success(f" Missing values in '{col_option}' handled using {strategy}")
            st.markdown("### Updated Summary Statistics After Handling Missing Values")
            st.dataframe(data.describe().style.background_gradient(cmap='plasma'))

    #  3.1 Drop Columns
    with st.expander("Drop Columns "):
        columns_to_drop = st.multiselect("Select columns to drop:", data.columns)

        if st.button("Drop Columns"):
            if columns_to_drop:
                data = data.drop(columns=columns_to_drop)
                st.success(f"✔ Dropped columns: {columns_to_drop}")
                st.dataframe(data)
            else:
                st.warning("⚠ Please select at least one column to drop.")

    # ---- 3.2 Drop Rows with NaN ----
    with st.expander("Drop Rows with NaN "):
        columns_to_check = st.multiselect("Select columns to check for NaN values:", data.columns)

        if st.button("Drop Rows with NaN"):
            if columns_to_check:
                data = data.dropna(subset=columns_to_check)
                st.success(f" Rows with NaN in {columns_to_check} have been removed.")
                st.dataframe(data)
            else:
                st.warning(" Please select at least one column to check for NaN values.")

    # 4️ -Handle Categorical Data
    with st.expander("Handle Categorical Data"):
        categorical_cols = list(data.select_dtypes(include="object").columns)
        if categorical_cols:
            st.write("Categorical Columns:", categorical_cols)

            ordinal_cols = st.multiselect("Select ordinal columns to encode", categorical_cols)
            le = LabelEncoder()
            for col in ordinal_cols:
                data[col] = le.fit_transform(data[col])

            nominal_cols = st.multiselect("Select nominal columns to one-hot encode", categorical_cols)
            data = pd.get_dummies(data, columns=nominal_cols, drop_first=True)

            st.dataframe(data.head(50).style.background_gradient(cmap='cividis'))
            # Duplicates
            with st.expander("Duplicate Records"):
                dup_count = data.duplicated().sum()
                st.write(f"Number of duplicate rows: {dup_count}")

                if st.button("Remove Duplicates"):
                    data = data.drop_duplicates()
                    st.success("Duplicate rows removed")

    #Grouping / Aggregation
    with st.expander("Statistical Analysis"):
        group_col = st.selectbox("Group by column", data.columns)
        target_col = st.selectbox("Analyze column", data.select_dtypes(include=np.number).columns)

        if st.button("Run Group Analysis"):
            st.dataframe(data.groupby(group_col)[target_col].mean())

    #  5️- Visualizations
    with st.expander("Visualizations"):
        categorical_cols = list(data.select_dtypes(include="object").columns)
        if categorical_cols:
            cat_col_viz = st.selectbox("Select categorical column for countplot", categorical_cols)
        else:
            cat_col_viz = None


        numeric_cols = list(data.select_dtypes(include=np.number).columns)
        if numeric_cols:
            num_col_viz = st.selectbox("Select numeric column for boxplot", numeric_cols)
        else:
            num_col_viz = None

        col1, col2 = st.columns(2)
        with col1:
            if cat_col_viz:
                fig = px.bar(data, x=cat_col_viz, color=cat_col_viz)
                st.plotly_chart(fig, use_container_width=True)

        with col2:
            if num_col_viz:
                fig = px.box(data, y=num_col_viz, points="all")
                st.plotly_chart(fig, use_container_width=True)

    #  6️- Machine Learning Models
    with st.expander("Machine Learning Models ⚡"):
        features = st.multiselect("Select Feature Columns", data.columns)
        target = st.selectbox("Select Target Column", data.columns)
        model_choice = st.selectbox("Select Model", ["Random Forest"])

        if st.button("Train & Evaluate Models"):
            if features and target:
                progress_bar = st.progress(0)
                for percent_complete in range(100):
                    time.sleep(0.01)
                    progress_bar.progress(percent_complete + 1)

                # QA Check: Ensure all selected features are numeric
                non_numeric_cols = data[features].select_dtypes(exclude=np.number).columns.tolist()

                if non_numeric_cols:
                    st.error(f"❌ These columns are not numeric and must be encoded first: {non_numeric_cols}")
                    st.stop()

                X = data[features].values
                y = data[target].values
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, train_size=0.7, random_state=42
                )

                if model_choice == "Random Forest":
                    model = RandomForestClassifier()


                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                acc = accuracy_score(y_test, y_pred)

                st.markdown(f"<h3 style='color:#00ff99'>Model: {model_choice}</h3>", unsafe_allow_html=True)
                st.markdown(f"<h3 style='color:#00ccff'>Accuracy: {acc * 100:.2f}%</h3>", unsafe_allow_html=True)


            else:
                st.warning(" Please select features and target column to train the model")

# Insights
st.markdown("## 📌 Final Insights & Decisions")
st.write("""
• The dataset contained missing and inconsistent values that affected reliability.
• After cleaning and preprocessing, data quality improved significantly.
• Clean data enables better analysis and more accurate modeling.
• This process supports informed decision-making.
""")
