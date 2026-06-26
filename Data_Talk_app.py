
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

try:
    import google.generativeai as genai
except Exception:
    genai = None

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="DataTalk",
    page_icon="📊",
    layout="wide"
)

# =====================================
# DATA CLEANING FUNCTIONS
# =====================================

def clean_data(df):
    df = df.copy()

    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
    )

    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].fillna("Unknown")
        else:
            df[col] = df[col].fillna(df[col].median())

    return df


def missing_report(df):
    return pd.DataFrame({
        "Column": df.columns,
        "Missing Values": df.isnull().sum().values,
        "Missing Percentage": ((df.isnull().sum().values / len(df)) * 100).round(2)
    })


def outlier_report(df):
    result = []
    numeric_cols = df.select_dtypes(include=np.number).columns

    for col in numeric_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = df[(df[col] < lower) | (df[col] > upper)].shape[0]
        result.append([col, count])

    return pd.DataFrame(result, columns=["Column", "Outliers"])


def correlation_chart(df):
    num_df = df.select_dtypes(include="number")

    if num_df.empty:
        return None

    corr = num_df.corr()

    fig = px.imshow(
        corr,
        text_auto=True,
        title="Correlation Heatmap"
    )

    return fig


# =====================================
# STRONGER PANDAS CHATBOT
# =====================================

def chatbot(df, question):
    q = question.lower().strip()

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    all_cols = df.columns.tolist()

    def find_column():
        for col in all_cols:
            if col.lower() in q:
                return col
        return None

    def find_numeric_column():
        for col in numeric_cols:
            if col.lower() in q:
                return col
        return numeric_cols[0] if numeric_cols else None

    def find_category_column():
        for col in categorical_cols:
            if col.lower() in q:
                return col
        return categorical_cols[0] if categorical_cols else None

    if "rows" in q or "row count" in q:
        return f"Dataset contains {df.shape[0]} rows."

    elif "columns" in q or "column names" in q:
        return pd.DataFrame({"Columns": all_cols})

    elif "shape" in q:
        return f"Dataset shape is {df.shape[0]} rows and {df.shape[1]} columns."

    elif "missing" in q or "null" in q:
        return df.isnull().sum().reset_index().rename(
            columns={"index": "Column", 0: "Missing Values"}
        )

    elif "duplicate" in q:
        return f"Duplicate rows: {df.duplicated().sum()}"

    elif "data type" in q or "datatype" in q or "dtype" in q:
        return df.dtypes.reset_index().rename(
            columns={"index": "Column", 0: "Data Type"}
        )

    elif "summary" in q or "describe" in q:
        return df.describe(include="all")

    elif "average" in q or "mean" in q:
        if "by" in q:
            num_col = find_numeric_column()
            cat_col = find_category_column()
            if num_col and cat_col:
                return df.groupby(cat_col)[num_col].mean().reset_index().sort_values(
                    by=num_col, ascending=False
                )
        col = find_numeric_column()
        if col:
            return f"Average {col}: {df[col].mean():.2f}"

    elif "median" in q:
        col = find_numeric_column()
        if col:
            return f"Median {col}: {df[col].median():.2f}"

    elif "minimum" in q or "lowest" in q or "min" in q:
        col = find_numeric_column()
        if col:
            return f"Minimum {col}: {df[col].min()}"

    elif "maximum" in q or "highest" in q or "max" in q:
        col = find_numeric_column()
        if col:
            return f"Maximum {col}: {df[col].max()}"

    elif "total" in q or "sum" in q:
        if "by" in q:
            num_col = find_numeric_column()
            cat_col = find_category_column()
            if num_col and cat_col:
                return df.groupby(cat_col)[num_col].sum().reset_index().sort_values(
                    by=num_col, ascending=False
                )
        col = find_numeric_column()
        if col:
            return f"Total {col}: {df[col].sum():.2f}"

    elif "standard deviation" in q or "std" in q:
        col = find_numeric_column()
        if col:
            return f"Standard deviation of {col}: {df[col].std():.2f}"

    elif "top" in q:
        col = find_numeric_column()
        if col:
            return df.sort_values(by=col, ascending=False).head(10)

    elif "bottom" in q or "least" in q:
        col = find_numeric_column()
        if col:
            return df.sort_values(by=col, ascending=True).head(10)

    elif "count by" in q or "frequency" in q or "value count" in q:
        col = find_column() or find_category_column()
        if col:
            result = df[col].value_counts().reset_index()
            result.columns = [col, "Count"]
            return result

    elif "unique" in q:
        col = find_column()
        if col:
            return f"{col} has {df[col].nunique()} unique values."
        return pd.DataFrame({
            "Column": all_cols,
            "Unique Values": [df[c].nunique() for c in all_cols]
        })

    elif "correlation" in q or "corr" in q:
        if len(numeric_cols) >= 2:
            return df[numeric_cols].corr()
        return "Correlation needs at least two numeric columns."

    elif "outlier" in q:
        return outlier_report(df)

    return """
I can answer questions like:

- How many rows?
- Show columns
- Show missing values
- Show summary
- Average sales
- Median price
- Maximum profit
- Minimum revenue
- Total quantity
- Standard deviation of sales
- Top 10 by revenue
- Bottom 10 by profit
- Count by category
- Average sales by region
- Total revenue by category
- Unique values
- Correlation
- Outliers

For advanced natural-language answers, enter a working Gemini API key in the sidebar.
"""


# =====================================
# GEMINI CHATBOT WITH SAFE FALLBACK
# =====================================

def gemini_chatbot(df, question, api_key):
    if not api_key:
        return chatbot(df, question)

    if genai is None:
        return "google-generativeai is not installed. Run: pip install google-generativeai"

    try:
        genai.configure(api_key=api_key)

        model = genai.GenerativeModel("gemini-2.0-flash")

        sample_data = df.head(10).to_string(index=False)

        prompt = f"""
You are an expert Data Analyst.

Dataset columns:
{list(df.columns)}

Dataset shape:
{df.shape}

Sample data:
{sample_data}

User question:
{question}

Rules:
1. Answer using the uploaded dataset information.
2. Explain clearly in simple English.
3. Suggest one suitable visualization if applicable.
4. Do not generate unsafe Python code.
"""

        response = model.generate_content(prompt)
        return response.text

    except Exception as e:
        # Keep the app functional if Gemini quota/model/API fails
        st.warning(f"Gemini is unavailable, using Pandas chatbot instead. Reason: {e}")
        return chatbot(df, question)


# =====================================
# VISUALIZATION FUNCTION
# =====================================

def generate_chart(df, chart_type, x, y=None):
    if chart_type == "Bar":
        return px.bar(df, x=x, y=y, title=f"{y} by {x}")

    elif chart_type == "Line":
        return px.line(df, x=x, y=y, title=f"{y} by {x}")

    elif chart_type == "Scatter":
        return px.scatter(df, x=x, y=y, title=f"{x} vs {y}")

    elif chart_type == "Histogram":
        return px.histogram(df, x=x, title=f"Distribution of {x}")

    elif chart_type == "Box":
        return px.box(df, y=y, title=f"Box Plot of {y}")

    elif chart_type == "Pie":
        return px.pie(df, names=x, values=y, title=f"{y} Share by {x}")

    return None


# =====================================
# SESSION STATE
# =====================================

if "df" not in st.session_state:
    st.session_state.df = None


# =====================================
# SIDEBAR
# =====================================

st.sidebar.title("📊 DataTalk")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Upload Dataset",
        "EDA Dashboard",
        "Chat with Data",
        "Auto Visualization",
        "About"
    ]
)

api_key = st.sidebar.text_input(
    "Enter Gemini API Key",
    type="password"
)

if api_key:
    st.sidebar.success("✅ API Key Loaded")
else:
    st.sidebar.info("Enter Gemini API key for advanced chat answers")


# =====================================
# HOME PAGE
# =====================================

if page == "Home":
    st.title("📊 DataTalk")
    st.subheader("Conversational Data Analysis & Auto Visualization System")

    st.write("""
DataTalk helps users upload a dataset, understand the data, perform automated EDA,
ask questions, and generate visualizations without writing code.
""")

    st.write("""
### Features
- Upload CSV or Excel files
- Clean missing values automatically
- View dataset summary
- Detect outliers
- Generate correlation heatmap
- Ask questions about the dataset
- Create charts instantly
- Gemini API integration with Pandas fallback
""")


# =====================================
# UPLOAD PAGE
# =====================================

elif page == "Upload Dataset":
    st.title("📂 Upload Dataset")

    file = st.file_uploader(
        "Upload CSV/XLSX",
        type=["csv", "xlsx"]
    )

    if file:
        if file.name.endswith(".csv"):
            df = pd.read_csv(file)
        else:
            df = pd.read_excel(file)

        df = clean_data(df)
        st.session_state.df = df

        st.success("Dataset loaded and cleaned successfully!")

        col1, col2 = st.columns(2)
        col1.metric("Rows", df.shape[0])
        col2.metric("Columns", df.shape[1])

        st.subheader("Dataset Preview")
        st.dataframe(df.head(), use_container_width=True)

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Cleaned Dataset",
            data=csv,
            file_name="cleaned_dataset.csv",
            mime="text/csv"
        )

        st.subheader("Column Names")
        st.write(df.columns.tolist())


# =====================================
# EDA PAGE
# =====================================

elif page == "EDA Dashboard":
    st.title("📊 EDA Dashboard")

    df = st.session_state.df

    if df is None:
        st.warning("Upload dataset first")

    else:
        st.subheader("Dataset Shape")
        st.write(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")

        st.subheader("Summary Statistics")
        st.dataframe(df.describe(), use_container_width=True)

        st.subheader("Missing Values")
        st.dataframe(missing_report(df), use_container_width=True)

        st.subheader("Outlier Detection")
        st.dataframe(outlier_report(df), use_container_width=True)

        st.subheader("Correlation Heatmap")
        fig = correlation_chart(df)

        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No numeric columns available for correlation heatmap.")


# =====================================
# CHAT PAGE
# =====================================

elif page == "Chat with Data":
    st.title("💬 Chat with Data")

    df = st.session_state.df

    if df is None:
        st.warning("Please upload a dataset first.")

    else:
        st.info("Ask questions like: average sales, total revenue by region, top 10 by profit, correlation, outliers")

        question = st.chat_input("Ask anything about your data...")

        if question:
            st.chat_message("user").write(question)

            if api_key.strip():
                answer = gemini_chatbot(df, question, api_key)
            else:
                answer = chatbot(df, question)

            st.chat_message("assistant").write(answer)


# =====================================
# VISUALIZATION PAGE
# =====================================

elif page == "Auto Visualization":
    st.title("📈 Auto Visualization")

    df = st.session_state.df

    if df is None:
        st.warning("Upload dataset first")

    else:
        cols = df.columns.tolist()
        numeric_cols = df.select_dtypes(include="number").columns.tolist()

        if len(cols) == 0:
            st.warning("No columns found in dataset.")

        else:
            chart = st.selectbox(
                "Chart Type",
                ["Bar", "Line", "Scatter", "Histogram", "Box", "Pie"]
            )

            x = st.selectbox("X Axis", cols)

            y = None

            if chart not in ["Histogram"]:
                if len(numeric_cols) == 0:
                    st.warning("This chart needs a numeric Y-axis column.")
                else:
                    y = st.selectbox("Y Axis", numeric_cols)

            fig = generate_chart(df, chart, x, y)

            if fig:
                st.plotly_chart(fig, use_container_width=True)

                html = fig.to_html(include_plotlyjs="cdn").encode("utf-8")

                st.download_button(
                    label="Download Chart as HTML",
                    data=html,
                    file_name="chart.html",
                    mime="text/html"
                )


# =====================================
# ABOUT PAGE
# =====================================

elif page == "About":
    st.title("👩‍💻 About Creator")

    st.write("""
**Name:** Shanmuga Priya G

**Project Title:** DataTalk: Conversational Data Analysis & Auto-Visualization System

**Technologies Used:**
- Python
- Pandas
- NumPy
- Streamlit
- Plotly
- Data Cleaning
- EDA
- Data Visualization
- NLP Basics
- Gemini API Integration

**Domain:** Analytics, Dashboarding, Data Science, Business Intelligence
""")
