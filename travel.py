
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Travel Preference Clustering",
    layout="wide"
)


# ==========================================
# STUDENT INFORMATION
# ==========================================

STUDENT_NAME = "Aye Moet Moet Zaw"
PROJECT_NAME = "Travel Preference Clustering"
UNIVERSITY_NAME = "Parami University"


# ==========================================
# DATA FILE PATH
# ==========================================
from pathlib import Path


# Finds tripadvisor_review.csv in the same folder as travel.py
DATA_PATH = Path(__file__).resolve().parent / "tripadvisor_review.csv"

if not DATA_PATH.exists():
    st.error(f"Dataset not found: {DATA_PATH}")
    st.stop()

df = pd.read_csv(DATA_PATH) 

DATA_FILE = Path(__file__).resolve().parent / "tripadvisor_review.csv"

# ==========================================
# PAGE TITLE
# ==========================================

st.title("Travel Preference Clustering")

st.write(
    "Explore traveler preferences using K-Means clustering "
    "and machine learning."
)


# ==========================================
# DATA LOADING
# ==========================================

@st.cache_data
def load_data(file_path):

    df = pd.read_csv(file_path)

    # Clean column names
    df.columns = df.columns.astype(str).str.strip()

    # Remove User ID
    df = df.drop(columns=["User ID"], errors="ignore")

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Convert columns to numeric
    df = df.apply(pd.to_numeric, errors="coerce")

    # Remove columns containing only missing values
    df = df.dropna(axis=1, how="all")

    # Rename travel categories
    col_names = {
        "Category 1": "Art Galleries",
        "Category 2": "Dance Clubs",
        "Category 3": "Juice Bars",
        "Category 4": "Restaurants",
        "Category 5": "Museums",
        "Category 6": "Resorts",
        "Category 7": "Parks and Picnic Spots",
        "Category 8": "Beaches",
        "Category 9": "Theaters",
        "Category 10": "Religious Institutions"
    }

    df = df.rename(columns=col_names)

    # Remove unwanted category
    df = df.drop(
        columns=["Parks and Picnic Spots"],
        errors="ignore"
    )

    # Remove rows where every value is missing
    df = df.dropna(how="all")

    # Fill missing values with column medians
    df = df.fillna(df.median())

    return df


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.header("Student Information")

    st.write("Name:", STUDENT_NAME)

    st.write("Project:", PROJECT_NAME)

    st.write("University:", UNIVERSITY_NAME)

    st.divider()

    st.header("Dataset")


# ==========================================
# CHECK DATASET
# ==========================================

if not DATA_FILE.exists():

    st.error(
        f"Dataset not found: {DATA_FILE}"
    )

    st.stop()


df = load_data(str(DATA_FILE))


# Validate dataset
if df.empty:

    st.error("The dataset is empty. Please check your CSV file.")

    st.stop()


# Select actual numerical feature columns
feature_cols = df.select_dtypes(
    include=["number"]
).columns.tolist()


if len(feature_cols) < 2:

    st.error(
        "At least two numerical travel categories are required."
    )

    st.stop()


# Remove infinite values
df = df.replace(
    [float("inf"), float("-inf")],
    float("nan")
)

df = df.dropna(axis=0, how="any")

if len(df) < 3:

    st.error(
        "At least three valid user records are required for clustering."
    )

    st.stop()


# ==========================================
# CLUSTERING SETTINGS
# ==========================================

with st.sidebar:

    st.divider()

    st.header("Clustering Settings")

    max_clusters = min(8, len(df) - 1)

    k = st.slider(
        "Number of Clusters",
        min_value=2,
        max_value=max_clusters,
        value=min(3, max_clusters)
    )


# ==========================================
# MACHINE LEARNING
# ==========================================

# Select numerical features
X = df[feature_cols].copy()

# Standardize data
X = df.copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# K-Means model
kmeans = KMeans(
    n_clusters=k,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)


# Create results DataFrame
results = df.copy()

results["Cluster"] = clusters


# ==========================================
# PCA VISUALIZATION
# ==========================================

pca = PCA(
    n_components=2
)

pca_data = pca.fit_transform(X_scaled)

results["PC1"] = pca_data[:, 0]

results["PC2"] = pca_data[:, 1]


# ==========================================
# SILHOUETTE SCORE
# ==========================================

score = None

if 1 < len(set(clusters)) < len(df):

    score = silhouette_score(
        X_scaled,
        clusters
    )


# ==========================================
# SUMMARY METRICS
# ==========================================

st.header("Project Dashboard")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Users",
    len(df)
)

col2.metric(
    "Travel Categories",
    len(feature_cols)
)

col3.metric(
    "Number of Clusters",
    k
)

if score is not None:

    col4.metric(
        "Silhouette Score",
        f"{score:.3f}"
    )

else:

    col4.metric(
        "Silhouette Score",
        "Not available"
    )


st.divider()


# ==========================================
# NAVIGATION TABS
# ==========================================

tab1, tab2, tab3, tab4 = st.tabs([
    "Dataset Overview",
    "Cluster Visualization",
    "Cluster Analysis",
    "New User Prediction"
])


# ==========================================
# TAB 1: DATASET OVERVIEW
# ==========================================

with tab1:

    st.header("Dataset Overview")

    st.write(
        "Explore the uploaded travel preference dataset."
    )

    st.dataframe(
        df,
        use_container_width=True
    )

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )

    st.subheader("Average Travel Ratings")

    average_ratings = df[feature_cols].mean().sort_values()

    fig, ax = plt.subplots(figsize=(11, 5))

    average_ratings.plot(
        kind="bar",
        ax=ax
    )

    ax.set_ylabel("Average Rating")

    ax.set_xlabel("Travel Categories")

    ax.set_title("Average Ratings by Travel Category")

    plt.xticks(
        rotation=45,
        ha="right"
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


# ==========================================
# TAB 2: CLUSTER VISUALIZATION
# ==========================================

with tab2:

    st.header("K-Means Cluster Visualization")

    st.write(
        "Visualize traveler groups based on their "
        "travel preferences."
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.scatterplot(
        data=results,
        x="PC1",
        y="PC2",
        hue="Cluster",
        palette="viridis",
        s=90,
        ax=ax
    )

    ax.set_title("Traveler Preference Clusters")

    ax.set_xlabel("Principal Component 1")

    ax.set_ylabel("Principal Component 2")

    st.pyplot(fig)

    plt.close(fig)

    st.info(
        "PCA converts standardized travel ratings into "
        "two dimensions for cluster visualization."
    )

    st.subheader("Cluster Distribution")

    cluster_counts = (
        results["Cluster"]
        .value_counts()
        .sort_index()
    )

    st.bar_chart(cluster_counts)


# ==========================================
# TAB 3: CLUSTER ANALYSIS
# ==========================================

with tab3:

    st.header("Cluster Analysis")

    st.write(
        "Compare average travel preferences "
        "between different clusters."
    )

    profile = results.groupby("Cluster")[feature_cols].mean()

    st.subheader("Cluster Profiles")

    st.dataframe(
        profile.round(2),
        use_container_width=True
    )

    st.subheader("Cluster Preference Heatmap")

    fig, ax = plt.subplots(figsize=(12, 6))

    sns.heatmap(
        profile,
        annot=True,
        cmap="YlGnBu",
        fmt=".2f",
        linewidths=0.5,
        ax=ax
    )

    ax.set_title("Average Travel Ratings by Cluster")

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.subheader("Select a Cluster")

    selected_cluster = st.selectbox(
        "Choose a cluster to explore",
        sorted(results["Cluster"].unique())
    )

    selected_data = results[
        results["Cluster"] == selected_cluster
    ]

    st.write(
        "Number of users in selected cluster:",
        len(selected_data)
    )

    st.dataframe(
        selected_data[feature_cols],
        use_container_width=True
    )


# ==========================================
# TAB 4: NEW USER PREDICTION
# ==========================================

with tab4:

    st.header("New Traveler Prediction")

    st.write(
        "Enter ratings for each travel category "
        "to predict the travel preference cluster."
    )

    st.write(
        "Use the sliders to provide ratings from 0 to 5."
    )

    with st.form("prediction_form"):

        user_ratings = {}

        for feature in feature_cols:

            user_ratings[feature] = st.slider(
                feature,
                min_value=0.0,
                max_value=5.0,
                value=float(
                    max(
                        0.0,
                        min(5.0, df[feature].mean())
                    )
                ),
                step=0.1
            )

        submitted = st.form_submit_button(
            "Predict Travel Preference",
            use_container_width=True
        )

    if submitted:

        # Create new user DataFrame
        new_user = pd.DataFrame(
            [user_ratings],
            columns=feature_cols
        )

        # Apply the same scaler
        new_scaled = scaler.transform(
            new_user[feature_cols]
        )

        # Predict cluster
        prediction = kmeans.predict(
            new_scaled
        )[0]

        st.success(
            f"This traveler belongs to Cluster {prediction}."
        )

        st.subheader("Your Entered Ratings")

        st.dataframe(
            new_user,
            use_container_width=True
        )

        st.subheader("Cluster Average Ratings")

        st.dataframe(
            profile.loc[[prediction]].round(2),
            use_container_width=True
        )

        st.subheader("Comparison with Cluster Average")

        comparison = pd.DataFrame({
            "Your Ratings": new_user.iloc[0],
            "Cluster Average": profile.loc[prediction]
        })

        st.bar_chart(comparison)



# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Travel Preference Clustering | "
    "K-Means Machine Learning Project | "
    "Parami University"
)
