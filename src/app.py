from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
import streamlit as sl
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
import numpy as np
from scipy.stats import norm
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import math

load_dotenv()

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)

@sl.cache_data(persist="disk")
def invoke_cached(messages):
    response = llm.invoke(messages)
    return response.content

messages = []

def message(who, what):
    with sl.chat_message(who):
        sl.write(what)
    messages.append((who, what))

def ask_ai(prompt) -> str:
    message("user", prompt)
    response = invoke_cached(messages)
    message("assistant", response)
    return response

@sl.cache_data(persist="disk")
def load_data():
    return pd.read_csv("data/dataset.csv", index_col=0)

sl.title("Spotify Track Energy and Popularity")
sl.subheader("Dan Valcour for Fall 2026 CSC405-01 course at UNCG")
sl.write("https://github.com/jmandevel/20261125_csc405-01_dan-valcour_final-project")
sl.markdown("This report examines how track energy is correlated to popularity across Spotify genres.")

sl.header("Data Acquisition")
sl.markdown("The [Spotify Tracks Dataset on Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) was collected using the Spotify API. It was created by Maharshi Pandya and released under the ODC Open Database License (ODbL).")

sl.write("I intend to answer the following research question:")

sl.write("Is there a statistically significant correlation between energy and popularity in Spotify tracks, and how does the strength and direction of this correlation vary across genres?")

data = load_data()

with sl.expander("AI Advice"):
    ask_ai("I plan to use the Kaggle Spotify Tracks Dataset (https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) to study how track energy is correlated to popularity across genres. What dataset properties and limitations should I check before using it for this question?")
    ask_ai("My dataframe will be loaded into variable data. Generate me code to explore the columns, rows, counts, etc. I want this in a streamlit expander.")
    missing_counts = data.isnull().sum()
    unique_counts = data.nunique()
    ask_ai(f"What do you think about these results?\nRows: {data.shape[0]}, Columns: {data.shape[1]}\nDataframe: {pd.DataFrame(data.dtypes, columns=['Data Type'])}\nMissing Counts: {missing_counts[missing_counts > 0]}\nSample Data: {data.head()}\nNumerical Columns:{data.describe()}\nUnique Counts: {unique_counts}")

with sl.expander("Dataset Info"):
    sl.write("### Dataset Shape")
    sl.write(f"Rows: {data.shape[0]}, Columns: {data.shape[1]}")

    sl.write("### Columns and Data Types")
    sl.dataframe(pd.DataFrame(data.dtypes, columns=['Data Type']))

    sl.write("### Missing Values Count per Column")
    sl.dataframe(missing_counts[missing_counts > 0])

    sl.write("### Sample Data")
    sl.dataframe(data.head())

    sl.write("### Descriptive Statistics (Numerical Columns)")
    sl.dataframe(data.describe())

    sl.write("### Unique Value Counts per Column")
    sl.dataframe(unique_counts)

sl.write("There are 114,000 rows and 20 columns. This is a huge dataset, which is good for this project.")

sl.write("The mean popularity is 33, median is 36, and the range is 0 to 100. Since the mean and the median are about the same, this means that the distribution of popularity is symmetric. This is good for correlation analysis, and is a good sign for what we are going to do.")

sl.write("The mean length of songs is 3.8 minutes, but there are some extremely long songs in the dataset, the longest one being 87 minutes. While this is extreme, this is probably not an error, since it is possible for songs to be this long. There is nothing to do here.")

sl.write("The range of tempo goes from 0 to 243 BPM. A tempo of 0 sounds strange, and probably represents an error.")

sl.write("Most songs have valid time signatures of 3, 4, or 5. There are many with 0, which probably signifies there is no time signature information for a song.")

sl.write("I notice that there are 114 unique genres. It appears that this dataset was built with 1,000 songs per genre. I should ask the AI to help me confirm this.")

with sl.expander("AI Advice"):
    ask_ai("Generate me some code so I can test my theory that there are 1,000 tracks per genre.")

with sl.expander("Tracks per Genre Count"):
    genre_counts = data['track_genre'].value_counts()
    sl.write("### Number of tracks per genre (descending order)")
    sl.dataframe(genre_counts)

    # Genres with fewer than 1000 tracks
    small_genres = genre_counts[genre_counts < 1000]
    sl.write(f"### Genres with fewer than 1,000 tracks ({len(small_genres)})")
    if not small_genres.empty:
        sl.dataframe(small_genres)
    else:
        sl.write("All genres have at least 1,000 tracks.")

sl.write("This confirms my suspicion. There are exactly 1,000 tracks per genre. I also suspect that duplicate tracks exist only when duplicates are in different genres. This would make sense, as songs on Spotify can exist in different genres. I will test to see if my theory about duplicate tracks being in different genres is true.")

with sl.expander("AI Advice"):
    ask_ai("Generate me some code so I can test my theory that duplicate tracks exist only when each duplicate is in different genres.")

with sl.expander("Check Duplicate Tracks and Their Genres"):
    duplicated_tracks = data[data.duplicated(subset=['track_id'], keep=False)]
    sl.write(f"Total duplicated track entries: {len(duplicated_tracks)}")
    sl.write(f"Total unique duplicated track_ids: {duplicated_tracks['track_id'].nunique()}")

    # Step 2: Group by track_id and aggregate genres
    genre_counts_per_track = duplicated_tracks.groupby('track_id')['track_genre'].nunique()
    total_duplicates_per_track = duplicated_tracks.groupby('track_id').size()

    # Step 3: Compare unique genre counts to total duplicates per track
    comparison_df = pd.DataFrame({
        'total_duplicates': total_duplicates_per_track,
        'unique_genres': genre_counts_per_track
    })

    # Tracks where duplicates share the same genre (unique_genres < total_duplicates)
    duplicates_same_genre = comparison_df[comparison_df['unique_genres'] < comparison_df['total_duplicates']]

    sl.write(f"Number of duplicated tracks where duplicates share the same genre: {len(duplicates_same_genre)}")

    if len(duplicates_same_genre) > 0:
        sl.write("Examples of duplicated tracks with duplicates in the same genre:")
        # Show some examples with their genres
        example_track_ids = duplicates_same_genre.index[:5].tolist()
        example_rows = duplicated_tracks[duplicated_tracks['track_id'].isin(example_track_ids)][['track_id', 'track_genre', 'track_name', 'artists']]
        sl.dataframe(example_rows)
    else:
        sl.write("All duplicated tracks appear only in different genres.")

sl.write(f"My theory about duplicates being in different genres appears to be incorrect.")

sl.write("Now, I want to ask the AI to help me decide what to do with missing values.")

missing_values = data.isna().sum().rename("Missing values")
with sl.expander("Missing Values Before Cleaning"):
    sl.write(missing_values.to_frame())

with sl.expander("AI Advice"):
    ask_ai(f"Here are the missing counts by column:\n{missing_values.to_string()}\nWill this negatively effect my analysis?")

sl.write("There is only one tuple in the entire dataset that is missing values, and it is missing only categorical variables. This will have very little effect on my data analysis. However, I will remove it anyways.")

sl.header("Data Cleaning and Processing")

sl.header("Data Cleaning")

with sl.expander("AI Advice"):
    ask_ai("Generate for me code that performs data cleaning. Remove the fields with missing values. Remove tempo values that are 0, but don't worry about duration. Remove duplicates.")

unclean_count = data.shape[0]

# Step 1: Remove rows with any missing values
data = data.dropna()

# Step 2: Remove rows where tempo == 0
data = data[data['tempo'] != 0]

# Step 3: Remove duplicate tracks based on track_id, keep first occurrence
data = data.drop_duplicates(subset=['track_id'], keep='first')

clean_count = data.shape[0]

removed_count = unclean_count - clean_count

sl.write(f"I removed all rows with missing values. Also, I removed all rows where tempo was 0. Finally, I removed all duplicate rows. In total, I removed {removed_count} rows, and my dataset now has {clean_count} rows left.")

with sl.expander("AI Advice"):
    missing_counts = data.isnull().sum()
    unique_counts = data.nunique()
    ask_ai(f"What do you think about these results after cleaning?\nRows: {data.shape[0]}, Columns: {data.shape[1]}\nDataframe: {pd.DataFrame(data.dtypes, columns=['Data Type'])}\nMissing Counts: {missing_counts[missing_counts > 0]}\nSample Data: {data.head()}\nNumerical Columns:{data.describe()}\nUnique Counts: {unique_counts}\nRemoved Count: {removed_count}")

sl.write("As a result of my cleaning, I have lost one genre. This is probably because this genre had only duplicated tracks. The temp min is now 30.2 BPM, which is far more reasonable than 0.")

sl.subheader("Clustering Data")

sl.write("There are a lot of genres in the dataset. Let's look at all of them.")

genres = sorted(data["track_genre"].unique())
sl.write(f"The dataset contains {len(genres):,} genres.")
with sl.expander("List of Genres"):
    sl.dataframe(pd.DataFrame({"Genre": genres}), height=300, hide_index=True)

sl.write("After removing duplicates, it appears that I lost one genre. This means that one genre was entirely composed of duplicate songs.")

sl.write("It will be difficult to perform our analysis on 113 genres. Instead of performing our analysis per genre, let's do it on groups of genres in clusters based on similarity")

with sl.expander("AI Advice"):
    ask_ai(f"Here is a list of genres in my dataset: [{", ".join(genres)}]. I want to perform analysis on them, but there are too many. I want to group them into clusters that are similar, so later I can determine if popularity and energy are correlated. You saw the features earlier. How can I group the genres into clusters that are best for my later analysis without reducing its usefulness?")
    ask_ai("I will use K-Means. What features should I use?")
    ask_ai("Why use energy if I am measuring the correlation of it later? Isn't that bad?")
    ask_ai("How many clusters should I create?")

clustering_features = ["acousticness", "danceability", "instrumentalness", "tempo", "valence"]
feature_names = ", ".join(clustering_features[:-1])
feature_names += f", and {clustering_features[-1]}"

sl.write(f"Let's create clusters using K-Means. Use Elbow method to determine amount of clusters. We can decide on which genres should be in which cluster by using K-Means. We can optimize the centroids of the K-Means around the features {feature_names}. Energy and popularity are not used in this analysis because they will be compared later.")

with sl.expander("AI Advice"):
    ask_ai(f"Add \"Cluster\" as a new column to the data dataframe with our result. Now, I want to do K-Means using scikit-learn. Generate code to do this. Use the elbow method to determine the cluster count.")

# 1. Aggregate mean audio features per genre
genre_features = data.groupby('track_genre')[clustering_features].mean()

# 2. Scale features
scaler = StandardScaler()
genre_features_scaled = scaler.fit_transform(genre_features)

# 3. Elbow method to find optimal k
inertia = []
K_range = range(1, 20)
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=99)
    kmeans.fit(genre_features_scaled)
    inertia.append(kmeans.inertia_)

with sl.expander("Elbow Method"):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(K_range, inertia, 'bo-')
    ax.set_xticks(list(K_range))
    ax.set_xlabel('Number of clusters (k)')
    ax.set_ylabel('Inertia')
    ax.set_title('Elbow Method For Optimal k')
    ax.grid(True)
    sl.pyplot(fig)
    plt.close(fig)

sl.write("Looking at the chart, the line starts flattening when K=5. This means we should have 5 clusters.")

# --- After inspecting the plot, choose your k ---
# For example, let's say you choose k=10
cluster_count = 5

# 4. Fit K-Means with the selected k
kmeans_final = KMeans(n_clusters=cluster_count, random_state=99)
genre_features['Cluster'] = kmeans_final.fit_predict(genre_features_scaled) + 1

# 5. Map cluster labels back to the original data dataframe
# Create a dictionary: genre -> cluster
genre_to_cluster = genre_features['Cluster'].to_dict()

# Add 'Cluster' column to data by mapping track_genre
data['Cluster'] = data['track_genre'].map(genre_to_cluster)

cluster_names = []
with sl.expander("AI: Name the Clusters"):
    cluster_genre_name_lists = []
    for cluster in range(1, cluster_count + 1):
        cluster_genres = data.loc[data["Cluster"] == cluster, "track_genre"].drop_duplicates()
        cluster_genre_name_lists.append(f"[{', '.join(cluster_genres)}]")
    cluster_genre_names = f"[{", ".join(cluster_genre_name_lists)}]"
    clusters = ask_ai(f"I want to name the K-Means cluster results. Return a comma-separated list of strings with nothing else. These are the genres per cluster: {cluster_genre_names}. Make sure each cluster has a unique name.")
    cluster_names = clusters.split(",")
    for cluster in range(cluster_count):
        cluster_names[cluster] = cluster_names[cluster].strip()

cluster_name_text = ", ".join(cluster_names[:-1])
cluster_name_text += f", and {cluster_names[-1]}"

sl.write(f"I used the AI in order to come up with names for each cluster based on the genres they contain. The names are {cluster_name_text}.")

sl.write("Now, let's view the K-Means result.")

with sl.expander("AI Advice"):
    ask_ai(f"Generate me code to output tables with a list of the genres in each cluster, each in a streamlit expander.")
    ask_ai(f"Generate code to output a 3D scatterplot showing how clusters are related to the features acousticness, danceability, and instrumentalness.")
    
with sl.expander("K-Means Result"):
    cluster_summary = genre_features.groupby("Cluster")[clustering_features].mean()
    sl.write(cluster_summary.round(2))
    fig = Figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    for cluster in range(1, cluster_count + 1):
        cluster_genres = genre_features[genre_features["Cluster"] == cluster]
        ax.scatter(
            cluster_genres[clustering_features[0]],
            cluster_genres[clustering_features[1]],
            cluster_genres[clustering_features[2]],
            label=f"Cluster {cluster}",
            cmap="tab10",
            alpha=0.8,
            edgecolor='k'
        )
    ax.set_xlabel(f"Average {clustering_features[0].capitalize()}")
    ax.set_ylabel(f"Average {clustering_features[1].capitalize()}")
    ax.set_zlabel(f"Average {clustering_features[2].capitalize()}")
    ax.set_title("Scatter Plot of Genre Clusters")
    ax.legend()
    sl.pyplot(fig)

for cluster in range(1, cluster_count + 1):
    cluster_genres = genre_features[genre_features["Cluster"] == cluster]
    with sl.expander(f"Cluster {cluster}: {cluster_names[cluster - 1]} ({len(cluster_genres)} genres)"):
        cluster_table = cluster_genres[clustering_features].round(2)
        sl.dataframe(cluster_table)

sl.write("It looks good! The tracks are organized into clusters of genres with clear connection to one another.")

sl.write(f"The scatterplot is not quite clear because I could only draw the data with 3 dimensions, but there were {cluster_count} clusters in total.")

sl.write("Now, we can analyze attributes of the clusters we created in more detail. I need to think about how to determine outliers.")

with sl.expander("AI Advice"):
    ask_ai("I want to analyze the popularity and variance in box and whisker plots. How should I determine what are outliers?")

sl.write("I will determine outliers using the IQR method. I will create box-and-whisker plots for all clusters for both energy and popularity. Outliers will be outside the whiskers.")

with sl.expander("AI Advice"):
    ask_ai("I want to analyze the clusters with a chart of 5 number summary including standard deviation and variance. I also want box and whisker plots for the features we will analyze. I want one set for popularity across all 5 clusters and another set for energy. I want outliers to be determined with IQR.")

for column in ["energy", "popularity"]:
    with sl.expander(f"{column.capitalize()} by Cluster"):
        grouped = data.groupby("Cluster")[column]
        summary = grouped.describe()
        summary["var"] = grouped.var()
        sl.write(summary[["count", "min", "25%", "50%", "75%", "max", "std", "var"]].round(2))
        fig = Figure(figsize=(10, 4))
        ax = fig.subplots()
        sns.boxplot(data=data, x="Cluster", y=f"{column}", ax=ax)
        ax.set_ylabel(column.capitalize())
        fig.tight_layout()
        sl.pyplot(fig)

with sl.expander("AI Advice"):
    ask_ai("I just analyzed the energy and popularity ranges. I see a lot of outliers. Do these matter for the correlation analysis?")

sl.write("I see a lot of outliers, but I will not worry about them because they are valid data points. Removing them would make our analysis less accurate.")

with sl.expander("AI Advice"):
    ask_ai("I want to make scatterplots for each cluster with popularity on the y-axis and energy on the x-axis. Generate code for this. I want each plot in a separate Streamlit expander per cluster, with regression lines.")

for cluster in range(1, cluster_count + 1):
    with sl.expander(f"Energy and Popularity for Cluster {cluster}: {cluster_names[cluster - 1]}"):
        tracks = data[data["Cluster"] == cluster]
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.regplot(
            x='energy',
            y='popularity',
            data=tracks,
            scatter_kws={'alpha':0.1, 's':8},
            line_kws={'color':'red'},
            ax=ax
        )
        ax.set_title(f'Popularity vs Energy - {cluster_names[cluster - 1]}')
        ax.set_xlabel('Energy')
        ax.set_ylabel('Popularity')
        sl.pyplot(fig)

with sl.expander("AI Advice"):
    ask_ai("The charts appear to be uniformly distributed. What does this mean for correlations between energy and popularity?")

sl.write("The charts appear to be uniformly distributed. This suggests that our analysis will not find a correlation between energy and popularity.")

sl.header("Correlation by Genre")

with sl.expander("AI Advice"):
    ask_ai("I have my clusters determined. What else should I do before doing correlation tests on energy and popularity?")
    ask_ai("If I leave outliers, will this affect normalization? Will this negatively affect a Pearson correlation?")
    ask_ai("Generate me code to do Spearman correlation. cluster_count is amount of clusters, and its 1 indexed. data is a Pandas DataFrame containing all tracks including Cluster id.")

sl.write("Since I am leaving the outliers in my data, I will analyze my data with a Spearman correlation coefficient. A Pearson correlation could be negatively affected by so many outliers.")

sl.write("Time to calculate the Spearman correlation values. Then, I will create some charts so I can analyze the result.")

corr_pvals = []
cluster_sizes = []
for cluster_id in range(1, cluster_count + 1):
    cluster_data = data[data['Cluster'] == cluster_id]
    corr, pval = spearmanr(cluster_data['energy'], cluster_data['popularity'])
    corr_pvals.append((corr, pval))
    cluster_sizes.append(len(cluster_data))

with sl.expander("AI Advice"):
    ask_ai("I want to make a bar chart showing differences between the correlation strengths of clusters. Names are stored in the Python list cluster_names, which has size cluster_count. corr_pvals is a Python list of tuples containing Spearman correlation results and p-values. Generate code for me. It should be in sl.expander(\"Cluster Correlations\"). I also want another bar graph showing the directions of the correlations.")
    ask_ai("How measure strength of Spearman correlation?")

correlations = [item[0] for item in corr_pvals]
p_values = [item[1] for item in corr_pvals]

with sl.expander("Cluster Correlations"):
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(cluster_names, np.abs(correlations), color='skyblue')
    ax.set_ylabel('Absolute Spearman Correlation')
    ax.set_title('Absolute Spearman Correlation Strengths by Cluster')
    ax.set_ylim(0, 1)
    ax.bar_label(bars, fmt='%.2f')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    sl.pyplot(fig)
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    colors = ['green' if p <= 0.05 else 'gray' for p in p_values]
    bars2 = ax2.bar(cluster_names, correlations, color=colors)
    ax2.set_ylabel('Spearman Correlation')
    ax2.set_title('Spearman Correlation by Cluster (Green = p ≤ 0.05)')
    ax2.set_ylim(-1, 1)
    ax2.axhline(0, color='black', linewidth=0.8)
    ax2.bar_label(bars2, fmt='%.2f')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    sl.pyplot(fig2)

sl.write("These charts confirm my earlier thinking that were was very little correlation between energy and popularity in my dataset. The strongest correlation is for the Ambient & Classical tracks, which have a negative correlation of -.13.")

sl.write("I should perform a statistical test to determine whether the Spearman correlations are significantly different from one another.")

with sl.expander("AI Advice"):
    ask_ai("Now, I want to perform a test to see if the correlations are statistically significant between clusters. What test should I do?")
    ask_ai("Generate code to do this.")
    ask_ai("Yes, I want this integrated into my app. I want an expander showing results.")
    ask_ai("How do I describe this test? What is my Null Hypothesis? Alt Hypothesis? What do I write to streamlit?")

def fisher_z(r):
    """Convert correlation coefficient to Fisher's z."""
    return 0.5 * np.log((1 + r) / (1 - r))

def compare_correlations(r1, n1, r2, n2):
    """
    Compare two independent Spearman correlations using Fisher's z-test.

    Parameters:
    - r1, r2: correlation coefficients
    - n1, n2: sample sizes used to compute r1 and r2

    Returns:
    - z_stat: z statistic for difference
    - p_value: two-tailed p-value
    """
    # Handle edge cases where r is exactly 1 or -1
    if abs(r1) == 1 or abs(r2) == 1:
        return None, None  # Cannot compute Fisher z for perfect correlations

    z1 = fisher_z(r1)
    z2 = fisher_z(r2)
    se = np.sqrt(1/(n1 - 3) + 1/(n2 - 3))
    z_stat = (z1 - z2) / se
    p_value = 2 * (1 - norm.cdf(abs(z_stat)))  # two-tailed
    return z_stat, p_value

sl.write("I can perform a Fisher's z-test for comparing independent Spearman correlations. This test evaluates whether the strength of the monotonic association (Spearman correlation) between energy and popularity differs significantly between two independent clusters of songs.")
sl.write("My Null Hypothesis is the Spearman correlation between energy and popularity is the same in both clusters.")
sl.write("My Alternative Hypothesis is that the Spearman correlation between energy and popularity is different between the two clusters.")

def show_fisher_z_results(title, correlations, sizes, names):
    results = [[(None, None) for name in names] for name in names]
    rows = []

    with sl.expander(title):
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                z_stat, p_val = compare_correlations(
                    correlations[i][0], sizes[i],
                    correlations[j][0], sizes[j],
                )
                results[i][j] = (z_stat, p_val)

                if p_val is None:
                    result_text = "Unavailable"
                    significant = "Unavailable"
                else:
                    result_text = f"z = {z_stat:.3f}, p = {p_val:.4g}"
                    significant = "Yes" if p_val < 0.05 else "No"

                rows.append({
                    "Cluster 1": names[i],
                    "Cluster 2": names[j],
                    "Result": result_text,
                    "Reject Null Hypothesis?": significant,
                })

        sl.table(rows)

    return results

z_test_result = show_fisher_z_results(
    "Compare Correlations Between Clusters",
    corr_pvals,
    cluster_sizes,
    cluster_names,
)

with sl.expander("AI Advice: Interpreting the Correlations"):
    prompt = "I measured the Spearman correlation between track energy and popularity within each genre cluster. I then used pairwise z tests to compare the correlations. A track counts once in only one cluster. \n\nSpearman results by cluster:\n"
    for i in range(cluster_count):
        prompt += f"Cluster {cluster} ({cluster_names[cluster_count - 1]}): rho = {corr_pvals[i][0]:.4f}, p = {corr_pvals[i][1]:.4g}\n"
    prompt += "\nPairwise Fisher z test results:\n"
    for i in range(cluster_count):
        for j in range(cluster_count):
            if j <= i:
                continue
            prompt += f"Cluster {cluster_names[i]} vs. cluster {cluster_names[j]}: z = {z_test_result[i][j][0]:.4f}, p = {z_test_result[i][j][1]:.4g}\n"
    prompt += "\nHow should I interpret the direction and strength of the correlations? Explain the difference between testing whether one cluster's correlation is zero and testing whether two clusters' correlations differ."
    ask_ai(prompt)
    ask_ai("Is there a statistically significant correlation between energy and popularity in Spotify tracks, and how does the strength and direction of this correlation vary across genres?")

sl.write("The differences between correlations are significant for some cluster pairs, but all of the correlations are weak. Practically speaking, I can conclude that energy is not a strong predictor of popularity across genres.")

sl.header("Popularity Predictor Models")

with sl.expander("AI Advice"):
    ask_ai("I am done with my analysis. Now, I want to shift to a different task. I want to make a machine learning model that can take in features about a track and predict whether it is popular. What should I do?")
    ask_ai("I like your example source, but I want the output in streamlit inside an expander with table showing classification report.")

sl.subheader("Random Forest Classifier")

sl.write("Using the Spotify Tracks Dataset, I am going to make a machine-learning classifier that can determine whether a Spotify track is popular based on its features. I will consider a song popular if its popularity score is greater than or equal to 70. This is a binary classification. I will create a Random Forest model and split the data into training and testing sets. I need to remove duplicate tracks before I make this model.")

dropped_data = data.drop_duplicates(
    subset=["track_id"]
).reset_index(drop=True)

dropped_data['popular'] = (dropped_data['popularity'] >= 70).astype(int)

# Select features
feature_cols = ['energy', 'danceability', 'acousticness', 'instrumentalness', 'tempo', 'valence', 'loudness']
X = dropped_data[feature_cols]
y = dropped_data['popular']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

report_dict = classification_report(y_test, y_pred, output_dict=True)
report_df = pd.DataFrame(report_dict).transpose()

with sl.expander("Random Forest Classification Report"):
    sl.write("Classification report for predicting track popularity (popular if popularity >= 70).")
    # Format floats nicely
    sl.dataframe(report_df.style.format({
        'precision': '{:.2f}',
        'recall': '{:.2f}',
        'f1-score': '{:.2f}',
        'support': '{:.0f}'
    }))
    sl.write(f"ROC AUC: {roc_auc_score(y_test, y_proba):.3f}")

sl.write("I will use the AI to help me understand the classification report.")

with sl.expander("AI Advice"):
    ask_ai(f"How good are these results?\n\n{classification_report(y_test, y_pred)}\n\nROC AUC: {roc_auc_score(y_test, y_proba)}")

sl.write("The first two rows of the above table explain the \"classes\" of predictions from our model. Class 0 contains songs that are not popular, while class one contains popular songs. Notice that class 1 contains only 625 songs, while class 0 contains 17,292 songs. This imbalance will negatively effect predictions of this model.")

sl.write("The accuracy row reflects on the model's ability to correctly classify the majority class. While the accuracy is a high value of 96%, it is not accurate here because class 0 contains 96\% of tracks. The accuracy is highly effected by the difference in class sizes.")

sl.write("The macro average is the metrics when treating both classes equally, and the weighted averges are the metrics when weighted by count. The macro averges show poor performance because the minority class drags down the average.")

sl.write("The ROC AUC of about 0.68 indicates that the model has some ability to discriminate popular vs. not popular tracks better than random (0.5), but performance is modest.")

sl.write("The model is good at recognizing popular tracks, but not as good at recognizing tracks that are not popular. Also, it has a hard time recognizing songs that are extremely popular. This problem stems from the fact that there is a significant imbalance in the dataset. It contains a lot of tracks with low popularity, and only a few tracks with high popularity.")

sl.subheader("Linear Regression Model")

with sl.expander("AI Advice"):
    ask_ai("I want to make a simpler model now. How about a linear regression model?")
    ask_ai("With a linear regression model, do I have to worry about outliers?")
    ask_ai("Generate code to remove outliers for me.")

sl.write("Now, I will make a linear regression model. This should be simpler than the previous Random Forest model. However, there is a problem I have to deal with first. Previously, when I was performing my data analysis on the correlation between energy and popularity, I left the outliers because they were valid values. I used the Spearman correlation method so that the outliers did not affect my results. However, now that I am creating a linear regression model, I need to remove the outliers to prevent them from distorting my model.")

feature_cols = [
    "energy", "danceability", "acousticness",
    "instrumentalness", "tempo", "valence", "loudness"
]

X = dropped_data[feature_cols]
y = dropped_data["popularity"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

q1 = X_train.quantile(0.25)
q3 = X_train.quantile(0.75)
iqr = q3 - q1

lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

outliers = (
    (X_train < lower_bound) | (X_train > upper_bound)
).any(axis=1)

outliers_removed = outliers.sum()
percent_removed = outliers.mean() * 100

X_train = X_train.loc[~outliers]
y_train = y_train.loc[~outliers]

sl.write(
    f"Removed {outliers_removed:,} outlier tracks "
    f"({percent_removed:.2f}% of training data)."
)

sl.write("Now that the outliers are removed, I can train the linear regression model.")

# Train linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict on test set
y_pred = model.predict(X_test)

# Evaluate
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

metrics_df = pd.DataFrame({
    'Metric': ['Mean Squared Error (MSE)', 'Mean Absolute Error (MAE)', 'R-squared (R²)'],
    'Value': [mse, mae, r2]
})
sample_df = pd.DataFrame({
    'Actual Popularity': y_test.values[:10],
    'Predicted Popularity': y_pred[:10]
})

with sl.expander("Linear Regression Model Performance"):
    sl.write("Regression metrics for predicting track popularity:")
    sl.dataframe(metrics_df.style.format({'Value': '{:.4f}'}))
    sl.write("Sample predictions vs actual popularity:")
    sl.dataframe(sample_df.style.format({'Actual Popularity': '{:.1f}', 'Predicted Popularity': '{:.1f}'}))

sl.write("I will use the AI to help me understand the model performance.")

with sl.expander("AI Advice"):
    metrics = metrics_df.to_string(
        index=False,
        float_format="{:.4f}".format
    )
    samples = sample_df.to_string(
        index=False,
        float_format="{:.1f}".format
    )
    ask_ai(
        f"How are these model results?\n\n"
        f"Performance Metrics:\n{metrics}\n\n"
        f"Actual vs. Predicted Popularity:\n{samples}"
    )

sl.write(f"The Mean Squared Error (MSE) is about 495.6. This value measures the average squraed difference between actual and predicted popularity. Since the popularity ranges from 0 to 100, a value of 495.6 is large. The square root of this value is {math.sqrt(495.6)}, which means the predictions of this model are off by this many popularity points on average")

sl.write(f"The Mean Absolute Error (MAE) is about 17.8. This is a measure of the average absolute difference between actual and predicted popularity. For a range of 0 to 100, this value is quite high, indicating that the model predictions are far from the true values.")

sl.write(f"The R-squared value is the proportion of variance in popularity explained by the model. A negative value means that this model performs worse than simply predicting the mean popularity for all tracks. This suggests that the linear regression model is not capturing meaningful patterns in the data.")

sl.write("The linear regression model has poor performance. The model predictions lack variability and do not reflect actual popularity differences well. It cannot capture the relationship between features and popularity because it is underfitting. This appears to be because the features in this model do not have strong linear predictive power.")
