import streamlit as st
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

st.title("Movie Recommendation using K-Means Clustering")

st.write("This app groups movies based on rating and popularity.")

# Sample movie dataset
data = {
    "Movie": ["Movie A","Movie B","Movie C","Movie D","Movie E","Movie F","Movie G","Movie H"],
    "Rating": [8.5,7.2,6.5,9.0,8.0,5.5,7.8,6.9],
    "Popularity": [95,70,60,98,85,40,75,65]
}

df = pd.DataFrame(data)

st.subheader("Movie Dataset")
st.dataframe(df)

# Features for clustering
X = df[["Rating","Popularity"]]

# User selects number of clusters
k = st.slider("Select number of clusters",2,5,3)

# Train K-Means model
model = KMeans(n_clusters=k, random_state=42)
df["Cluster"] = model.fit_predict(X)

st.subheader("Clustered Movies")
st.dataframe(df)

# Plot clusters
fig, ax = plt.subplots()

for cluster in range(k):
    cluster_data = df[df["Cluster"]==cluster]
    ax.scatter(cluster_data["Rating"],cluster_data["Popularity"],label=f"Cluster {cluster}")

ax.set_xlabel("Rating")
ax.set_ylabel("Popularity")
ax.set_title("Movie Clusters")

ax.legend()

st.pyplot(fig)

st.success("Movies in the same cluster can be recommended together!")