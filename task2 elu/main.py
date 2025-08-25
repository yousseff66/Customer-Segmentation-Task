import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score

df = pd.read_csv("Mall_Customers.csv")   
X = df[["Annual Income (k$)", "Spending Score (1-100)"]]


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

inertias = []
sil_scores = {}

for k in range(2, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    inertias.append(kmeans.inertia_)
    sil_scores[k] = silhouette_score(X_scaled, labels)

# print("Inertias:", inertias)
# print("Silhouette Scores:", sil_scores)


best_k = max(sil_scores, key=sil_scores.get)   
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df["Cluster_KMeans"] = kmeans.fit_predict(X_scaled)

cluster_summary = df.groupby("Cluster_KMeans")[["Annual Income (k$)", "Spending Score (1-100)"]].mean()
cluster_summary["Count"] = df["Cluster_KMeans"].value_counts().sort_index()
print(cluster_summary)

df.to_csv("Mall_Customers_Clustered.csv", index=False)




