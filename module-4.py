import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

df = pd.read_csv("structured_endometriosis_data.csv")
x = df.drop(columns=["Diagnosis"])

scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)

k_range = range(2,11)
inertia, sil_scores = [], []

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(x_scaled)
    inertia.append(kmeans.inertia_)
    sil_scores.append(silhouette_score(x_scaled, labels))

plt.figure(figsize=(8,5))
plt.plot(k_range, inertia, marker='o')
plt.title('Elbow Method: Finding the Optimal K')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.xticks(k_range)
plt.show()


kmeans = KMeans(n_clusters=3, random_state=42)
df['Cluster'] = kmeans.fit_predict(x_scaled) + 1

features = ["Age", "Menstrual_Irregularity", "Chronic_Pain_Level",
            "Hormone_Level_Abnormality", "Infertility", "BMI"]

for k in sorted(df['Cluster'].unique()):
    print(f'\n================ Cluster {k} ==============')
    cluster_df = df[df['Cluster'] == k]
    print(cluster_df[features].head(20).round(2))
