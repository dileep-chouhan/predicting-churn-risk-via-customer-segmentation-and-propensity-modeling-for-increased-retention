import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
# --- 1. Synthetic Data Generation ---
np.random.seed(42) # for reproducibility
n_customers = 500
data = {
    'Recency': np.random.randint(1, 365, n_customers),  # Days since last purchase
    'Frequency': np.random.poisson(lam=5, size=n_customers),  # Number of purchases
    'MonetaryValue': np.random.normal(loc=100, scale=50, size=n_customers), # Average purchase value
    'Churn': np.random.binomial(1, 0.2, n_customers) # 0 = No churn, 1 = Churn
}
df = pd.DataFrame(data)
# --- 2. Data Analysis and Customer Segmentation ---
# Feature Scaling (optional but recommended for KMeans)
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
df_scaled = scaler.fit_transform(df[['Recency', 'Frequency', 'MonetaryValue']])
# KMeans Clustering
kmeans = KMeans(n_clusters=3, random_state=42) # Experiment with different numbers of clusters
df['Cluster'] = kmeans.fit_predict(df_scaled)
# Analyze cluster characteristics
print("Cluster Characteristics:")
print(df.groupby('Cluster')[['Recency', 'Frequency', 'MonetaryValue', 'Churn']].mean())
# --- 3. Propensity Modeling ---
# Prepare data for propensity modeling
X = df[['Recency', 'Frequency', 'MonetaryValue']]
y = df['Churn']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Train a Logistic Regression model (you can experiment with other models)
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)
# Make predictions
y_pred = model.predict(X_test)
# Evaluate the model
print("\nModel Evaluation:")
print(classification_report(y_test, y_pred))
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
# --- 4. Visualization ---
# Visualize Clusters (example: scatter plot of Recency vs. MonetaryValue)
plt.figure(figsize=(8, 6))
sns.scatterplot(x='Recency', y='MonetaryValue', hue='Cluster', data=df, palette='viridis')
plt.title('Customer Segmentation')
plt.xlabel('Recency')
plt.ylabel('MonetaryValue')
plt.savefig('customer_segmentation.png')
print("Plot saved to customer_segmentation.png")
#Visualize Churn Rate by Cluster
plt.figure(figsize=(8,6))
churn_rates = df.groupby('Cluster')['Churn'].mean()
plt.bar(churn_rates.index, churn_rates.values)
plt.xlabel("Cluster")
plt.ylabel("Churn Rate")
plt.title("Churn Rate by Customer Segment")
plt.savefig("churn_rate_by_cluster.png")
print("Plot saved to churn_rate_by_cluster.png")