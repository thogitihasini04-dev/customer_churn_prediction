import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

os.makedirs("screenshots", exist_ok=True)

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn (1).csv")

print(df.head())

df.drop("customerID", axis=1, inplace=True)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)
df.dropna(inplace=True)

le = LabelEncoder()

for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = le.fit_transform(df[col])


X = df.drop("Churn", axis=1)
y = df["Churn"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


model = RandomForestClassifier()

model.fit(X_train, y_train)


y_pred = model.predict(X_test)


accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)
print("Accuracy:",round(accuracy*100,2),"%")


plt.figure(figsize=(5,2))
plt.text(
    0.5,
    0.5,
    f'Accuracy: {accuracy:.2f}',
    fontsize=18,
    ha='center'
)

plt.axis('off')

plt.savefig("screenshots/accuracy.png")

plt.close()


cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,4))

sns.heatmap(cm, annot=True, fmt='d')

plt.title("Confusion Matrix")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.savefig("screenshots/confusion_matrix.png")

plt.show()

print("Project Completed Successfully")