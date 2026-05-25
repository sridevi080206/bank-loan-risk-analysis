import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression

from sklearn.preprocessing import LabelEncoder

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

# Load dataset
df = pd.read_csv("Data/credit_risk_dataset.csv")

# Remove missing values
df = df.dropna()

# Encode categorical columns
le = LabelEncoder()

text_columns = df.select_dtypes(include='object').columns

for col in text_columns:
    df[col] = le.fit_transform(df[col])

# Features and target
X = df.drop('loan_status', axis=1)

y = df['loan_status']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy)

# Confusion Matrix
cm = confusion_matrix(y_test, predictions)

print("\nConfusion Matrix:\n")

print(cm)

# Classification Report
print("\nClassification Report:\n")

print(classification_report(y_test, predictions))

print("\nModel trained successfully")