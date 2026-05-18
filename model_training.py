import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Loading credit card transaction dataset
transaction_data = pd.read_csv("creditcard.csv")

# Separating input features and output target
features = transaction_data.drop("Class", axis=1)
target = transaction_data["Class"]

# Splitting dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    features,
    target,
    test_size=0.2,
    random_state=42
)

# Creating Random Forest model
fraud_detection_model = RandomForestClassifier()

# Training the model
fraud_detection_model.fit(X_train, y_train)

# Predicting results on test data
predicted_output = fraud_detection_model.predict(X_test)

# Calculating accuracy
model_accuracy = accuracy_score(y_test, predicted_output)

print("Fraud Detection Model Accuracy:", model_accuracy)

# Saving trained model
joblib.dump(fraud_detection_model, "fraud_model.pkl")

print("Fraud Detection Model Saved Successfully")