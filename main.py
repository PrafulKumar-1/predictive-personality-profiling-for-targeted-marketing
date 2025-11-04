import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# Generate synthetic data
data = {
    'time_spent_on_website': np.random.randint(10, 300, 100),
    'pages_visited': np.random.randint(1, 20, 100),
    'products_viewed': np.random.randint(0, 15, 100),
    'items_in_cart': np.random.randint(0, 5, 100),
    'past_purchases': np.random.randint(0, 10, 100),
    'customer_support_interactions': np.random.randint(0, 3, 100),
    'newsletter_subscriptions': np.random.randint(0, 2, 100), # 0 or 1
    'personality_type': np.random.choice(['A', 'B', 'C'], 100)
}

df = pd.DataFrame(data)

# Convert categorical features if any (not needed here, but good practice)
# df = pd.get_dummies(df, columns=['some_categorical_column'], drop_first=True)

# Define features (X) and target (y)
X = df[['time_spent_on_website', 'pages_visited', 'products_viewed', 'items_in_cart', 'past_purchases', 'customer_support_interactions', 'newsletter_subscriptions']]
y = df['personality_type']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train a Random Forest Classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Example of predicting personality type for a new customer
new_customer = pd.DataFrame({
    'time_spent_on_website': [150],
    'pages_visited': [8],
    'products_viewed': [7],
    'items_in_cart': [2],
    'past_purchases': [3],
    'customer_support_interactions': [1],
    'newsletter_subscriptions': [1]
})

predicted_personality = model.predict(new_customer)
print("\nPredicted personality type for the new customer:", predicted_personality[0])