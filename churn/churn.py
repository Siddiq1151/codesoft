import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.utils import compute_sample_weight
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score


def load_and_split_data():

    try:
        data = pd.read_csv("Churn_Modelling.csv")
    except FileNotFoundError:
        print("Error: 'Churn_Modelling.csv' not found.")
        print("Please make sure the file is in the same directory as the script.")
        return None, None, None, None, None

    target_column = "Exited"
    data = data.drop(columns=['RowNumber', 'CustomerId', 'Surname'])
    X = data.drop(columns=[target_column])
    y = data[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    return X, X_train, X_test, y_train, y_test


def create_preprocessor(X):

    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
    categorical_features = X.select_dtypes(include=['object']).columns

    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore')

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )
    
    return preprocessor


def build_pipeline(preprocessor, y_train):
  
    sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)

    gb_model = GradientBoostingClassifier(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=4,
        min_samples_split=20,
        min_samples_leaf=10,
        subsample=0.8,
        random_state=42
    )

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', gb_model)
    ])
    
    return pipeline, sample_weights


def train_and_evaluate(pipeline, X_train, y_train, X_test, y_test, sample_weights):

    pipeline.fit(X_train, y_train, classifier__sample_weight=sample_weights)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1] # Probabilities for the positive class

    roc_auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)

    print("\n--- Optimized Gradient Boosting Performance ---")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4))

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Optimized Gradient Boosting\nROC-AUC: {roc_auc:.3f}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.show()


def main():
  
    X, X_train, X_test, y_train, y_test = load_and_split_data()
    
    if X is None:
        return
    
    preprocessor = create_preprocessor(X)
    
    pipeline, sample_weights = build_pipeline(preprocessor, y_train)
    
    train_and_evaluate(
        pipeline, X_train, y_train, X_test, y_test, sample_weights
    )

if __name__ == "__main__":
    main()