import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

data = pd.read_csv("data/UNSW_NB15_training-set.csv")

cols = [
    'dur','spkts','dpkts','sbytes','dbytes',
    'rate','sttl','dttl','sload','dload',
    'attack_cat'
]

data = data[cols].dropna()

X = data.drop('attack_cat', axis=1)

# text labels like Exploits, DoS, ...
y_text = data['attack_cat']

# encode text labels to numbers
le = LabelEncoder()
y = le.fit_transform(y_text)

print("Classes:", list(le.classes_))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

rf = RandomForestClassifier(n_estimators=80, random_state=42, n_jobs=-1)

xgb = XGBClassifier(
    n_estimators=120,
    max_depth=5,
    learning_rate=0.1,
    objective="multi:softmax",
    num_class=len(le.classes_),
    eval_metric="mlogloss",
    n_jobs=-1
)

ann = MLPClassifier(hidden_layer_sizes=(64,), max_iter=300, random_state=42)

stack = StackingClassifier(
    estimators=[('rf', rf), ('xgb', xgb), ('ann', ann)],
    final_estimator=XGBClassifier(
        n_estimators=80,
        max_depth=3,
        learning_rate=0.1,
        objective="multi:softmax",
        num_class=len(le.classes_),
        eval_metric="mlogloss",
        n_jobs=-1
    ),
    cv=3,
    n_jobs=-1
)

stack.fit(X_train, y_train)

pred = stack.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))

# save everything for Django
joblib.dump(stack, "../ml_training/ml_models/stacking_model.pkl")
joblib.dump(scaler, "../ml_training/ml_models/scaler.pkl")
joblib.dump(le, "../ml_training/ml_models/label_encoder.pkl")
