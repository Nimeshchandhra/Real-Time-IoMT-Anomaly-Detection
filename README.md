# Network anomaly detection for IoMT research

A Django dashboard for exploring network intrusion classification in the context of the Internet of Medical Things (IoMT). Upload network records, compare classifiers and enter the measurements of a single flow to predict its traffic category.

**Scope** · The included UNSW-NB15 data represents general network traffic. The dashboard supports CSV analysis and manual prediction. It does not establish real-time capture or performance on medical devices.

## Two workflows

| Workflow | Input | Output |
| --- | --- | --- |
| [Dashboard comparison](detector_app/views.py) | Uploaded CSV, followed by preprocessing and training | Accuracy, precision, recall, F1 and confusion matrices for comparing models |
| [Prediction model](ml_training/train_model.py) | Bundled training CSV | A stacking classifier, fitted scaler and label encoder used by the detection form |

The training script splits the data into stratified training and test sets (80/20), then fits the scaler on the training partition. It combines random forest, XGBoost and neural network models. The target is `attack_cat`.

## Run locally

Use Python 3.12 in a fresh virtual environment. The full [environment snapshot](requirements.txt) includes GPU-specific packages. For the Django and training paths, start with the direct dependencies below.

```sh
python -m pip install Django pandas numpy scikit-learn xgboost joblib matplotlib seaborn
cd ml_training
python -c "from pathlib import Path; Path('ml_models').mkdir(exist_ok=True)"
python train_model.py
cd ..
python manage.py migrate
python manage.py runserver
```

Run training from inside `ml_training/` so the script can find [the CSV](ml_training/data/UNSW_NB15_training-set.csv). Confirm that `ml_models/` contains `stacking_model.pkl`, `scaler.pkl` and `label_encoder.pkl` before using detection. Generate these files locally from trusted data.

## Try a prediction

Open [the dashboard](http://127.0.0.1:8000/), register and sign in. Choose a row from the CSV and enter its ten values on the detection page.

| Fields | Meaning |
| --- | --- |
| `dur`, `rate` | Flow duration and packet rate |
| `spkts`, `dpkts`, `sbytes`, `dbytes` | Packet and byte counts in each direction |
| `sttl`, `dttl`, `sload`, `dload` | Time-to-live and traffic load in each direction |

Compare the returned category with the row’s label as a wiring check. Use held-out data for performance evaluation. Training through the dashboard and generating the three detection files are separate operations.
