# SMS Spam Classifier

A machine learning project to classify SMS messages as either **Spam** or **Ham** (not spam).

## Project Structure
- `data/`: Contains the `spam.csv` dataset.
- `model/`: Stores the trained `vectorizer.pkl` and `spam_model.pkl`.
- `app.py`: Streamlit/Flask web application for real-time prediction.
- `train.py`: Script to train the model and save it.
- `requirements.txt`: List of Python dependencies.

## How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model
```bash
python train.py
```

### 3. Run the App
```bash
python app.py
```
