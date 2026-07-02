# 💰 Loan Defaulter Prediction System

An AI-based Loan Defaulter Prediction System developed using Machine Learning and Flask. The application predicts whether a loan applicant is at Low, Medium, or High risk of default based on financial and personal details.

---

## 🚀 Features

- Predicts loan default risk using Machine Learning
- User-friendly web interface
- Real-time prediction
- Credit score support (optional)
- Handles multiple applicant attributes
- Overfitting and underfitting analysis during model training

---

## 🛠 Tech Stack

### Frontend
- HTML5
- CSS3

### Backend
- Python
- Flask

### Machine Learning
- Scikit-learn
- Random Forest Classifier
- StandardScaler

### Libraries
- NumPy
- Pandas
- Pickle

---

## 📂 Project Structure

```text
loan_defaulter_project/
│
├── app.py
├── model.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── loan_data.csv
│
├── model/
│   ├── model.pkl
│   └── scaler.pkl
│
├── templates/
│   └── index.html
```

---

## ⚙️ Installation

Clone the repository

```bash
git clone <repository-url>
```

Go to project folder

```bash
cd loan_defaulter_project
```

Install dependencies

```bash
pip install -r requirements.txt
```

Train the model

```bash
python model.py
```

Run the application

```bash
python app.py
```

Open in browser

```
http://127.0.0.1:5000
```

---

## 📊 Machine Learning Workflow

1. Data Collection
2. Data Preprocessing
3. Feature Engineering
4. Model Training
5. Model Evaluation
6. Prediction using Flask

---

## 📈 Model Evaluation

- Training Accuracy
- Testing Accuracy
- Confusion Matrix
- Overfitting Detection
- Underfitting Detection

---

## 📄 License

This project is created for educational purposes.