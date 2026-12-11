# Customer Churn Prediction System

A Machine Learning-based web application that predicts whether a telecom customer is likely to leave the company (churn) or continue using its services.

## Project Overview

Customer churn is an important challenge for telecom companies. This project uses Machine Learning to analyze customer information and predict the possibility of churn.

The application also provides an interactive dashboard to explore customer data, analyze churn patterns, and make predictions.

## Features

- Customer churn prediction using Machine Learning.
- Interactive dashboard built with Streamlit.
- Customer analytics and churn distribution visualization.
- Contract-wise churn analysis.
- Monthly charges analysis.
- Interactive filters for customer data.
- CSV download functionality.
- Customer details input for individual predictions.
- Churn probability display.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Machine Learning Model

- Algorithm: Random Forest Classifier
- Data preprocessing using Scikit-learn Pipeline
- StandardScaler for numerical features
- OneHotEncoder for categorical features
- Train-test split: 80:20
- Model Accuracy: Approximately 78.75%

## Dataset

The project uses the Telco Customer Churn dataset.

- Original records: 7,043
- Records after preprocessing: 7,032
- Target column: Churn

## Project Structure

```text
Customer-Churn-Prediction/
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── models/
│   └── churn_model.pkl
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/AbhishekUdare/Customer-Churn-Prediction.git
```

### 2. Navigate to Project Folder

```bash
cd Customer-Churn-Prediction
```

### 3. Create Virtual Environment

```bash
python -m venv venv
```

### 4. Activate Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## Model Training

To train the Machine Learning model again, run:

```bash
python train_model.py
```

## Author

**Abhishek Udare**

GitHub: [AbhishekUdare](https://github.com/AbhishekUdare)

## Project Purpose

This project was developed to gain practical experience in Python programming, data analysis, machine learning, model deployment, and interactive dashboard development.