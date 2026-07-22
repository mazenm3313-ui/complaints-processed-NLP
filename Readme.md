# 🏦 Financial Complaint Classification using DistilBERT

A deep learning NLP project that classifies customer financial complaints into predefined categories using a fine-tuned DistilBERT model from Hugging Face Transformers.

---

## 📌 Overview

This project uses Transfer Learning with DistilBERT to automatically classify financial complaints submitted by customers.

The model was fine-tuned on the Consumer Financial Protection Bureau (CFPB) complaint dataset and deployed with an interactive Gradio web interface.

---
## 🚀 Features

- Fine-Tuned DistilBERT Model
- Text Classification
- Interactive Gradio Web App
- Confidence Scores
- Real-time Prediction
- Modern User Interface
- Easy Deployment

---

## 📂 Dataset

Dataset:

Consumer Financial Protection Bureau (CFPB) Financial Complaint Dataset

Number of Classes:

- 💳 Credit Card
- 📊 Credit Reporting
- 📞 Debt Collection
- 🏠 Mortgages & Loans
- 🏦 Retail Banking

Total Samples:

- Training: 113,687
- Validation: 24,362
- Testing: 24,362

---

## 🧠 Model

Model Architecture

- DistilBERT
- Hugging Face Transformers
- Fine-Tuning
- AdamW Optimizer
- CrossEntropy Loss

---

## 📊 Results

| Metric | Score |
|---------|-------|
| Accuracy | **89.00%** |
| Precision | **88.88%** |
| Recall | **89.00%** |
| F1 Score | **88.91%** |

---

## 📈 Model Comparison

| Model | Accuracy |
|--------|---------:|
| Simple RNN | 59% |
| LSTM | 84% |
| GRU | 85% |
| DistilBERT | **89%** |

DistilBERT achieved the best overall performance among all evaluated models.

---

## 🖥️ Application

The project includes a Gradio web application where users can:

- Enter a financial complaint
- Predict the complaint category
- View confidence scores
- Test with example complaints

---

## 🛠️ Technologies

- Python
- TensorFlow
- Hugging Face Transformers
- PyTorch
- Gradio
- Scikit-learn
- Pandas
- NumPy

---

## 📁 Project Structure

```text
Financial-Complaint-Classification/
│
├── app.py
├── requirements.txt
├── README.md
├── best_distilbert/
├── screenshots/
└── notebook.ipynb
```

---

## ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Financial-Complaint-Classification.git
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
python app.py
```

---


## 🔮 Future Improvements

- Support more complaint categories
- Deploy using Hugging Face Spaces
- Docker Support
- REST API
- Model Optimization
- Explainable AI (XAI)

---

## 👨‍💻 Author

**Mazen Magdy**

AI Engineer | Machine Learning | Deep Learning | NLP

GitHub:
https://github.com/mazenm3313-ui

LinkedIn:
www.linkedin.com/in/mazen-magdy-a6231b247

---