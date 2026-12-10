# AI-Based Student Performance Prediction System

An interactive machine learning web application that predicts student final marks based on academic and lifestyle-related factors.

## Project Overview

This project uses Linear Regression to estimate student performance based on study hours, attendance, previous marks, assignment scores, and sleep hours.

The application provides an interactive dashboard for exploring student data, analyzing performance, and generating predictions.

## Features

- Interactive dashboard using Streamlit
- Student performance analysis
- AI-based marks prediction
- Model evaluation using MAE and R²
- Data visualization

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib

## Machine Learning Algorithm

**Linear Regression**

The model uses academic and lifestyle-related input features to estimate final marks.

## Dataset Description

The dataset contains 20 synthetic sample records with the following attributes:

- Study Hours
- Attendance
- Previous Marks
- Assignment Score
- Sleep Hours
- Final Marks

**Note:** This is an educational prototype. Its small synthetic dataset is not sufficient to establish reliable real-world prediction accuracy.

## Project Structure


Student_Performance_Prediction/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
│
├── dataset/
│   └── student_data.csv
│
└── model/
    └── student_model.pkl


## How to Run

1. Clone this repository.
2. Install the required packages:
```

pip install -r requirements.txt

```
3. Run the application:
```

streamlit run app.py
```

## Future Improvements

- Use a larger real-world dataset.
- Explore additional machine learning algorithms.
- Improve model evaluation.
- Add more interactive visualizations.

## Author

Developed as a BS Computer Science academic project.
