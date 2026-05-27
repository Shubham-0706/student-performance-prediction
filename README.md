# Student Performance Prediction System (PredictaGrade)

A complete, beginner-friendly Machine Learning mini-project built with Python, Flask, Scikit-learn, and SQLite. This system predicts a student's final exam performance based on academic indicators like study hours, attendance percentage, assignments completed, internal assessment marks, and previous semester scores.

---

## 🌟 Features

1. **Machine Learning Pipeline**:
   - Automated synthetic dataset generation containing 600 student records (`student_performance.csv`).
   - Missing value imputation using feature medians.
   - Standardized features via `StandardScaler`.
   - Supervised `LinearRegression` training, logging MAE, MSE, and $R^2$ Scores.
   - Serialized deployment artifacts via `pickle` (`model.pkl`).

2. **Premium Dashboard UI**:
   - Modern glassmorphism layout with backdrop blurs and responsive layouts.
   - Dual Theme: Native Light & Dark modes that persist in browser memory (`localStorage`).
   - Dynamic real-time ranges and labels synced for interactive user configurations.
   - Seamless asynchronous (Fetch API) predictions without full-page reloads.

3. **Data Visualizations**:
   - **Interactive Insights**: Live **Chart.js** Radar chart comparing the current student's normalized scores side-by-side with dataset averages.
   - **Static Analytics**: Matplotlib & Seaborn regression plots and feature coefficient weights rendered inside the dashboard.

4. **Administrative Portal**:
   - Session-based admin login with interactive form validation.
   - Prediction logs stored in local **SQLite** database (`predictions.db`).
   - Log management: Search/Filter predictions by category, delete individual records, or clear the entire history.

5. **Appraisal PDF Reports**:
   - On-demand PDF generation of academic reports using `reportlab`.
   - Clean tables, typography, model validation metrics, and colored grade status badges.

---

## 📂 Project Structure

```
Student-Performance-Prediction/
│── app.py                      # Flask Application controller
│── train_model.py              # Script to generate dataset, preprocess, train, and save model
│── prediction.py               # Preprocessing & prediction helper class
│── student_performance.csv     # Synthetic dataset (600 student records)
│── model.pkl                   # Pickled trained model & scaling metadata
│── predictions.db              # SQLite Database for history logs (created at runtime)
│── requirements.txt            # Python library dependencies
│── README.md                   # Setup instructions and documentation
│── templates/
│   │── dashboard.html          # Main student prediction dashboard
│   │── login.html              # Admin portal login interface
│   │── history.html            # Database logs viewer table
│── static/
│   │── css/
│   │   └── style.css           # CSS variables, glassmorphic layout, animations
│   │── js/
│   │   └── main.js             # Form fetch handler, radial gauge animation, Chart.js radar
│   └── images/
│       │── study_hours_vs_marks.png   # Pre-generated Seaborn regression chart
│       │── attendance_vs_marks.png    # Pre-generated Seaborn regression chart
│       └── feature_importance.png     # Pre-generated model coefficients plot
```

---

## ⚙️ Prerequisites & Installation

To run this project, make sure you have **Python 3.8+** installed on your system.

### Step 1: Clone or Navigate to the Directory
Open your terminal (PowerShell/CMD on Windows or Terminal on macOS/Linux) and navigate to the project directory:
```bash
cd "c:/Users/RAKESH/OneDrive/Desktop/ML PROJECT"
```

### Step 2: Install Libraries
Install the required packages list from `requirements.txt`:
```bash
pip install -r requirements.txt
```

---

## 🚀 How to Run the Project

### Step 1: Train the Model (Optional)
The project comes with a pre-trained model and static images. If you wish to regenerate the dataset and retrain the Linear Regression model, run:
```bash
python train_model.py
```
This script will output the regression performance metrics:
- **Mean Absolute Error (MAE)**: ~3.05 marks
- **Mean Squared Error (MSE)**: ~13.73 marks
- **$R^2$ Score**: ~0.82 (82% variance captured)

It will also populate `student_performance.csv`, `model.pkl`, and regenerate the charts in `static/images/`.

### Step 2: Launch the Web Application
Start the Flask local development server:
```bash
python app.py
```

### Step 3: Access the Interface
Open your web browser and navigate to:
```
http://127.0.0.1:5000/
```

---

## 🔑 Administrative Portal Credentials

To access the history logs and clear database operations, use these credentials on the login screen:
- **Username**: `admin`
- **Password**: `adminpassword123`

---

## 📈 Performance Classification Boundaries

Students are categorized into four performance classes based on their predicted final marks:
- 🥇 **Excellent**: $\ge 85\%$ (Colored in Emerald Green)
- 🥈 **Good**: $70\% - 84\%$ (Colored in Royal Blue)
- 🥉 **Average**: $50\% - 69\%$ (Colored in Amber Orange)
- 🚨 **Poor**: $< 50\%$ (Colored in Soft Crimson Red)
