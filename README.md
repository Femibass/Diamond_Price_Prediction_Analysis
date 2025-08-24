# Diamond Price Prediction

## Project Overview
This project focuses on predicting diamond prices using machine learning. The analysis is performed in a Jupyter notebook, and the results are deployed as an interactive web application using Gradio.

## Analysis Highlights
- **Data Source**: The dataset contains information about various diamond attributes including carat, cut, color, clarity, and dimensions.
- **Key Features**:
  - Carat weight
  - Cut quality (Ideal, Premium, Good, Very Good, Fair)
  - Size (calculated as x * y * z)
- **Model**: Random Forest Regressor was used for price prediction.
- **Data Preprocessing**:
  - Categorical variables (cut, color) were encoded numerically
  - Size was calculated from dimensions (x, y, z)
  - Data was split into training and testing sets

## Gradio Web Application
The application provides a user-friendly interface to predict diamond prices based on key features:

![Gradio App Interface](Figures/gradio_model1.png)

### Features:
- **Interactive Inputs**:
  - Carat weight (0.2 to 5.0)
  - Cut quality dropdown (Ideal, Premium, Good, Very Good, Fair)
  - Size input (3.0mm to 15.0mm)
- **Example Inputs** for quick testing
- **Error Handling** for invalid inputs
- **Clear** button to reset all fields

### How to Run
1. Install the required packages:
   ```bash
   pip install -r requirements.txt