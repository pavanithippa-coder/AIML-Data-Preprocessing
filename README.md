# Credit Score Data Cleaning and Preprocessing

## 1. Project Overview
This project demonstrates data cleaning and preprocessing using Python and the Credit Score dataset. It covers data exploration, duplicate removal, missing-value handling, outlier detection, categorical encoding, and numerical standardization.

## 2. Objectives
- Explore the dataset and understand its structure.
- Identify and handle missing values.
- Remove duplicate records.
- Detect and remove outliers using the Interquartile Range (IQR) method.
- Convert categorical features into numerical values.
- Standardize numerical features.
- Save the processed dataset and visualizations.

## 3. Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Visual Studio Code

## 4. Workflow
1. Load the Credit Score dataset.
2. Inspect the dataset and check missing values.
3. Remove duplicate rows.
4. Fill missing numerical values with medians and categorical values with modes.
5. Visualize Annual Income outliers using boxplots.
6. Apply the IQR method to remove detected outlier rows.
7. Separate the `Credit_Score` target labels and remove identifier or high-cardinality columns.
8. Encode categorical features using one-hot encoding.
9. Standardize numerical features using `StandardScaler`.
10. Save the processed data and visualizations.

## 5. Results
- Original dataset: 100,000 rows and 28 columns.
- Final feature dataset: 98,000 rows and 41 columns.
- Missing values remaining after preprocessing: 0.
- Outlier visualization: before and after removal.
- Target labels saved separately from the feature dataset.

The final row count reflects the outlier-removal step in this script. The IQR method can remove valid observations, so its effect should be evaluated before using the data for real-world modelling.

## 6. Output Files
- `cleaned_credit_score.csv` — encoded and standardized feature data.
- `credit_score_labels.csv` — original target labels.
- `outliers_before.png` — boxplot before outlier removal.
- `outliers_after.png` — boxplot after outlier removal.
- `missing_values_heatmap.png` — missing-value visualization.
- `screenshots/` — screenshots documenting the workflow and results.

## 7. How to Run
1. Install Python.
2. Open the project folder in VS Code.
3. Create and activate a virtual environment.
4. Install dependencies:

   `pip install pandas numpy matplotlib seaborn scikit-learn`

5. Place the input CSV in the project folder and ensure its filename matches the one used in `datacleaning.py`.
6. Run:

   `python datacleaning.py`

## 8. Notes
The input file in this project is a Credit Score dataset, not the Titanic dataset. The input filename should reflect its actual contents.

Before publishing, verify that the dataset can be shared publicly and does not expose personal or sensitive identifiers. If its redistribution rights are unclear, publish the code and dataset source information instead of the raw data.

## 9. Conclusion
This project demonstrates a basic data preprocessing workflow and generates a cleaned feature dataset, separate target labels, and visualizations that can support further data analysis and machine-learning experiments.
