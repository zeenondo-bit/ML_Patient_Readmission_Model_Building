# ML: Patient Readmission Model Building

A machine learning project to predict whether a patient will be readmitted to hospital within 30 days of discharge, so hospitals can target follow-up care. Built in Python on Databricks as part of my BrightLearn training.

## Data
3,000 hospital admissions with 8 predictors: age, gender, admission type, length of stay, number of diagnoses, blood pressure, blood sugar and previous admissions. 28.9% of patients were readmitted.

## Approach
1. Checked the data for missing values, duplicates and out-of-range readings (none found)
2. Encoded categories and split the data 80/20 before any modelling, keeping the test set untouched
3. Tested which features relate to readmission
4. Compared logistic regression, random forest and decision tree models using 5-fold cross-validation
5. Evaluated the chosen model on the 600 unseen test patients

## Results
No single feature separated readmitted patients from the rest, and every model scored close to chance. The tuned decision tree was chosen because it is easy to explain, but on unseen patients it reached a ROC-AUC of only 0.504. The method held up; the signal just isn't in these fields.

## Recommendation
Don't use this model to decide who gets follow-up care yet. Collect richer data (specific diagnoses, comorbidities, recent ED visits, discharge destination), get more readmission cases, and check fairness across patient groups first.

## Tools
Python (pandas, scikit-learn) on Databricks, Miro and Canva for planning, and PowerPoint for the presentation.

## Author
**Zanele Nondo**, CIMA-qualified Senior Financial Analyst (FP&A) and Data Analyst
