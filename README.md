# Factory Machine Fault Classification

Predictive maintenance project that uses historical machine measurements to classify equipment as normal or faulty. The notebook compares supervised classifiers, addresses class imbalance, and evaluates how reliably the models identify faults.

**Technologies:** Python, Jupyter Notebook, pandas, NumPy, scikit-learn, imbalanced-learn, SciPy, Matplotlib, Seaborn  
**Academic module:** AI and Machine Learning (Singapore Polytechnic)

## Approach

- Explore 20,000 machine observations, including temperature, rotational speed, torque, tool wear and product quality.
- Remove identifiers, encode categorical features and impute missing numerical values using K-nearest neighbours.
- Use a stratified 80/20 train-test split and SMOTE within training pipelines to address the minority fault class, which represents 3.4% of observations.
- Compare KNN, logistic regression, SVC, decision tree, random forest and gradient boosting using learning curves, ROC curves and class-level metrics.
- Tune a random forest with stratified cross-validation and evaluate a 0.45 fault-probability threshold.

## Results

The tuned random forest achieved the following results in the notebook's recorded 4,000-observation test-set report, including 136 faulty cases:

| Metric | Recorded value |
| --- | ---: |
| Accuracy | 0.99 |
| Fault-class precision | 0.87 |
| Fault-class recall | 0.97 |
| Fault-class F1-score | 0.92 |

High recall is important for detecting faults, while precision measures the frequency of false alarms. These results reflect the provided coursework dataset; the model has not been externally validated or deployed.

## Repository structure

- `factory-machine-fault-classification.ipynb` — analysis, modelling, tuning and evaluation.
- `datasets/factory_data.csv` — machine observations.
- `datasets/metadata.txt` — dataset field descriptions.

## Getting started

Clone the repository and run these commands from its root in a Python environment:

```bash
python -m pip install jupyter pandas numpy scikit-learn imbalanced-learn scipy matplotlib seaborn
python -m jupyter notebook factory-machine-fault-classification.ipynb
```

Run the notebook cells in order. The dataset is included; no external download is required. Hyperparameter tuning may take time depending on the hardware.
