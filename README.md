# Iris Flower Classification

Machine learning project that classifies iris flowers (setosa, versicolor, virginica) from sepal and petal measurements using scikit-learn.

## What it does
- Loads the Iris dataset (150 samples, 4 features, 3 balanced classes, no missing values)
- Explores the data with a pair plot
- Splits data 80/20 (stratified) into train/test sets
- Trains and compares Logistic Regression, KNN (k=5) and Random Forest
- Evaluates with 5-fold cross-validation, test accuracy, a classification report and a confusion matrix

## Results

| Model | CV accuracy (train) | Test accuracy |
|---|---|---|
| Logistic Regression | 0.9583 | 0.9333 |
| KNN (k=5) | 0.9667 | 0.9333 |
| Random Forest | 0.9500 | 0.9000 |

Setosa is separated perfectly; the few errors are between versicolor and virginica, whose measurements overlap. With only 30 test samples, one misclassified flower shifts accuracy by about 3.3 points, so differences between models here are small.

![Confusion matrix](confusion_matrix.png)
![Pair plot](pairplot.png)
![Feature importance](feature_importance.png)

## Run it
```bash
pip install -r requirements.txt
python iris_classification.py
```

## Key concepts
- **Classification**: predicting a discrete label (species) from input features
- **Train/test split**: evaluating on data the model has not seen
- **Cross-validation**: a more stable estimate of performance than one split
- **Confusion matrix / precision / recall**: where the model makes mistakes, beyond plain accuracy
