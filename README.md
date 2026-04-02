This project analyses overnight sleep data of 5 individuals to detect breathing irregularities using the given signals.

#signals used:
nasal airflow (32hz)
thoracic movement (32hz)
spo2 (4hz)

#preprocessed the data using a band pass filter

- Accuracy: 90.84%
- Precision: 83.45%
- Recall: 90.84%

- Evaluated using Leave-One-Subject-Out Cross Validation (LOSO) to ensure generalisation across unseen subjects

- Observed class imbalance in the dataset, leading to dominant-class predictions in certain cases
- Model demonstrates strong overall performance while highlighting challenges in imbalanced biomedical data classification
