# MSCS 634 Lab 2

## KNN and Radius Neighbors Classification Using the Wine Dataset

**Student:** Saba Fatima  
**Course:** Advanced Big Data and Data Mining (MSCS-634-B01)

## Purpose

This lab compares K-Nearest Neighbors and Radius Neighbors classifiers using the Wine Dataset from `sklearn`. It evaluates how different `k` and radius values affect test accuracy.

## Dataset

The Wine Dataset contains 178 samples, 13 numerical features, and 3 target classes. The data was split into 80% training and 20% testing sets using stratification and `random_state=42`.

## KNN Results

| k | Accuracy |
|---:|---:|
| 1 | 0.7778 |
| 5 | 0.8056 |
| 11 | 0.8056 |
| 15 | 0.8056 |
| 21 | 0.8056 |

## Radius Neighbors Results

| Radius | Accuracy |
|---:|---:|
| 350 | 0.7222 |
| 400 | 0.6944 |
| 450 | 0.6944 |
| 500 | 0.6944 |
| 550 | 0.6667 |
| 600 | 0.6667 |

## Key Insights

The best KNN configuration was `k=5` with an accuracy of `0.8056`. The best Radius Neighbors configuration was `radius=350` with an accuracy of `0.7222`.

KNN is easier to control because it always uses a fixed number of neighbors. RNN can adapt to local data density, but its performance depends heavily on choosing an appropriate radius.

## Challenges and Decisions

The Wine Dataset features are measured on different numerical scales. The assignment's large radius values suggest that the original unscaled data should be used. The split was stratified to preserve class proportions. The RNN classifier uses `outlier_label="most_frequent"` to avoid errors when no training sample is found inside the selected radius.

## Files

- `MSCS_634_Lab_2.ipynb`
- `README.md`
- `requirements.txt`

## Run the Notebook

```bash
pip install -r requirements.txt
jupyter notebook MSCS_634_Lab_2.ipynb
```
