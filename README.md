# Practical session 5 — Feature selection

Runnable solution for the Breast Cancer Wisconsin feature-selection practical.

## Run

```bash
python -m pip install -r requirements.txt
python feature_selection_solution/solution.py
```

The script writes plots, CSV tables, and a concise generated report to `outputs/`. It uses the fixed 70/30 stratified split from the assignment and reserves the test set for the final Part D comparison. Wrapper searches in Part D are computationally expensive; the script runs all requested searches and prints progress.

## Code layout

- `solution.py` coordinates the assignment sections and writes the final outputs.
- `common.py` contains shared settings, pipeline construction, and plot saving.
- `filters.py` implements the correlation filter and SelectKBest CV helper.
- `wrappers.py` implements the manual forward and backward searches.
- `outputs/` contains generated CSV tables, plots, and discussion.

## Notes

Selection, scaling, and model fitting are kept inside cross-validation pipelines wherever a CV estimate is reported. The manually implemented greedy wrappers use the same fixed stratified folds for every candidate comparison. Exact tie outcomes can depend on scikit-learn versions.
