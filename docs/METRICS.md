# Metrics

Training writes:

- `reports/metrics.json`
- `reports/cv_results.json`
- `reports/confusion_matrix.png`
- `reports/cv_comparison.png`
- `reports/topic_terms.csv`

## Holdout metrics

- Accuracy
- Macro F1
- Weighted F1
- Balanced accuracy
- Multi-class log loss
- Top-3 accuracy
- Per-class precision, recall, F1 and support
- Confusion matrix

## Cross-validation metrics

Accuracy, macro F1 and balanced accuracy with means and standard deviations for
each candidate model.

## Reading the results

Macro F1 is the selection metric because all twenty topics matter equally.
Top-3 accuracy is useful for the interactive demo, where showing several
plausible topics is more helpful than one label.
