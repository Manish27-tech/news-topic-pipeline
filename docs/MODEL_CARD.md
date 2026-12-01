# Model Card

## Task

Twenty-class topic classification of English newsgroup messages.

## Candidates

- Logistic regression on TF-IDF features
- Complement Naive Bayes on TF-IDF features
- SGD classifier with log loss on TF-IDF features

## Selection

Stratified 3-fold cross-validation on the training sample. The model with the
highest mean macro F1 is refit on the full training sample and evaluated once on
the held-out test sample.

## Output

The winning class, a broad topic group, confidence, and ranked top-k class
probabilities.

## Limitations

- Trained on a sample of the original dataset by default.
- Sarcasm, mixed-topic posts and short messages are difficult.
- Probabilities are useful for ranking but not calibrated.
- The model should not be used to make consequential decisions about people.
