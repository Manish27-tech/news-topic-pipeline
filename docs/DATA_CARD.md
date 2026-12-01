# Data Card

## Source

20 Newsgroups, distributed by scikit-learn and the UCI Machine Learning
Repository. The local project cache uses the `20news-bydate` layout.

## Size

- 11,314 training documents
- 7,532 test documents
- 20 topic classes
- Approximately 188,000 raw documents across the full distribution

## Features

Raw English newsgroup posts. The pipeline strips headers, footers, quoted
replies and common signature blocks before vectorizing.

## Sampling

By default, the pipeline uses a stratified 6,000-document training sample and a
2,000-document test sample. This keeps demonstrations and CI fast while
preserving all 20 classes. Use larger values to train a stronger model.

## Intended use

Educational topic classification, portfolio demonstration and API prototyping.
Not intended for moderation, surveillance or high-stakes decisions.

## Risks

Newsgroup posts reflect 1990s Usenet culture and contain outdated language,
strong opinions and sensitive subjects. Topic labels are broad and noisy.
