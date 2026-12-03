# Data

- `heloc.arff`: HELOC Credit-Line Risk dataset, [OpenML 45023](https://www.openml.org/d/45023). Committed to the repository. The first notebook cell checks its MD5 (`c77d0c9ea34bcba6574629b99355a125`) and recreates it from an embedded copy if it is missing (for example when the notebook is opened in Colab by itself).
- `split_indices.csv`: the frozen train / validation / test assignment (row index of the cleaned data → split). Created once in Stage 1 and reused by every model. Its SHA-256 is checked in notebook section 2.6. Do not regenerate it.
