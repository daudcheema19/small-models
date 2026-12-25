import warnings

# scikit-learn renamed an argument we use; the result is the same.
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
