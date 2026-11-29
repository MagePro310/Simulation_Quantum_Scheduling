"""Learned components of the paper algorithms (models, encodings, checkpoints).

torch and torch_geometric are imported only inside these modules, so algorithms that
don't use a learned model never pay their import time.
"""
