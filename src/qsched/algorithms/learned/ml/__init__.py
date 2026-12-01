"""Machine-learning code of the learned schedulers in `algorithms/learned/`.

Networks, gym environments, datasets, checkpoint loading and the training helpers used by
`experiments/train/`. torch and torch_geometric are imported only inside these modules, so
algorithms that don't use a learned model never pay their import time.
"""
