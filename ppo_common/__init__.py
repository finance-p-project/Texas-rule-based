"""Independent/shared PPO-Clip team policies for common engine 1.0.0."""
import os
# Set before importing NumPy. Each training process uses a single BLAS thread.
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
VERSION = "1.0.0"
