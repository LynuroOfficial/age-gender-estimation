import os
import sys

# On Windows CPUs, TensorFlow's oneDNN convolution kernels can be orders of
# magnitude slower than the default ones (measured: ~2 s vs ~4 ms per conv layer).
# Must be set before TensorFlow is imported; an explicit user setting wins.
if sys.platform == "win32":
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
