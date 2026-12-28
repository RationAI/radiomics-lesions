"""Save the released TensorFlow checkpoints as npz, for qtim.py.

Needs tensorflow in a separate environment. Download links are in the Dockerfile of
https://github.com/QTIM-Lab/Brain-Mets-Seg.
python convert_qtim.py <folder with Model_0 ... Model_4> <output folder>
"""

import sys

import numpy as np
import tensorflow as tf


SUFFIX = "/.ATTRIBUTES/VARIABLE_VALUE"
for i in range(5):
    reader = tf.train.load_checkpoint(tf.train.latest_checkpoint(f"{sys.argv[1]}/Model_{i}"))
    names = [n for n in reader.get_variable_to_shape_map()
             if n.startswith("model/") and n.endswith(SUFFIX) and "OPTIMIZER" not in n]
    np.savez(f"{sys.argv[2]}/brain_mets_seg_{i}.npz",
             **{n.removesuffix(SUFFIX): reader.get_tensor(n) for n in names})
