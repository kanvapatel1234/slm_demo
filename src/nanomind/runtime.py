import logging

import tensorflow as tf


def configure(seed=42):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    logging.info("TensorFlow %s, Keras %s, devices %s", tf.__version__,
                 tf.keras.__version__, tf.config.list_physical_devices())
