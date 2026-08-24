"""
data_loader
~~~~~~~~~~~
A library to load the MNIST image data.
"""

### Libraries 
# Standard library
import gzip
import pickle

# Third-party libraries
import numpy as np

def load_data(expanded) -> tuple[tuple, tuple, tuple]:
    """Return the MNIST data as tuple containing the Training data, the Validation Data, and The Test Data."""
    if expanded:
        f = gzip.open('./data/mnist_expanded.pkl.gz','rb')
    else:
        f = gzip.open('./data/mnist.pkl.gz','rb')
    training_data, validation_data, test_data = pickle.load(f,encoding='latin1')
    f.close()
    return (training_data,validation_data,test_data)

def vectorized_result(j: np.intp) -> np.ndarray:
    """Return a 10-dimensional unit vector with a 1.0 in the jth position."""
    e = np.zeros((10,1))
    e[j] = 1.0
    return e

def load_data_wrapper(expanded = False) -> tuple[list[tuple],list[tuple],list[tuple]]:
    """Return the MNIST data as tuple containing the Training data, the Validation Data, and The Test Data.
    The format is more convenient for use in neural network training."""
    tr_d, va_d, ts_d = load_data(expanded)

    training_inputs = [np.reshape(x,(784,1)) for x in tr_d[0]]
    training_outputs = [vectorized_result(y) for y in tr_d[1]]
    training_data = list(zip(training_inputs,training_outputs))

    validation_inputs = [np.reshape(x,(784,1)) for x in va_d[0]]
    validation_data = list(zip(validation_inputs,va_d[1]))

    test_inputs = [np.reshape(x,(784,1)) for x in ts_d[0]]
    test_data = list(zip(test_inputs,ts_d[1]))

    return (training_data,validation_data,test_data)