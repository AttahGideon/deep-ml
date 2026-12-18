import numpy as np

def kernel_function(x1, x2):
    # Your code here
    a, b = np.array(x1), np.array(x2)
    return a @ b
    pass
