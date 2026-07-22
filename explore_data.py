import scipy.io
import numpy as np
import matplotlib.pyplot as plt

data = scipy.io.loadmat('singleLetters.mat')

print("Keys in the dataset:")
for key in data.keys():
    if not key.startswith('_'):
        print(f" {key}")


