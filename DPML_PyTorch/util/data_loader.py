import scipy.io as sio
import numpy as np
import math
from numpy.random import randint
from sklearn.preprocessing import OneHotEncoder

class DataSet(object):
    def __init__(self, data, view_number, labels):
        self.data = dict()
        self._num_examples = data[0].shape[0]
        self._labels = labels
        for v_num in range(view_number):
            self.data[str(v_num)] = data[v_num]

    @property
    def labels(self):
        return self._labels

    @property
    def num_examples(self):
        return self._num_examples

def Normalize(data):
    m = np.mean(data)
    mx = np.max(data)
    mn = np.min(data)
    return (data - m) / (mx - mn)

def read_data(str_name, ratio, Normal=0):
    data = sio.loadmat(str_name)
    view_number = data['X'].shape[1]
    
    if min(data['gt'].flatten()) == 0:
        labels = data['gt'] + 1
    else:
        labels = data['gt']
    
    labels_flat = labels.flatten()
    classes = np.unique(labels_flat)
    
    X_train_views = [[] for _ in range(view_number)]
    labels_train_list = []

    for c_num in classes:
        c_indices = np.where(labels_flat == c_num)[0]
        train_len = math.floor(len(c_indices) * ratio)
        train_indices = c_indices[:train_len]
        
        labels_train_list.extend(labels_flat[train_indices])
        
        for v_num in range(view_number):
            # In the .mat file, data is stored as (features, samples)
            view_data = data['X'][0, v_num]
            # We slice the samples (columns) and then transpose to get (samples, features)
            train_view_data = view_data[:, train_indices].T
            X_train_views[v_num].append(train_view_data)

    X_train = []
    for v_num in range(view_number):
        # vstack the data from each class for the current view
        X_train.append(np.vstack(X_train_views[v_num]))

    if (Normal == 1):
        for v_num in range(view_number):
            X_train[v_num] = Normalize(X_train[v_num])
            
    traindata = DataSet(X_train, view_number, np.array(labels_train_list).reshape(-1, 1))

    return traindata, view_number

def get_sn(view_num, alldata_len, missing_rate):
    one_rate = 1 - missing_rate
    if one_rate <= (1 / view_num):
        enc = OneHotEncoder(categories='auto', sparse_output=False)
        view_preserve = enc.fit_transform(randint(0, view_num, size=(alldata_len, 1)))
        return view_preserve
    if one_rate == 1:
        return np.ones((alldata_len, view_num), dtype=int)
    
    error = 1
    while error >= 0.005:
        enc = OneHotEncoder(categories='auto', sparse_output=False)
        view_preserve = enc.fit_transform(randint(0, view_num, size=(alldata_len, 1)))
        
        one_num = view_num * alldata_len * one_rate - alldata_len
        if one_num <= 0:
             # Handle cases where one_rate is very low
             return view_preserve

        ratio = one_num / (view_num * alldata_len)
        matrix_iter = (randint(0, 100, size=(alldata_len, view_num)) < int(ratio * 100)).astype(int)
        
        # Ensure at least one view is present
        matrix = ((matrix_iter + view_preserve) > 0).astype(int)
        
        # Recalculate the ratio and error
        current_rate = np.sum(matrix) / (view_num * alldata_len)
        error = abs(one_rate - current_rate)
        
    return matrix

def get_sn_reverse(matrix):
    return np.where(matrix == 1, 0, 1)