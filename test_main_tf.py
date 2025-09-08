import numpy as np
import scipy.io as sio
from util.util_adni import read_data
from util.get_sn import get_sn_reverse
from util.model import CPMNets
import tensorflow as tf
import os
import warnings

warnings.filterwarnings("ignore")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # Run on CPU for consistency

def run_tf_test():
    # Set seeds for reproducibility
    np.random.seed(42)
    tf.set_random_seed(42)

    # Fixed Hyperparameters for testing
    lsd_dim = 10
    epochs_train = 2
    lamb = 1
    lamb_gen = 1
    netdim = 128
    missing_rate = 0.0

    print("--- Running TensorFlow Test ---")

    # Read data
    trainData, view_num = read_data('./data/ADNI_3classes.mat', 1, 0)
    outdim_size = [trainData.data[str(i)].shape[1] for i in range(view_num)]

    # Set layer size
    layer_size = [[netdim, outdim_size[i]] for i in range(view_num)]
    layer_size_d = [[netdim, outdim_size[i]] for i in range(view_num)]
    
    # Set parameter
    epoch = [epochs_train, 300] # Only train epochs are used
    learning_rate = [0.01, 0.01, 0.01]

    # Load Sn matrix
    data = sio.loadmat('./data/ADNI_sn.mat')
    Sn = data['Sn']
    Sn_train = Sn[np.arange(trainData.num_examples)]
    Sn_train_reverse = get_sn_reverse(Sn_train)

    # Model building
    tf.reset_default_graph()
    model = CPMNets(view_num, trainData.num_examples, 0,
                    layer_size,
                    layer_size_d,
                    lsd_dim=lsd_dim,
                    learning_rate=learning_rate,
                    lamb=lamb,
                    lamb_gen=lamb_gen)

    # Train model
    model.train(trainData.data, Sn_train, Sn_train_reverse,
                trainData.labels.reshape(trainData.num_examples), epoch[0], step=[10, 10, 10])
    
    # Get results
    H_train = model.get_h_train()
    generation = model.test()
    
    # Save results
    np.savez('tf_results.npz', H_train=H_train, generation=generation)
    print("TensorFlow results saved to tf_results.npz")
    print("-----------------------------")

if __name__ == "__main__":
    run_tf_test()
