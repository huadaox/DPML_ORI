import torch
import numpy as np
import scipy.io as sio
import os
import warnings

from util.data_loader import read_data, get_sn, get_sn_reverse
from util.models import CPMNets, _init_weights

warnings.filterwarnings("ignore")

def run_pytorch_test():
    # Set seeds for reproducibility
    np.random.seed(42)
    torch.manual_seed(42)
    
    # Use CPU for consistency
    device = torch.device("cpu")
    print("--- Running PyTorch Test ---")

    # Fixed Hyperparameters for testing
    lsd_dim = 10
    epochs_train = 2
    lamb = 1
    lamb_gen = 1
    netdim = 128
    missing_rate = 0.0
    lr = 0.01

    # Read data
    trainData, view_num = read_data('./data/ADNI_3classes.mat', 1, 0)
    outdim_size = [trainData.data[str(i)].shape[1] for i in range(view_num)]
    
    # Set layer sizes
    layer_size = [[netdim, outdim_size[i]] for i in range(view_num)]
    layer_size_d = [[netdim, outdim_size[i]] for i in range(view_num)]
    
    # Learning rate
    learning_rate = [lr, lr, lr]

    # Load Sn matrix
    data_sn = sio.loadmat('./data/ADNI_sn.mat')
    Sn = data_sn['Sn']
    Sn_train = Sn[np.arange(trainData.num_examples)]
    Sn_train_reverse = get_sn_reverse(Sn_train)

    # Prepare data for the model
    sn_dict = {str(i): Sn_train[:, i] for i in range(view_num)}
    sn_reverse_dict = {str(i): Sn_train_reverse[:, i] for i in range(view_num)}

    # Model building
    model = CPMNets(view_num, trainData.num_examples,
                    layer_size,
                    layer_size_d,
                    lsd_dim=lsd_dim,
                    lamb=lamb,
                    lamb_gen=lamb_gen,
                    device=device)
    
    # Set seed for model initialization
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    model.apply(_init_weights)

    # Train Model
    model.train_model(trainData.data, sn_dict, sn_reverse_dict,
                      epochs_train, learning_rate=learning_rate, step=[10, 10, 10])
    
    # Get results
    H_train = model.get_h_train()
    generation = model.test()
    
    # Save results
    np.savez('pytorch_results.npz', H_train=H_train, **generation)
    print("PyTorch results saved to pytorch_results.npz")
    print("--------------------------")



if __name__ == "__main__":
    run_pytorch_test()
