import torch
import numpy as np
import scipy.io as sio
import argparse
import os
import warnings

from util.data_loader import read_data, get_sn, get_sn_reverse
from util.models import CPMNets
from util.cluster_matric import cluster

warnings.filterwarnings("ignore")

def main(args):
    # Check for GPU
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu_id}")
        print(f"Using GPU: {args.gpu_id}")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    # --- Hyperparameters from the original script ---
    # These are hardcoded in the original main script inside the loops
    args.lsd_dim_list = [128]
    args.lamb_list = [1]
    args.missing_rate_list = [0]
    net_dim_list = [50]

    for rate in args.missing_rate_list:
        print(f"\n----- Missing Rate: {rate} ----- ")
        for dim in args.lsd_dim_list:
            print(f"----- Latent Dim: {dim} ----- ")
            for lam in args.lamb_list:
                print(f"----- Lambda: {lam} ----- ")
                for netdim in net_dim_list:
                    print(f"----- Net Dim: {netdim} ----- ")
                    # The original code runs the same experiment 20 times
                    for k in range(args.runs):
                        print(f"--- Run: {k+1}/{args.runs} ---")
                        
                        # Set seed for reproducibility for this run
                        np.random.seed(k)
                        torch.manual_seed(k)
                        if torch.cuda.is_available():
                            torch.cuda.manual_seed(k)

                        # Read data
                        trainData, view_num = read_data('./data/ADNI_3classes.mat', 1, 0)
                        outdim_size = [trainData.data[str(i)].shape[1] for i in range(view_num)]
                        
                        # Set layer sizes based on hyperparams
                        layer_size = [[netdim, outdim_size[i]] for i in range(view_num)]
                        layer_size_d = [[netdim, outdim_size[i]] for i in range(view_num)]
                        
                        # Set parameters
                        epoch = args.epochs_train
                        learning_rate = [args.lr, args.lr, args.lr]

                        # Load or generate Sn matrix
                        try:
                            data_sn = sio.loadmat('./data/ADNI_sn.mat')
                            Sn = data_sn['Sn']
                            print("Loaded Sn matrix from ./data/ADNI_sn.mat")
                        except FileNotFoundError:
                            print("ADNI_sn.mat not found, generating new Sn matrix.")
                            Sn = get_sn(view_num, trainData.num_examples, rate)

                        Sn_train = Sn[np.arange(trainData.num_examples)]
                        Sn_train_reverse = get_sn_reverse(Sn_train)

                        # Prepare data for the model
                        sn_dict = {str(i): Sn_train[:, i] for i in range(view_num)}
                        sn_reverse_dict = {str(i): Sn_train_reverse[:, i] for i in range(view_num)}

                        # Model building
                        model = CPMNets(view_num, trainData.num_examples,
                                        layer_size,
                                        layer_size_d,
                                        lsd_dim=dim,
                                        lamb=lam,
                                        lamb_gen=args.lamb_gen,
                                        lamb_rec=args.lamb_rec,
                                        lamb_gp=args.lamb_gp,
                                        lamb_proto=args.lamb_proto,
                                        num_clusters=args.num_clusters,
                                        device=device)

                        # Train Model
                        model.train_model(trainData.data, sn_dict, sn_reverse_dict,
                                          epoch, learning_rate=learning_rate, step=[5, 1, 1],
                                          prototype_update_freq=args.proto_update_freq)
                        
                        # --- Evaluation ---
                        H_train = model.get_h_train()

                        # Compute clustering performance
                        print("\n--- Evaluating Clustering Performance ---")
                        cluster(data='adni', missingrate=rate, method='our_pytorch', n_clusters=args.num_clusters, features=H_train,
                                labels=trainData.labels, count=10, rt=False)
                        print("-----------------------------------------")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs-train', type=int, default=300, metavar='N',
                        help='number of epochs to train [default: 300]')
    parser.add_argument('--lr', type=float, default=0.0003,
                        help='learning rate [default: 0.0003]')
    parser.add_argument('--runs', type=int, default=1,
                        help='number of times to run the experiment [default: 1]')
    parser.add_argument('--gpu-id', type=int, default=0,
                        help='ID of GPU to use [default: 0]')

    # --- New hyperparameters for improved model ---
    parser.add_argument('--lamb-gen', type=float, default=1.0,
                        help='Weight for adversarial loss (lambda_adv in improve.md) [default: 1.0]')
    parser.add_argument('--lamb-rec', type=float, default=10.0,
                        help='Weight for reconstruction loss (lambda_rec in improve.md) [default: 10.0]')
    parser.add_argument('--lamb-gp', type=float, default=10.0,
                        help='Weight for gradient penalty (lambda_gp in improve.md) [default: 10.0]')
    parser.add_argument('--lamb-proto', type=float, default=0.8,
                        help='Weight for prototype loss (lambda_proto in improve.md) [default: 0.8]')
    parser.add_argument('--num-clusters', type=int, default=3,
                        help='Number of clusters (K) for prototype loss [default: 3]')
    parser.add_argument('--proto-update-freq', type=int, default=10,
                        help='Frequency in epochs to update prototypes [default: 10]')


    # Arguments below are not used directly but kept for consistency with original script's interface
    parser.add_argument('--lsd-dim', type=int, default=50)
    parser.add_argument('--lamb', type=float, default=1)
    parser.add_argument('--missing-rate', type=float, default=0)

    args = parser.parse_args()
    main(args)
