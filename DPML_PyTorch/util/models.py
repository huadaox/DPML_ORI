import torch
import torch.nn as nn
import numpy as np
from itertools import chain
from sklearn.cluster import KMeans
import torch.autograd as autograd

def xavier_init_tensor(fan_in, fan_out, constant=1):
    """Create a tensor with Xavier initialization for PyTorch nn.Linear weights."""
    low = -constant * np.sqrt(6.0 / (fan_in + fan_out))
    high = constant * np.sqrt(6.0 / (fan_in + fan_out))
    return torch.tensor(np.random.uniform(low=low, high=high, size=(fan_out, fan_in)), dtype=torch.float32)

def _init_weights(module):
    if isinstance(module, nn.Linear):
        module.weight.data = xavier_init_tensor(module.in_features, module.out_features)
        if module.bias is not None:
            module.bias.data.fill_(0.0)

class Encoder(nn.Module):
    """Generator Network"""
    def __init__(self, lsd_dim, layer_sizes):
        super(Encoder, self).__init__()
        layers = []
        in_dim = lsd_dim
        for i, out_dim in enumerate(layer_sizes):
            layers.append(nn.Linear(in_dim, out_dim))
            if i < len(layer_sizes) - 1:
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(0.1))
            in_dim = out_dim
        self.model = nn.Sequential(*layers)
        self.apply(_init_weights)

    def forward(self, x):
        return self.model(x)

class Discriminator(nn.Module):
    def __init__(self, input_dim, layer_sizes):
        super(Discriminator, self).__init__()
        layers = []
        in_dim = input_dim
        for i, out_dim in enumerate(layer_sizes):
            layers.append(nn.Linear(in_dim, out_dim))
            if i < len(layer_sizes) - 1:
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(0.1))
            in_dim = out_dim
        self.model = nn.Sequential(*layers)
        self.apply(_init_weights)

    def forward(self, x):
        return self.model(x)

class CPMNets(nn.Module):
    def __init__(self, view_num, trainLen, layer_size, layer_size_d, lsd_dim=128, lamb=1, lamb_gen=1.0, lamb_rec=10.0, lamb_gp=10.0, lamb_proto=0.5, num_clusters=3, device='cpu'):
        super(CPMNets, self).__init__()
        self.view_num = view_num
        self.lsd_dim = lsd_dim
        self.lamb = lamb
        self.lamb_gen = lamb_gen
        self.lamb_rec = lamb_rec
        self.lamb_gp = lamb_gp
        self.lamb_proto = lamb_proto
        self.num_clusters = num_clusters
        self.device = device

        self.h_train = nn.Parameter(xavier_init_tensor(lsd_dim, trainLen))

        self.encoders = nn.ModuleList([Encoder(lsd_dim, ls) for ls in layer_size])
        self.discriminators = nn.ModuleList([Discriminator(layer_size[i][-1], layer_size_d[i]) for i in range(view_num)])
        
        self.to(device)

    def _gradient_penalty(self, discriminator, real_data, fake_data):
        batch_size = real_data.size(0)
        alpha = torch.rand(batch_size, 1).to(self.device)
        alpha = alpha.expand_as(real_data)

        interpolated = alpha * real_data.data + (1 - alpha) * fake_data.data
        interpolated.requires_grad_(True)

        prob_interpolated = discriminator(interpolated)
        
        gradients = autograd.grad(outputs=prob_interpolated, inputs=interpolated,
                               grad_outputs=torch.ones(prob_interpolated.size()).to(self.device),
                               create_graph=True, retain_graph=True)[0].view(batch_size, -1)
        
        gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
        return gradient_penalty

    def train_model(self, data, sn, sn_reverse, epoch, learning_rate=[0.0001, 0.0001, 0.0001], step=[5, 1, 1], prototype_update_freq=10):
        self.train()
        data_torch = {v: torch.tensor(d, dtype=torch.float32).to(self.device) for v, d in data.items()}
        sn_torch = {v: torch.tensor(s, dtype=torch.float32).view(-1, 1).to(self.device) for v, s in sn.items()}

        optimizer_d = torch.optim.Adam(chain(*[d.parameters() for d in self.discriminators]), lr=learning_rate[2], betas=(0.5, 0.9))
        optimizer_g = torch.optim.Adam(self.encoders.parameters(), lr=learning_rate[0], betas=(0.5, 0.9))
        optimizer_h = torch.optim.Adam([self.h_train], lr=learning_rate[1], betas=(0.5, 0.9))

        # Initialize prototypes
        kmeans = KMeans(n_clusters=self.num_clusters, random_state=0, n_init=10)
        cluster_assignments = kmeans.fit_predict(self.h_train.detach().cpu().numpy())
        prototypes = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32).to(self.device)

        for iter_epoch in range(epoch):
            # --- Train Discriminators (Critic) ---
            for _ in range(step[0]):
                optimizer_d.zero_grad()
                d_loss_total = 0
                for v_num in range(self.view_num):
                    real_data = data_torch[str(v_num)]
                    with torch.no_grad():
                        fake_data = self.encoders[v_num](self.h_train)

                    real_score = self.discriminators[v_num](real_data)
                    fake_score = self.discriminators[v_num](fake_data)
                    
                    gradient_penalty = self._gradient_penalty(self.discriminators[v_num], real_data, fake_data)
                    
                    d_loss = fake_score.mean() - real_score.mean() + self.lamb_gp * gradient_penalty
                    d_loss_total += d_loss
                
                d_loss_total.backward()
                optimizer_d.step()

            # --- Train Generators (Encoders) ---
            optimizer_g.zero_grad()
            reco_loss_total_g = 0
            gen_loss_total_g = 0
            for v_num in range(self.view_num):
                real_data = data_torch[str(v_num)]
                fake_data = self.encoders[v_num](self.h_train)
                
                reco_loss_g = (torch.pow(fake_data - real_data, 2) * sn_torch[str(v_num)]).sum()
                reco_loss_total_g += reco_loss_g

                fake_score_g = self.discriminators[v_num](fake_data)
                gen_loss_g = -fake_score_g.mean()
                gen_loss_total_g += gen_loss_g
            
            g_loss = self.lamb_rec * reco_loss_total_g + self.lamb_gen * gen_loss_total_g
            g_loss.backward()
            optimizer_g.step()

            # --- Train Latent Representation H ---
            optimizer_h.zero_grad()
            reco_loss_total_h = 0
            gen_loss_total_h = 0
            for v_num in range(self.view_num):
                real_data = data_torch[str(v_num)]
                fake_data = self.encoders[v_num](self.h_train)

                reco_loss_h = (torch.pow(fake_data - real_data, 2) * sn_torch[str(v_num)]).sum()
                reco_loss_total_h += reco_loss_h

                fake_score_h = self.discriminators[v_num](fake_data)
                gen_loss_h = -fake_score_h.mean()
                gen_loss_total_h += gen_loss_h

            # Prototype Loss
            assignments_tensor = torch.tensor(cluster_assignments, dtype=torch.long).to(self.device)
            assigned_prototypes = prototypes[assignments_tensor]
            proto_loss = torch.sum((self.h_train - assigned_prototypes) ** 2)

            all_loss_h = self.lamb_rec * reco_loss_total_h + self.lamb * gen_loss_total_h + self.lamb_proto * proto_loss
            all_loss_h.backward()
            optimizer_h.step()

            # --- Update Prototypes ---
            if (iter_epoch + 1) % prototype_update_freq == 0:
                cluster_assignments = kmeans.fit_predict(self.h_train.detach().cpu().numpy())
                prototypes = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32).to(self.device)

            # --- Logging ---
            with torch.no_grad():
                final_reco_loss = reco_loss_total_h.item()
                final_gen_loss = gen_loss_total_h.item()
                final_d_loss = d_loss_total.item()
                final_proto_loss = proto_loss.item()

            output = (f"Epoch: {iter_epoch + 1:04d} | "
                      f"D_loss: {final_d_loss:.4f} | "
                      f"G_loss: {final_gen_loss:.4f} | "
                      f"Reco_loss: {final_reco_loss:.4f} | "
                      f"Proto_loss: {final_proto_loss:.4f}")
            print(output)

    def get_h_train(self):
        return self.h_train.detach().cpu().numpy()

    def test(self):
        self.eval()
        with torch.no_grad():
            generation = {}
            for v_num in range(self.view_num):
                generation[str(v_num)] = self.encoders[v_num](self.h_train).cpu().numpy()
        return generation