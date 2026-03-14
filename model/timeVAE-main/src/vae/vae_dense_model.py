import os
import joblib
import torch
from torch import nn

from vae.vae_base import BaseVariationalAutoencoder, Sampling


class EncoderDense(nn.Module):
    def __init__(self, seq_len, feat_dim, hidden_layer_sizes, latent_dim):
        super().__init__()
        layers = []
        input_dim = seq_len * feat_dim
        for i, h in enumerate(hidden_layer_sizes):
            layers.append(nn.Linear(input_dim, h))
            layers.append(nn.ReLU())
            input_dim = h
        self.mlp = nn.Sequential(*layers)
        self.z_mean = nn.Linear(input_dim, latent_dim)
        self.z_log_var = nn.Linear(input_dim, latent_dim)
        self.sampling = Sampling()

    def forward(self, x):
        x = x.view(x.size(0), -1)
        h = self.mlp(x)
        z_mean = self.z_mean(h)
        z_log_var = self.z_log_var(h)
        z = self.sampling(z_mean, z_log_var)
        return z_mean, z_log_var, z


class DecoderDense(nn.Module):
    def __init__(self, seq_len, feat_dim, hidden_layer_sizes, latent_dim):
        super().__init__()
        layers = []
        input_dim = latent_dim
        for i, h in enumerate(reversed(hidden_layer_sizes)):
            layers.append(nn.Linear(input_dim, h))
            layers.append(nn.ReLU())
            input_dim = h
        layers.append(nn.Linear(input_dim, seq_len * feat_dim))
        self.mlp = nn.Sequential(*layers)
        self.seq_len = seq_len
        self.feat_dim = feat_dim

    def forward(self, z):
        x = self.mlp(z)
        x = x.view(z.size(0), self.seq_len, self.feat_dim)
        return x


class VariationalAutoencoderDense(BaseVariationalAutoencoder):
    model_name = "VAE_Dense"

    def __init__(self, hidden_layer_sizes, **kwargs):
        super().__init__(**kwargs)

        if hidden_layer_sizes is None:
            hidden_layer_sizes = [50, 100, 200]

        self.hidden_layer_sizes = hidden_layer_sizes

        self.encoder = self._get_encoder()
        self.decoder = self._get_decoder()
        self.set_optimizer()

    def set_optimizer(self):
        self.optimizer = torch.optim.Adam(self.parameters())

    def _get_encoder(self):
        return EncoderDense(
            seq_len=self.seq_len,
            feat_dim=self.feat_dim,
            hidden_layer_sizes=self.hidden_layer_sizes,
            latent_dim=self.latent_dim,
        ).to(self.device)

    def _get_decoder(self):
        return DecoderDense(
            seq_len=self.seq_len,
            feat_dim=self.feat_dim,
            hidden_layer_sizes=self.hidden_layer_sizes,
            latent_dim=self.latent_dim,
        ).to(self.device)

    @classmethod
    def load(cls, model_dir: str) -> "VariationalAutoencoderDense":
        params_file = os.path.join(model_dir, f"{cls.model_name}_parameters.pkl")
        dict_params = joblib.load(params_file)
        vae_model = VariationalAutoencoderDense(**dict_params)
        vae_model.load_weights(model_dir)
        vae_model.set_optimizer()
        return vae_model
