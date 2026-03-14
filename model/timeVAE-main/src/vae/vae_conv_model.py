import os
import math
import joblib
import torch
from torch import nn

from vae.vae_base import BaseVariationalAutoencoder, Sampling


def _conv1d_same_output_len(length, stride):
    return int(math.ceil(length / stride))


class EncoderConv(nn.Module):
    def __init__(self, seq_len, feat_dim, hidden_layer_sizes, latent_dim):
        super().__init__()
        layers = []
        in_channels = feat_dim
        length = seq_len
        for i, num_filters in enumerate(hidden_layer_sizes):
            layers.append(
                nn.Conv1d(
                    in_channels=in_channels,
                    out_channels=num_filters,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                )
            )
            layers.append(nn.ReLU())
            in_channels = num_filters
            length = _conv1d_same_output_len(length, stride=2)
        self.conv = nn.Sequential(*layers)
        self.flatten = nn.Flatten()
        self.encoder_last_dense_dim = in_channels * length
        self.z_mean = nn.Linear(self.encoder_last_dense_dim, latent_dim)
        self.z_log_var = nn.Linear(self.encoder_last_dense_dim, latent_dim)
        self.sampling = Sampling()

    def forward(self, x):
        x = x.transpose(1, 2)
        h = self.conv(x)
        h = self.flatten(h)
        z_mean = self.z_mean(h)
        z_log_var = self.z_log_var(h)
        z = self.sampling(z_mean, z_log_var)
        return z_mean, z_log_var, z


class DecoderConv(nn.Module):
    def __init__(self, seq_len, feat_dim, hidden_layer_sizes, latent_dim, enc_out_len):
        super().__init__()
        self.seq_len = seq_len
        self.feat_dim = feat_dim
        self.hidden_layer_sizes = hidden_layer_sizes
        self.enc_out_len = enc_out_len
        self.enc_out_channels = hidden_layer_sizes[-1]

        self.dense = nn.Sequential(
            nn.Linear(latent_dim, enc_out_len * self.enc_out_channels), nn.ReLU()
        )

        deconv_layers = []
        for i, num_filters in enumerate(reversed(hidden_layer_sizes[:-1])):
            deconv_layers.append(
                nn.ConvTranspose1d(
                    in_channels=self.enc_out_channels,
                    out_channels=num_filters,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    output_padding=1,
                )
            )
            deconv_layers.append(nn.ReLU())
            self.enc_out_channels = num_filters

        deconv_layers.append(
            nn.ConvTranspose1d(
                in_channels=self.enc_out_channels,
                out_channels=feat_dim,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1,
            )
        )
        deconv_layers.append(nn.ReLU())
        self.deconv = nn.Sequential(*deconv_layers)

        self.flatten = nn.Flatten()
        dec_out_len = enc_out_len * (2 ** len(hidden_layer_sizes))
        self.final_dense = nn.Linear(dec_out_len * feat_dim, seq_len * feat_dim)

    def forward(self, z):
        x = self.dense(z)
        x = x.view(z.size(0), self.hidden_layer_sizes[-1], self.enc_out_len)
        x = self.deconv(x)
        x = self.flatten(x)
        x = self.final_dense(x)
        x = x.view(z.size(0), self.seq_len, self.feat_dim)
        return x


class VariationalAutoencoderConv(BaseVariationalAutoencoder):
    model_name = "VAE_Conv"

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
        encoder = EncoderConv(
            seq_len=self.seq_len,
            feat_dim=self.feat_dim,
            hidden_layer_sizes=self.hidden_layer_sizes,
            latent_dim=self.latent_dim,
        ).to(self.device)
        self.encoder_last_dense_dim = encoder.encoder_last_dense_dim
        self.enc_out_len = int(self.encoder_last_dense_dim / self.hidden_layer_sizes[-1])
        return encoder

    def _get_decoder(self):
        return DecoderConv(
            seq_len=self.seq_len,
            feat_dim=self.feat_dim,
            hidden_layer_sizes=self.hidden_layer_sizes,
            latent_dim=self.latent_dim,
            enc_out_len=self.enc_out_len,
        ).to(self.device)

    @classmethod
    def load(cls, model_dir) -> "VariationalAutoencoderConv":
        params_file = os.path.join(model_dir, f"{cls.model_name}_parameters.pkl")
        dict_params = joblib.load(params_file)
        vae_model = VariationalAutoencoderConv(**dict_params)
        vae_model.load_weights(model_dir)
        vae_model.set_optimizer()
        return vae_model
