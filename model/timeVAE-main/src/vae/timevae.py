import os
import math
import joblib
import torch
from torch import nn

from vae.vae_base import BaseVariationalAutoencoder, Sampling


def _conv1d_same_output_len(length, stride):
    return int(math.ceil(length / stride))


class TrendLayer(nn.Module):
    def __init__(self, feat_dim, latent_dim, trend_poly, seq_len):
        super().__init__()
        self.feat_dim = feat_dim
        self.trend_poly = trend_poly
        self.seq_len = seq_len
        self.trend_dense1 = nn.Linear(latent_dim, self.feat_dim * self.trend_poly)
        self.trend_dense2 = nn.Linear(self.feat_dim * self.trend_poly, self.feat_dim * self.trend_poly)
        self.relu = nn.ReLU()

    def forward(self, z):
        trend_params = self.trend_dense1(z)
        trend_params = self.relu(trend_params)
        trend_params = self.trend_dense2(trend_params)
        trend_params = trend_params.view(z.size(0), self.feat_dim, self.trend_poly)

        lin_space = torch.linspace(0, float(self.seq_len - 1), self.seq_len, device=z.device) / self.seq_len
        poly_space = torch.stack(
            [lin_space ** float(p + 1) for p in range(self.trend_poly)], dim=0
        )

        trend_vals = torch.matmul(trend_params, poly_space)
        trend_vals = trend_vals.permute(0, 2, 1)
        return trend_vals


class SeasonalLayer(nn.Module):
    def __init__(self, feat_dim, latent_dim, seq_len, custom_seas):
        super().__init__()
        self.feat_dim = feat_dim
        self.seq_len = seq_len
        self.custom_seas = custom_seas
        self.dense_layers = nn.ModuleList(
            [
                nn.Linear(latent_dim, feat_dim * num_seasons)
                for num_seasons, _ in custom_seas
            ]
        )

    def _get_season_indexes_over_seq(self, num_seasons, len_per_season, device):
        season_indexes = torch.arange(num_seasons, device=device).unsqueeze(1)
        season_indexes = season_indexes.repeat(1, len_per_season).reshape(-1)
        repeats = self.seq_len // len_per_season + 1
        season_indexes = season_indexes.repeat(repeats)[: self.seq_len]
        return season_indexes

    def forward(self, z):
        N = z.size(0)
        all_seas_vals = []
        for i, (num_seasons, len_per_season) in enumerate(self.custom_seas):
            season_params = self.dense_layers[i](z)
            season_params = season_params.view(N, self.feat_dim, num_seasons)

            season_indexes_over_time = self._get_season_indexes_over_seq(
                num_seasons, len_per_season, z.device
            )
            index = season_indexes_over_time.view(1, 1, -1).repeat(N, self.feat_dim, 1)
            season_vals = torch.gather(season_params, dim=2, index=index)
            all_seas_vals.append(season_vals)

        all_seas_vals = torch.stack(all_seas_vals, dim=-1)
        all_seas_vals = torch.sum(all_seas_vals, dim=-1)
        all_seas_vals = all_seas_vals.permute(0, 2, 1)
        return all_seas_vals


class EncoderTimeVAE(nn.Module):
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


class DecoderResidual(nn.Module):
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


class TimeVAE(BaseVariationalAutoencoder):
    model_name = "TimeVAE"

    def __init__(
        self,
        hidden_layer_sizes,
        trend_poly=0,
        custom_seas=None,
        use_residual_conn=True,
        **kwargs,
    ):
        super().__init__(**kwargs)

        if hidden_layer_sizes is None:
            hidden_layer_sizes = [50, 100, 200]

        self.hidden_layer_sizes = hidden_layer_sizes
        self.trend_poly = trend_poly
        self.custom_seas = custom_seas
        self.use_residual_conn = use_residual_conn
        self.encoder = self._get_encoder()
        self.decoder = self._get_decoder()
        self.set_optimizer()

    def set_optimizer(self):
        self.optimizer = torch.optim.Adam(self.parameters())

    def _get_encoder(self):
        encoder = EncoderTimeVAE(
            seq_len=self.seq_len,
            feat_dim=self.feat_dim,
            hidden_layer_sizes=self.hidden_layer_sizes,
            latent_dim=self.latent_dim,
        ).to(self.device)
        self.encoder_last_dense_dim = encoder.encoder_last_dense_dim
        self.enc_out_len = int(self.encoder_last_dense_dim / self.hidden_layer_sizes[-1])
        return encoder

    def _get_decoder(self):
        return TimeVAEDecoder(
            seq_len=self.seq_len,
            feat_dim=self.feat_dim,
            latent_dim=self.latent_dim,
            hidden_layer_sizes=self.hidden_layer_sizes,
            trend_poly=self.trend_poly,
            custom_seas=self.custom_seas,
            use_residual_conn=self.use_residual_conn,
            enc_out_len=self.enc_out_len,
        ).to(self.device)

    def save(self, model_dir: str):
        os.makedirs(model_dir, exist_ok=True)
        super().save(model_dir)

        if self.custom_seas is not None:
            custom_seas_serializable = [
                (int(num_seasons), int(len_per_season))
                for num_seasons, len_per_season in self.custom_seas
            ]
        else:
            custom_seas_serializable = None

        dict_params = {
            "seq_len": self.seq_len,
            "feat_dim": self.feat_dim,
            "latent_dim": self.latent_dim,
            "reconstruction_wt": self.reconstruction_wt,
            "hidden_layer_sizes": list(self.hidden_layer_sizes),
            "trend_poly": self.trend_poly,
            "custom_seas": custom_seas_serializable,
            "use_residual_conn": self.use_residual_conn,
            "batch_size": self.batch_size,
        }
        params_file = os.path.join(model_dir, f"{self.model_name}_parameters.pkl")
        joblib.dump(dict_params, params_file)

    @classmethod
    def load(cls, model_dir: str) -> "TimeVAE":
        params_file = os.path.join(model_dir, f"{cls.model_name}_parameters.pkl")
        dict_params = joblib.load(params_file)
        vae_model = TimeVAE(**dict_params)
        vae_model.load_weights(model_dir)
        vae_model.set_optimizer()
        return vae_model


class TimeVAEDecoder(nn.Module):
    def __init__(
        self,
        seq_len,
        feat_dim,
        latent_dim,
        hidden_layer_sizes,
        trend_poly,
        custom_seas,
        use_residual_conn,
        enc_out_len,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.feat_dim = feat_dim
        self.latent_dim = latent_dim
        self.hidden_layer_sizes = hidden_layer_sizes
        self.trend_poly = trend_poly
        self.custom_seas = custom_seas
        self.use_residual_conn = use_residual_conn
        self.level_dense1 = nn.Linear(latent_dim, feat_dim)
        self.level_dense2 = nn.Linear(feat_dim, feat_dim)
        self.relu = nn.ReLU()

        self.trend_layer = (
            TrendLayer(feat_dim, latent_dim, trend_poly, seq_len)
            if trend_poly and trend_poly > 0
            else None
        )
        self.seasonal_layer = (
            SeasonalLayer(feat_dim, latent_dim, seq_len, custom_seas)
            if custom_seas is not None and len(custom_seas) > 0
            else None
        )
        self.residual_layer = (
            DecoderResidual(
                seq_len=seq_len,
                feat_dim=feat_dim,
                hidden_layer_sizes=hidden_layer_sizes,
                latent_dim=latent_dim,
                enc_out_len=enc_out_len,
            )
            if use_residual_conn
            else None
        )

    def level_model(self, z):
        level_params = self.relu(self.level_dense1(z))
        level_params = self.level_dense2(level_params)
        level_params = level_params.view(z.size(0), 1, self.feat_dim)
        return level_params.repeat(1, self.seq_len, 1)

    def forward(self, z):
        outputs = self.level_model(z)

        if self.trend_layer is not None:
            outputs = outputs + self.trend_layer(z)

        if self.seasonal_layer is not None:
            outputs = outputs + self.seasonal_layer(z)

        if self.residual_layer is not None:
            outputs = outputs + self.residual_layer(z)

        if outputs is None:
            raise ValueError(
                "Error: No decoder model to use. "
                "You must use one or more of:"
                "trend, generic seasonality(ies), custom seasonality(ies), "
                "and/or residual connection. "
            )

        return outputs
