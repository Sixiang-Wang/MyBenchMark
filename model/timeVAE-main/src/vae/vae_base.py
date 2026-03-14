import os
from abc import ABC, abstractmethod
import numpy as np
import joblib
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class Sampling(nn.Module):
    """Uses (z_mean, z_log_var) to sample z, the vector encoding a digit."""

    def forward(self, z_mean, z_log_var):
        epsilon = torch.randn_like(z_mean)
        return z_mean + torch.exp(0.5 * z_log_var) * epsilon


class BaseVariationalAutoencoder(nn.Module, ABC):
    model_name = None

    def __init__(
        self,
        seq_len,
        feat_dim,
        latent_dim,
        reconstruction_wt=3.0,
        batch_size=16,
        **kwargs,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.feat_dim = feat_dim
        self.latent_dim = latent_dim
        self.reconstruction_wt = reconstruction_wt
        self.batch_size = batch_size
        self.encoder = None
        self.decoder = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

    def fit_on_data(self, train_data, max_epochs=1000, verbose=0):
        if self.optimizer is None:
            raise ValueError("Optimizer not set. Call set_optimizer().")

        dataset = TensorDataset(torch.tensor(train_data, dtype=torch.float32))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        best_loss = float("inf")
        patience = 50
        min_delta = 1e-2
        wait = 0
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, factor=0.5, patience=30, mode="min"
        )

        for epoch in range(max_epochs):
            self.train()
            epoch_loss = 0.0
            batch_count = 0
            for (batch,) in loader:
                batch = batch.to(self.device)
                total_loss, _, _ = self._train_step(batch)
                epoch_loss += total_loss.item()
                batch_count += 1

            if batch_count > 0:
                epoch_loss = epoch_loss / batch_count

            scheduler.step(epoch_loss)

            if verbose:
                print(f"Epoch {epoch + 1}/{max_epochs} - loss: {epoch_loss:.4f}")

            if epoch_loss + min_delta < best_loss:
                best_loss = epoch_loss
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

    def forward(self, X):
        z_mean, _, _ = self.encoder(X)
        x_decoded = self.decoder(z_mean)
        return x_decoded

    def predict(self, X, **kwargs):
        self.eval()
        with torch.no_grad():
            X_tensor = torch.tensor(X, dtype=torch.float32, device=self.device)
            preds = self.forward(X_tensor)
        return preds.cpu().numpy()

    def get_num_trainable_variables(self):
        trainable_params = int(
            np.sum([p.numel() for p in self.parameters() if p.requires_grad])
        )
        non_trainable_params = int(
            np.sum([p.numel() for p in self.parameters() if not p.requires_grad])
        )
        total_params = trainable_params + non_trainable_params
        return trainable_params, non_trainable_params, total_params

    def get_prior_samples(self, num_samples):
        Z = torch.randn(num_samples, self.latent_dim, device=self.device)
        self.eval()
        with torch.no_grad():
            samples = self.decoder(Z)
        return samples.cpu().numpy()

    def get_prior_samples_given_Z(self, Z):
        Z_tensor = torch.tensor(Z, dtype=torch.float32, device=self.device)
        self.eval()
        with torch.no_grad():
            samples = self.decoder(Z_tensor)
        return samples.cpu().numpy()

    @abstractmethod
    def _get_encoder(self, **kwargs):
        raise NotImplementedError

    @abstractmethod
    def _get_decoder(self, **kwargs):
        raise NotImplementedError

    def summary(self):
        print(self)

    def _get_reconstruction_loss(self, X, X_recons):
        def get_reconst_loss_by_axis(X_in, X_c, axis):
            x_r = torch.mean(X_in, dim=axis)
            x_c_r = torch.mean(X_c, dim=axis)
            err = (x_r - x_c_r) ** 2
            loss = torch.sum(err)
            return loss

        err = (X - X_recons) ** 2
        reconst_loss = torch.sum(err)
        reconst_loss += get_reconst_loss_by_axis(X, X_recons, axis=2)
        return reconst_loss

    def _train_step(self, X):
        self.optimizer.zero_grad()
        z_mean, z_log_var, z = self.encoder(X)
        reconstruction = self.decoder(z)
        reconstruction_loss = self._get_reconstruction_loss(X, reconstruction)
        kl_loss = -0.5 * (1 + z_log_var - z_mean**2 - torch.exp(z_log_var))
        kl_loss = torch.sum(torch.sum(kl_loss, dim=1))
        total_loss = self.reconstruction_wt * reconstruction_loss + kl_loss
        total_loss.backward()
        self.optimizer.step()
        return total_loss, reconstruction_loss, kl_loss

    def save_weights(self, model_dir):
        if self.model_name is None:
            raise ValueError("Model name not set.")
        os.makedirs(model_dir, exist_ok=True)
        weights_path = os.path.join(model_dir, f"{self.model_name}_state.pt")
        torch.save(self.state_dict(), weights_path)

    def load_weights(self, model_dir):
        weights_path = os.path.join(model_dir, f"{self.model_name}_state.pt")
        state = torch.load(weights_path, map_location=self.device)
        self.load_state_dict(state)

    def save(self, model_dir):
        os.makedirs(model_dir, exist_ok=True)
        self.save_weights(model_dir)
        dict_params = {
            "seq_len": self.seq_len,
            "feat_dim": self.feat_dim,
            "latent_dim": self.latent_dim,
            "reconstruction_wt": self.reconstruction_wt,
            "hidden_layer_sizes": list(self.hidden_layer_sizes),
            "batch_size": self.batch_size,
        }
        params_file = os.path.join(model_dir, f"{self.model_name}_parameters.pkl")
        joblib.dump(dict_params, params_file)


#####################################################################################################
#####################################################################################################


if __name__ == "__main__":
    pass
