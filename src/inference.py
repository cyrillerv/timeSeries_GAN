import torch
import numpy as np
import random

class TimeGANPredictor:
    def __init__(self, generator, embedder, recovery, scaler, conf):
        self.generator = generator
        self.embedder = embedder
        self.recovery = recovery
        self.scaler = scaler
        self.conf = conf
        self.device = conf.DEVICE

        self.generator.eval()
        self.embedder.eval()
        self.recovery.eval()

    def generate(self, primer_data, extension_len=None):
        if extension_len is None:
            extension_len = self.conf.EXTENSION_LEN

        if isinstance(primer_data, np.ndarray):
            primer_data = torch.FloatTensor(primer_data)
        
        primer_data = primer_data.to(self.device)
        if primer_data.dim() == 2:
            primer_data = primer_data.unsqueeze(0)
            
        batch_size = primer_data.size(0)

        with torch.no_grad():
            H_real_primer, _ = self.embedder(primer_data)
            _, final_state_primer = self.generator(H_real_primer)
            
            Z_future = torch.randn(batch_size, extension_len, self.conf.LATENT_DIM).to(self.device)
            H_generated_extension, _ = self.generator(Z_future, hidden_state=final_state_primer)
            
            H_total = torch.cat([H_real_primer, H_generated_extension], dim=1)
            X_total_norm, _ = self.recovery(H_total)
            generated_data_norm = X_total_norm.cpu().numpy()

        N, T, D = generated_data_norm.shape
        reshaped_data = generated_data_norm.reshape(-1, D)
        rescaled_data = self.scaler.inverse_transform(reshaped_data)
        
        return rescaled_data.reshape(N, T, D)

    def get_random_test_sample(self, data_training):
        max_idx = len(data_training) - self.conf.EXTENSION_LEN - self.conf.SEQ_LEN - 1
        start_idx = random.randint(0, max_idx) if max_idx > 0 else 0

        end_primer = start_idx + self.conf.SEQ_LEN
        end_future = end_primer + self.conf.EXTENSION_LEN

        real_complete = data_training[start_idx : end_future]
        real_primer = real_complete[:self.conf.SEQ_LEN]
        real_future = real_complete[self.conf.SEQ_LEN:]

        real_primer_scaled = self.scaler.transform(real_primer)
        
        generated_series = self.generate(real_primer_scaled)

        return {
            "generated": generated_series,
            "real_primer": real_primer,
            "real_future": real_future,
            "start_idx": start_idx
        }