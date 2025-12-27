import torch
from tqdm import tqdm
from src.utils import doit_arreter, compute_moments

class TimeGANTrainer:
    def __init__(self, models, optimizers, losses, conf):
        self.embedder = models['embedder']
        self.recovery = models['recovery']
        self.generator = models['generator']
        self.discriminator = models['discriminator']

        self.opt_E = optimizers['embedder']
        self.opt_G = optimizers['generator']
        self.opt_D = optimizers['discriminator']

        self.mse_loss = losses['mse']
        self.bce_loss = losses['bce']
        
        self.conf = conf
        self.device = conf.DEVICE

    def train_embedder(self, dataloader):
        embedder_loss = []
        
        for epoch in tqdm(range(self.conf.N_EPOCHS), desc="Embedding Learning"):
            epoch_loss = []
            for batch in dataloader:
                X = batch[0].to(self.device)
                
                H, _ = self.embedder(X)
                X_tilde, _ = self.recovery(H)
                
                loss = self.mse_loss(X_tilde, X)
                
                self.opt_E.zero_grad()
                loss.backward()
                self.opt_E.step()
                
                epoch_loss.append(loss.item())

            avg_loss = sum(epoch_loss) / len(epoch_loss)
            embedder_loss.append(avg_loss)
            
            if epoch > 5 and doit_arreter(embedder_loss):
                break
                
        return embedder_loss

    def train_supervised(self, dataloader):
        supervised_loss = []
        
        for epoch in tqdm(range(self.conf.N_EPOCHS), desc="Supervised Learning"):
            epoch_loss = []
            for batch in dataloader:
                X = batch[0].to(self.device)
                
                with torch.no_grad():
                    H, _ = self.embedder(X)
                
                H_hat_supervise, _ = self.generator(H[:, :-1, :])
                loss = self.mse_loss(H_hat_supervise, H[:, 1:, :])
                
                self.opt_G.zero_grad()
                loss.backward()
                self.opt_G.step()
                
                epoch_loss.append(loss.item())

            avg_loss = sum(epoch_loss) / len(epoch_loss)
            supervised_loss.append(avg_loss)
            
            if epoch > 5 and doit_arreter(supervised_loss):
                break
                
        return supervised_loss

    def train_joint(self, dataloader):
        history = {"generator": [], "embedder": [], "discriminator": []}
        
        for epoch in tqdm(range(self.conf.N_EPOCHS), desc="Joint Training"):
            epoch_loss = {"generator": [], "embedder": [], "discriminator": []}
            
            for batch in dataloader:
                X = batch[0].to(self.device)
                batch_size = X.size(0)
                
                # 1. Generator Training
                Z = torch.randn(batch_size, self.conf.SEQ_LEN, self.conf.LATENT_DIM).to(self.device)
                H_hat, _ = self.generator(Z)
                Y_fake, _ = self.discriminator(H_hat)
                
                loss_G_U = self.bce_loss(Y_fake, torch.ones_like(Y_fake))
                
                H, _ = self.embedder(X)
                H_hat_supervise, _ = self.generator(H[:, :-1, :])
                loss_G_S = self.mse_loss(H_hat_supervise, H[:, 1:, :])
                
                mean_real, std_real, skew_real, kurt_real = compute_moments(H)
                mean_fake, std_fake, skew_fake, kurt_fake = compute_moments(H_hat)
                
                loss_G_moments = self.mse_loss(mean_fake, mean_real) + \
                                 self.mse_loss(std_fake, std_real) + \
                                 self.mse_loss(skew_fake, skew_real) + \
                                 self.mse_loss(kurt_fake, kurt_real)
                
                loss_G = loss_G_U + 100 * loss_G_S + 100 * loss_G_moments
                
                self.opt_G.zero_grad()
                self.opt_E.zero_grad()
                loss_G.backward()
                self.opt_G.step()
                self.opt_E.step()
                
                # 2. Embedder Training
                H, _ = self.embedder(X)
                X_tilde, _ = self.recovery(H)
                loss_E_R = self.mse_loss(X_tilde, X)
                loss_E_S = self.mse_loss(H_hat_supervise.detach(), H[:, 1:, :])
                loss_E = loss_E_R + 0.1 * loss_E_S
                
                self.opt_E.zero_grad()
                loss_E.backward()
                self.opt_E.step()
                
                # 3. Discriminator Training
                H_real = self.embedder(X)[0].detach()
                H_fake = self.generator(Z)[0].detach()
                
                Y_real, _ = self.discriminator(H_real)
                Y_fake, _ = self.discriminator(H_fake)
                
                loss_D = self.bce_loss(Y_real, torch.ones_like(Y_real)) + \
                         self.bce_loss(Y_fake, torch.zeros_like(Y_fake))
                
                self.opt_D.zero_grad()
                loss_D.backward()
                self.opt_D.step()

                epoch_loss["generator"].append(loss_G.item())
                epoch_loss["embedder"].append(loss_E.item())
                epoch_loss["discriminator"].append(loss_D.item())

            for key in history:
                history[key].append(sum(epoch_loss[key]) / len(epoch_loss[key]))
                
        return history

    def save_models(self, path):
            # Cette compréhension de liste récupère les variables de classe (MAJUSCULES)
            config_dict = {k: v for k, v in vars(self.conf.__class__).items() if not k.startswith('__')}

            torch.save({
                'generator_state_dict': self.generator.state_dict(),
                'embedder_state_dict': self.embedder.state_dict(),
                'recovery_state_dict': self.recovery.state_dict(),
                'config': config_dict 
            }, path)