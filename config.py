import torch

class Config:
    FEATURE_DIM = 6      # Nombre de features (ex: Open, Close, High, Low, Vol, Adj)
    SEQ_LEN = 20          # La longueur de la séquence d'entraînement (Primer)
    EXTENSION_LEN = 40    # Combien de points on veut générer dans le futur
    HIDDEN_DIM = 64       # Taille des neurones internes
    LATENT_DIM = 20        # Taille de l'espace latent (compression)
    BATCH_SIZE = 128
    N_EPOCHS = 20         # Augmentez à 500+ pour de vrais résultats
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    N_EPOCHS = 100