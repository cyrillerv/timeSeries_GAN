import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

def plot_loss(clean_history) :
    fig, axes = plt.subplots(1, 3, figsize=(18, 5)) # 1 ligne, 3 colonnes

    # Plot Générateur
    axes[0].plot(clean_history['generator'], label='Loss Gen', color='blue', marker='o')
    axes[0].set_title("Perte du Générateur")
    axes[0].set_xlabel("Epochs")
    axes[0].grid(True, alpha=0.3)

    # Plot Embedder (Attention, l'échelle est très petite ici !)
    axes[1].plot(clean_history['embedder'], label='Loss Emb', color='green', marker='o')
    axes[1].set_title("Perte de l'Embedder (Reconstruction)")
    axes[1].set_xlabel("Epochs")
    axes[1].grid(True, alpha=0.3)

    # Plot Discriminateur
    axes[2].plot(clean_history['discriminator'], label='Loss Disc', color='red', marker='o')
    axes[2].set_title("Perte du Discriminator")
    axes[2].set_xlabel("Epochs")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()



def plot_comparison(result_dict, seq_len):
    real_primer = result_dict["real_primer"]
    real_future = result_dict["real_future"]
    generated = result_dict["generated"]
    idx_start = result_dict["start_idx"]
    
    extension_len = len(real_future)
    idx_sample = 0
    idx_feature = 0

    x_primer = range(0, seq_len)
    x_future = range(seq_len, seq_len + extension_len)

    plt.figure(figsize=(14, 7))

    plt.plot(x_primer, real_primer[:, idx_feature], 
             color='blue', linewidth=3, label='Passé Réel')

    plt.plot(x_future, real_future[:, idx_feature], 
             color='green', linewidth=2, alpha=0.7, label='Futur Réel')

    plt.plot(x_future, generated[idx_sample, seq_len:, idx_feature], 
             color='red', linestyle='--', linewidth=2, label='Futur Généré')

    plt.axvline(x=seq_len, color='k', linestyle=':', alpha=0.5)
    plt.title(f"Comparaison Réalité vs TimeGAN (Index {idx_start})")
    plt.xlabel("Temps")
    plt.ylabel("Valeur")
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.show()