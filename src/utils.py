import torch

def doit_arreter(losses, patience=5):
    """
    Détermine si l'entraînement doit s'arrêter (Early Stopping).
    
    Args:
        losses (list): La liste complète des pertes (val_loss) depuis le début.
        patience (int): Nombre d'epochs à attendre sans amélioration.
        
    Returns:
        bool: True s'il faut arrêter, False sinon.
    """
    # Sécurité : si on a moins de données que la patience, on ne peut pas juger
    if not losses or len(losses) <= patience:
        return False
    
    # 1. On trouve la meilleure loss (le minimum)
    best_loss = min(losses)
    
    # 2. On trouve l'index de cette meilleure loss (la première occurrence)
    best_epoch_index = losses.index(best_loss)
    
    # 3. On regarde l'index actuel (le dernier élément de la liste)
    current_epoch_index = len(losses) - 1
    
    # 4. On calcule depuis combien de temps on n'a pas battu le record
    epochs_sans_amelioration = current_epoch_index - best_epoch_index
    
    # 5. Si ce délai dépasse la patience, on arrête
    if epochs_sans_amelioration >= patience:
        return True
    
    return False


def compute_moments(x):
    mean = torch.mean(x, dim=0)
    std = torch.std(x, dim=0)
    epsilon = 1e-6
    x_centered = x - mean
    skew = torch.mean(x_centered**3, dim=0) / (std**3 + epsilon)
    kurt = torch.mean(x_centered**4, dim=0) / (std**4 + epsilon)
    
    return mean, std, skew, kurt

