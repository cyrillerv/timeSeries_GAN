from src.models import *
from src.data import *
from config import *
from src.plot_graphs import *
from src.inference import TimeGANPredictor
from src.trainer import TimeGANTrainer


if __name__ == "__main__":
    conf = Config()
    data_training = data_loading()
    dataloader, scaler = create_dataloader(data_training, conf.SEQ_LEN, conf.BATCH_SIZE)

    # Instanciation des modèles
    embedder = TimeGAN_Component(conf.FEATURE_DIM, conf.HIDDEN_DIM, conf.LATENT_DIM).to(conf.DEVICE)
    recovery = TimeGAN_Component(conf.LATENT_DIM, conf.HIDDEN_DIM, conf.FEATURE_DIM).to(conf.DEVICE)
    generator = TimeGAN_Component(conf.LATENT_DIM, conf.HIDDEN_DIM, conf.LATENT_DIM).to(conf.DEVICE)
    discriminator = TimeGAN_Component(conf.LATENT_DIM, conf.HIDDEN_DIM, 1, norm=False).to(conf.DEVICE)

    # Optimizers
    opt_E = optim.Adam(list(embedder.parameters()) + list(recovery.parameters()), lr=0.001)
    opt_G = optim.Adam(generator.parameters(), lr=0.001)
    opt_D = optim.Adam(discriminator.parameters(), lr=0.001)

    # Losses
    mse_loss = nn.MSELoss()
    bce_loss = nn.BCEWithLogitsLoss()

    models = {
        'embedder': embedder,
        'recovery': recovery,
        'generator': generator,
        'discriminator': discriminator
    }

    optimizers = {
        'embedder': opt_E,
        'generator': opt_G,
        'discriminator': opt_D
    }

    losses = {
        'mse': mse_loss,
        'bce': bce_loss
    }

    trainer = TimeGANTrainer(models, optimizers, losses, conf)

    print("--- Phase 1: Embedding ---")
    embedder_loss_history = trainer.train_embedder(dataloader)

    print("--- Phase 2: Supervised ---")
    supervised_loss_history = trainer.train_supervised(dataloader)

    print("--- Phase 3: Joint Training ---")
    joint_loss_history = trainer.train_joint(dataloader)

    print("Sauvegarde du modèle en cours...")
    trainer.save_models("timegan_prod.pth")
    print("Modèle sauvegardé avec succès.")

    plot_loss({key: value[1:] for key,value in joint_loss_history.items()})

    # Random test
    predictor = TimeGANPredictor(
        generator=generator, 
        embedder=embedder, 
        recovery=recovery, 
        scaler=scaler, 
        conf=conf
    )
    results = predictor.get_random_test_sample(data_training)
    plot_comparison(results, conf.SEQ_LEN)   

