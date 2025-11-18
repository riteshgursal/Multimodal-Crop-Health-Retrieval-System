import os
import yaml
import torch
from torch.utils.data import DataLoader
from dataset import MultiModalDataset
from vision_encoder import VisionEncoder
from text_encoder import TextEncoder
from sensor_encoder import SensorEncoder
from fusion_module import FusionModule
from contrastive_loss import SimpleMultimodalLoss
from utils import save_checkpoint, ensure_dir

def load_config():
    with open("config/config.yaml", "r") as f:
        return yaml.safe_load(f)

def train():
    print("🚀 Starting multimodal training...")

    config = load_config()

    # Dataset
    dataset = MultiModalDataset(
        image_dir="data/images",
        text_dir="data/text",
        sensor_csv="data/sensors/sensors.csv",
        image_size=config.get("data", {}).get("image_size", 224)
    )

    if len(dataset) == 0:
        print("❌ No dataset found! Check: data/images, data/text, data/sensors")
        return

    dataloader = DataLoader(
        dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ----------------------------
    # Model initialization
    # ----------------------------
    embed_dim = config["model"]["embed_dim"]

    vision_encoder = VisionEncoder(output_dim=embed_dim).to(device)
    text_encoder = TextEncoder(vocab_size=dataset.vocab_size, embed_dim=embed_dim).to(device)
    sensor_encoder = SensorEncoder(input_dim=dataset.sensor_dim, embed_dim=embed_dim).to(device)
    fusion_model = FusionModule(input_dim=3 * embed_dim, output_dim=embed_dim).to(device)

    criterion = SimpleMultimodalLoss()

    # Optimizer
    lr = 0.001
    optimizer = torch.optim.Adam(
        list(vision_encoder.parameters()) +
        list(text_encoder.parameters()) +
        list(sensor_encoder.parameters()) +
        list(fusion_model.parameters()),
        lr=lr
    )

    ensure_dir("results/model_weights")

    # ----------------------------
    # Training Loop
    # ----------------------------
    for epoch in range(config["training"]["epochs"]):
        print(f"\n🟦 Epoch {epoch+1}/{config['training']['epochs']}")
        epoch_loss = 0.0

        for batch in dataloader:
            # FIX: dataset now returns 4 values
            images, text_tokens, sensor_feats, labels = batch

            images = images.to(device)
            text_tokens = text_tokens.to(device)
            sensor_feats = sensor_feats.float().to(device)

            # Forward encoders
            img_emb = vision_encoder(images)
            txt_emb = text_encoder(text_tokens)
            sen_emb = sensor_encoder(sensor_feats)
            fused = fusion_model(img_emb, txt_emb, sen_emb)

            # Loss
            loss = criterion(img_emb, txt_emb, sen_emb, fused)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(dataloader)
        print(f"✔️ Epoch {epoch+1} Completed | Avg Loss = {avg_loss:.4f}")

        # Save checkpoint
        save_checkpoint({
            "vision": vision_encoder.state_dict(),
            "text": text_encoder.state_dict(),
            "sensor": sensor_encoder.state_dict(),
            "fusion": fusion_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch + 1
        }, f"results/model_weights/epoch_{epoch+1}.pth")

    print("\n🎉 Training Completed Successfully!")

if __name__ == "__main__":
    train()
