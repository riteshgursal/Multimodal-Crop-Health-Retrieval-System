import torch
import argparse
import yaml
import torch.nn.functional as F

from vision_encoder import VisionEncoder
from text_encoder import TextEncoder
from sensor_encoder import SensorEncoder
from fusion_module import FusionModule
from dataset import MultiModalDataset


# -------------------------
# Load YAML config
# -------------------------
def load_config():
    with open("config/config.yaml", "r") as f:
        return yaml.safe_load(f)


# -------------------------
# Cosine Similarity
# -------------------------
def cosine_sim(a, b):
    a = F.normalize(a, dim=1)
    b = F.normalize(b, dim=1)
    return torch.mm(a, b.t())


# -------------------------
# Pretty Top-K Retrieval Printer
# -------------------------
def print_top_k(sim_matrix, labels, k=3, title="Similarity"):
    print(f"\n🔎 Top-{k} {title} Rankings")

    for i in range(sim_matrix.size(0)):
        sims = sim_matrix[i]
        topk = torch.topk(sims, k=k).indices.tolist()

        print(f"\nQuery {labels[i]} →")
        for idx in topk:
            print(f"   {labels[idx]} (score={sims[idx]:.4f})")


# -------------------------
# Main Evaluation Logic
# -------------------------
def evaluate():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default="data")
    args = parser.parse_args()

    print("\n🔍 Running Evaluation...")
    print(f"📦 Using checkpoint: {args.checkpoint}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"💻 Using Device: {device}")

    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)

    print("\n📜 Sensor keys:", list(checkpoint["sensor"].keys()))

    # Auto-detect sizes
    embed_dim = checkpoint["vision"]["proj.weight"].shape[0]
    vocab_size = checkpoint["text"]["embed.weight"].shape[0]
    sensor_input_dim = checkpoint["sensor"]["net.0.weight"].shape[1]

    print(f"📐 embed_dim         = {embed_dim}")
    print(f"🔤 vocab_size        = {vocab_size}")
    print(f"📡 sensor_input_dim  = {sensor_input_dim}")

    # Load config
    config = load_config()

    # Load dataset
    dataset = MultiModalDataset(
        image_dir=f"{args.data_dir}/images",
        text_dir=f"{args.data_dir}/text",
        sensor_csv=f"{args.data_dir}/sensors/sensors.csv",
        image_size=config["data"]["image_size"]
    )

    loader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=False)

    # FIX: dataset returns 4 items
    images, texts, sensors, labels = next(iter(loader))

    # Build models
    vision = VisionEncoder(output_dim=embed_dim).to(device)
    text = TextEncoder(vocab_size=vocab_size, embed_dim=embed_dim).to(device)
    sensor = SensorEncoder(input_dim=sensor_input_dim, embed_dim=embed_dim).to(device)
    fusion = FusionModule(input_dim=embed_dim * 3, output_dim=embed_dim).to(device)

    # Load weights
    vision.load_state_dict(checkpoint["vision"])
    text.load_state_dict(checkpoint["text"])
    sensor.load_state_dict(checkpoint["sensor"])
    fusion.load_state_dict(checkpoint["fusion"])

    # Move inputs to device
    images = images.to(device)
    sensors = sensors.to(device)
    texts = texts.to(device)

    # Forward pass
    img_emb = vision(images)
    txt_emb = text(texts)
    sen_emb = sensor(sensors)
    fused = fusion(img_emb, txt_emb, sen_emb)

    # Print shapes
    print("\n📌 Embedding Shapes:")
    print("🖼️ Image :", img_emb.shape)
    print("🔤 Text  :", txt_emb.shape)
    print("📡 Sensor:", sen_emb.shape)
    print("🌐 Fused :", fused.shape)

    print("\n---------------- RETRIEVAL RESULTS ----------------")

    labels = [f"sample_{i}" for i in range(len(images))]

    # Image → Text retrieval
    sim_img_txt = cosine_sim(img_emb, txt_emb)
    print_top_k(sim_img_txt, labels, title="Image→Text")

    # Image → Sensor retrieval
    sim_img_sen = cosine_sim(img_emb, sen_emb)
    print_top_k(sim_img_sen, labels, title="Image→Sensor")

    # Fused → Fused retrieval
    sim_fused = cosine_sim(fused, fused)
    print_top_k(sim_fused, labels, title="Fused→Fused")

    print("\n✅ Evaluation Completed Successfully!\n")


# -------------------------
# Entry point
# -------------------------
if __name__ == "__main__":
    evaluate()
