import torch
from vision_encoder import VisionEncoder
from text_encoder import TextEncoder
from sensor_encoder import SensorEncoder
from fusion_module import FusionModule
from PIL import Image
from torchvision import transforms
import yaml

def load_config():
    with open("config/config.yaml", "r") as f:
        return yaml.safe_load(f)

def load_models():
    config = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vision = VisionEncoder(output_dim=config["model"]["embed_dim"]).to(device)
    text = TextEncoder(vocab_size=5000, embed_dim=config["model"]["embed_dim"]).to(device)
    sensor = SensorEncoder(input_dim=4, embed_dim=config["model"]["embed_dim"]).to(device)
    fusion = FusionModule(input_dim=config["model"]["embed_dim"]*3, output_dim=config["model"]["embed_dim"]).to(device)

    checkpoint = torch.load("results/model_weights/epoch_1.pth", map_location=device)
    vision.load_state_dict(checkpoint["vision"])
    text.load_state_dict(checkpoint["text"])
    sensor.load_state_dict(checkpoint["sensor"])
    fusion.load_state_dict(checkpoint["fusion"])

    return vision, text, sensor, fusion, device

def embed_image(image_path, vision, device):
    tfm = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor()
    ])

    image = Image.open(image_path).convert("RGB")
    image = tfm(image).unsqueeze(0).to(device)

    return vision(image).detach().cpu()

def embed_text(sentence, text_encoder, device):
    words = sentence.lower().split()
    token_ids = [min(hash(w) % 5000, 4999) for w in words]
    tokens = torch.tensor([token_ids]).to(device)
    return text_encoder(tokens).detach().cpu()

def embed_sensor(values, sensor_encoder, device):
    t = torch.tensor([values]).float().to(device)
    return sensor_encoder(t).detach().cpu()

if __name__ == "__main__":
    print("\n🔍 Multimodal Retrieval Demo")

    vision, text, sensor, fusion, device = load_models()

    while True:
        print("\nChoose:")
        print("1️⃣ Image → Embedding")
        print("2️⃣ Text → Embedding")
        print("3️⃣ Sensor → Embedding")
        print("0️⃣ Exit")

        ch = input("Enter choice: ")

        if ch == "1":
            path = input("Image path: ")
            emb = embed_image(path, vision, device)
            print("Image Embedding:", emb[:5])
        elif ch == "2":
            text_in = input("Enter text: ")
            emb = embed_text(text_in, text, device)
            print("Text Embedding:", emb[:5])
        elif ch == "3":
            vals = list(map(float, input("Enter 4 sensor values: ").split()))
            emb = embed_sensor(vals, sensor, device)
            print("Sensor Embedding:", emb[:5])
        else:
            break
