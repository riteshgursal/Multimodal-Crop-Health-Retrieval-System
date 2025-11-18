import os
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import pandas as pd
import numpy as np

class SimpleVocab:
    def __init__(self):
        self.stoi = {"<pad>":0, "<unk>":1}
        self.itos = {0:"<pad>", 1:"<unk>"}
        self.next_idx = 2

    def add_sentence(self, s):
        for w in s.strip().split():
            if w not in self.stoi:
                self.stoi[w] = self.next_idx
                self.itos[self.next_idx] = w
                self.next_idx += 1

    def encode(self, s, max_len=16):
        toks = s.strip().split()
        ids = [self.stoi.get(w, self.stoi["<unk>"]) for w in toks][:max_len]
        ids += [0] * (max_len - len(ids))
        return ids

class MultiModalDataset(Dataset):
    def __init__(self, image_dir="data/images", text_dir="data/text",
                 sensor_csv="data/sensors/sensors.csv", image_size=224):

        self.image_dir = image_dir
        self.text_dir = text_dir
        self.sensor_csv = sensor_csv

        # Build class index mapping
        classes = sorted(os.listdir(image_dir))
        self.class_to_idx = {cls: i for i, cls in enumerate(classes)}

        # Collect images
        self.samples = []
        for cls in classes:
            cls_path = os.path.join(image_dir, cls)
            if not os.path.isdir(cls_path): 
                continue
            for f in os.listdir(cls_path):
                if f.lower().endswith((".jpg",".jpeg",".png")):
                    self.samples.append((cls, os.path.join(cls_path,f), f))

        # Load sensors
        if os.path.exists(sensor_csv):
            df = pd.read_csv(sensor_csv)
            self.sensor_map = {
                row['image']: row.drop('image').values.astype(float)
                for _, row in df.iterrows()
            }
            self.sensor_dim = next(iter(self.sensor_map.values())).shape[0]
        else:
            self.sensor_map = {}
            self.sensor_dim = 3  

        # Build vocab
        self.vocab = SimpleVocab()
        for cls, img_path, fname in self.samples:
            txt_path = os.path.join(text_dir, cls, fname + ".txt")
            if os.path.exists(txt_path):
                with open(txt_path, "r", encoding="utf-8") as f:
                    self.vocab.add_sentence(f.read())
        self.vocab_size = self.vocab.next_idx

        # Image transform
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485,0.456,0.406],
                                 std=[0.229,0.224,0.225])
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        cls, img_path, fname = self.samples[idx]

        # Label
        label = self.class_to_idx[cls]   # FIX ADDED

        # Image
        img = Image.open(img_path).convert("RGB")
        img = self.transform(img)

        # Text
        txt_path = os.path.join(self.text_dir, cls, fname + ".txt")
        if os.path.exists(txt_path):
            with open(txt_path, "r", encoding="utf-8") as f:
                s = f.read()
        else:
            s = f"{cls} leaf"
        txt_ids = torch.tensor(self.vocab.encode(s, max_len=16), dtype=torch.long)

        # Sensor
        sen = self.sensor_map.get(fname, None)
        if sen is None:
            key_noext = os.path.splitext(fname)[0]
            sen = self.sensor_map.get(key_noext, None)
        if sen is None:
            sen = np.zeros(self.sensor_dim, dtype=float)
        sen = torch.tensor(sen, dtype=torch.float32)

        return img, txt_ids, sen, torch.tensor(label, dtype=torch.long)
