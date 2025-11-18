# 🚀 Multimodal Crop Health Retrieval System Using Vision, Text, and Sensor Fusion

[![Python](https://img.shields.io/badge/python-3.10-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.0-red)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/streamlit-1.25-orange)](https://streamlit.io/)

---

## **1. Introduction**

The **Multimodal Crop Health Retrieval System** is a deep learning framework designed for **digital agriculture**. It retrieves the most similar historical crop-health cases by integrating:

- **Visual crop images**
- **Sensor readings** (temperature, humidity, soil moisture)
- **Disease descriptions**

The system leverages **cross-modal embeddings**, **attention-based fusion**, and a **VLLM-based text encoder**, combined with **FAISS-based retrieval**, to enable **fast, accurate, and real-time crop monitoring**.

---

## **2. Features**

- **Multimodal Encoders**: Pretrained encoders for vision, text, and sensor data  
- **Cross-Modal Attention Fusion**: Integrates complementary information effectively  
- **Contrastive Alignment**: Inspired by CLIP for shared embedding space  
- **Fast Retrieval**: FAISS-based search for large datasets  
- **Digital Twin Monitoring**: Supports real-time crop health monitoring  
- **Streamlit Demo**: Interactive demo for user-friendly queries  

---

## **3. Dataset**

### Recommended Sources:

1. **PlantVillage Dataset**: Images of crops + labels + disease descriptions  
2. **Synthetic Sensor Dataset**: Simulated temperature, humidity, soil moisture
3. **Kaggle Crop Recommendation Dataset**: For sensor fusion and crop prediction  
4. **Text Data**: Disease descriptions from PlantVillage or Wikipedia  

**Folder Structure:**
```
data/
├─ train/
│ ├─ images/
│ ├─ text_logs/
│ ├─ sensor/
├─ test/
│ ├─ images/
│ ├─ text_logs/
│ ├─ sensor/
```

---

## **4. Real-Time Applications**

1. **Smart Agriculture Monitoring**  
   - Identify crop diseases with image + sensor + text queries  
   - Compare with historical cases for recommendations  

2. **Predictive Crop Management**  
   - Monitor soil moisture, temperature, and humidity  
   - Prevent disease outbreaks using historical patterns  

3. **Digital Twin Crop Modeling**  
   - Virtual replicas of crop fields for simulation and monitoring  
   - Align sensor, image, and textual data in real-time  

4. **Research and Education**  
   - Analyze crop disease patterns across multimodal datasets  
   - Support precision agriculture teaching  

---

## **5. How to Run**

1. Clone the repository:

```
git clone https://github.com/<riteshgursal>/multimodal-crop-health-retrieval.git
cd multimodal-crop-health-retrieval
```
Install dependencies:
```
pip install -r requirements.txt
```
3. Run the files
```
python train.py
```
```
python src/eval.py --checkpoint results/model_weights/epoch_3.pth --data_dir data
```

**Output**
```
📌 Embedding Shapes:
🖼️ Image : torch.Size([4, 256])
🔤 Text  : torch.Size([4, 256])
📡 Sensor: torch.Size([4, 256])
🌐 Fused : torch.Size([4, 256])

---------------- RETRIEVAL RESULTS ----------------

🔎 Top-3 Image→Text Rankings

Query sample_0 →
   sample_0 (score=1.0000)
   sample_1 (score=1.0000)
   sample_3 (score=1.0000)

Query sample_1 →
   sample_0 (score=1.0000)
   sample_1 (score=1.0000)
   sample_3 (score=1.0000)

Query sample_2 →
   sample_0 (score=1.0000)
   sample_1 (score=1.0000)
   sample_3 (score=1.0000)

Query sample_3 →
   sample_0 (score=1.0000)
   sample_1 (score=1.0000)
   sample_3 (score=1.0000)

🔎 Top-3 Image→Sensor Rankings

Query sample_0 →
   sample_1 (score=1.0000)
   sample_0 (score=0.9999)
   sample_2 (score=0.9999)

Query sample_1 →
   sample_1 (score=1.0000)
   sample_0 (score=1.0000)
   sample_2 (score=0.9999)

Query sample_2 →
   sample_1 (score=1.0000)
   sample_0 (score=0.9999)
   sample_2 (score=0.9999)

Query sample_3 →
   sample_1 (score=1.0000)
   sample_0 (score=1.0000)
   sample_2 (score=0.9999)

🔎 Top-3 Fused→Fused Rankings

Query sample_0 →
   sample_1 (score=1.0000)
   sample_0 (score=1.0000)
   sample_3 (score=1.0000)

Query sample_1 →
   sample_1 (score=1.0000)
   sample_3 (score=1.0000)
   sample_0 (score=1.0000)

Query sample_2 →
   sample_2 (score=1.0000)
   sample_1 (score=1.0000)
   sample_3 (score=1.0000)

Query sample_3 →
   sample_3 (score=1.0000)
   sample_1 (score=1.0000)
   sample_0 (score=1.0000)

✅ Evaluation Completed Successfully!
```
---

**6. Acknowledgements**

OpenAI CLIP
 for image-text embeddings

PyTorch
 and Torchvision

FAISS
 for fast similarity search

PlantVillage Dataset for crop images and disease labels
