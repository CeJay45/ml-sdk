from flask import Flask, request, jsonify, Response, send_file
from transformers import AutoModelForCausalLM, AutoTokenizer, BertTokenizer, BertForSequenceClassification
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import os
import json
import gc
import numpy as np
import hashlib
import math
from torch.utils.data import Dataset, DataLoader, random_split
from werkzeug.utils import secure_filename
import multiprocessing
import time
from collections import OrderedDict
import sys
from concurrent.futures import ProcessPoolExecutor
import subprocess

app = Flask(__name__)
os.environ['CUDA_VISIBLE_DEVICES'] = '0,1'
app.config['UPLOAD_FOLDER'] = 'uploads'
MODEL_DIR = 'models'
os.makedirs(MODEL_DIR, exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class SimpleDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long if len(y.shape) == 1 else torch.float32)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class MixedActivationLayer(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.output_dim = output_dim
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.linear(x)
        third = self.output_dim // 3
        x1 = x[..., :third]                          # Linear (no activation)
        x2 = self.tanh(x[..., third:2*third])        # tanh
        x3 = self.relu(x[..., 2*third:])             # ReLU
        return torch.cat([x1, x2, x3], dim=-1)

class PyTorchMLP(nn.Module):
    def __init__(self, input_shape, layers, num_classes=2):
        super().__init__()
        self.layers = nn.ModuleList()
        last_dim = input_shape
        for layer_dim in layers:
            self.layers.append(MixedActivationLayer(last_dim, layer_dim))
            last_dim = layer_dim
        self.fc_out = nn.Linear(last_dim, num_classes)
        self.output_activation = nn.Tanh()  # output layer activation

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        x = self.fc_out(x)
        x = self.output_activation(x)
        return x


@app.route('/details/<model_id>', methods=['GET'])
def get_model_hyperparameters_endpoint(model_id):
    model_path = os.path.join(MODEL_DIR, f'{model_id}.pt')
    try:
        checkpoint = torch.load(model_path, map_location='cpu')
        model_cfg = checkpoint['config']
        hyperparams = {}
        for idx, layer_dim in enumerate(model_cfg['layers']):
            hyperparams[f'dense_layer_{idx}_units'] = layer_dim
            hyperparams[f'dense_layer_{idx}_activation'] = model_cfg.get('activation', 'tanh')
        hyperparams['input_shape'] = [None, model_cfg['input_shape']]
        hyperparams['output_shape'] = [None, 2]
        hyperparams['validation_loss'] = checkpoint.get('val_loss', None)
        return jsonify(hyperparams)
    except Exception as e:
        print(f"Error loading model: {e}")
        return jsonify({"error": "Model not found or unable to load"}), 404

@app.route('/model', methods=['POST'])
def create_model():
    data = request.json
    model_id = data.get('id')
    layers = data.get('layers', [])
    inputshape = data.get('input_shape', None)
    model = PyTorchMLP(inputshape, layers, num_classes=2).to(device)
    model_cfg = {'input_shape': inputshape, 'layers': layers, 'activation': activation}
    torch.save({'model_state_dict': model.state_dict(), 'config': model_cfg}, os.path.join(MODEL_DIR, f"{model_id}.pt"))
    return jsonify({"model_id": model_id}), 201

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    return jsonify({'message': 'File uploaded successfully'}), 200

def train_model_pytorch(model, X_batch, y_batch, val_split=0.2, epochs=40, batch_size=64):
    dataset = SimpleDataset(X_batch, y_batch)
    val_len = int(len(dataset) * val_split)
    train_len = len(dataset) - val_len
    train_set, val_set = random_split(dataset, [train_len, val_len])
    loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, drop_last=False)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.HuberLoss(delta=0.001)
    best_val_loss = float('inf')
    best_state = None
    patience = 10
    patience_counter = 0
    for epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                loss = criterion(out, yb)
                val_loss += loss.item() * xb.size(0)
        val_loss /= len(val_set)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = model.state_dict()
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return best_val_loss

@app.route('/train/<model_id>/<batch_size>/<file>', methods=['POST'])
def train_model(model_id, batch_size, file):
    model_path = os.path.join(MODEL_DIR, f"{model_id}.pt")
    batch_size = int(batch_size)
    if not os.path.exists(model_path):
        return jsonify({"error": "Model not found"}), 404
    json_file_path = os.path.join(app.config['UPLOAD_FOLDER'], file)
    X_batch = []
    y_batch = []
    with open(json_file_path, 'r') as f:
        for line in f:
            json_object = json.loads(line.strip())
            X_batch.append(json_object['X'])
            y_batch.append(json_object['y'])
    X_batch = np.array(X_batch)
    y_batch = np.array(y_batch)
    checkpoint = torch.load(model_path, map_location=device)
    model_cfg = checkpoint['config']
    model = PyTorchMLP(model_cfg['input_shape'], model_cfg['layers'], model_cfg['activation'], num_classes=2).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    val_loss = train_model_pytorch(model, X_batch, y_batch, epochs=40, batch_size=batch_size*2)
    torch.save({'model_state_dict': model.state_dict(), 'config': model_cfg, 'val_loss': val_loss}, model_path)
    return jsonify({"message": "Model trained successfully"}), 200

@app.route('/predict/<model_id>', methods=['POST'])
def predict(model_id):
    model_path = os.path.join(MODEL_DIR, f"{model_id}.pt")
    if not os.path.exists(model_path):
        return jsonify({"error": "Model not found"}), 404
    checkpoint = torch.load(model_path, map_location=device)
    model_cfg = checkpoint['config']
    model = PyTorchMLP(model_cfg['input_shape'], model_cfg['layers'], model_cfg['activation'], num_classes=2).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    input_data = request.json.get('data')
    batch = torch.tensor(input_data).float().reshape(1, -1).to(device)
    with torch.no_grad():
        preds = model(batch).cpu().numpy().tolist()
    return jsonify({"Predictions": preds}), 200

@app.route('/models', methods=['GET'])
def get_models():
    models_list = [f[:-3] for f in os.listdir(MODEL_DIR) if f.endswith('.pt')]
    return jsonify({"models": models_list}), 200

@app.route('/sha', methods=['GET'])
def sha():
    print("sha")
    model = nn.Sequential(OrderedDict([
        ('input', nn.Linear(256, 2049)),
        *[(f'mixed_{i}', nn.Linear(2049, 2049)) for i in range(20)],
        ('out', nn.Linear(2049, 256)),
        ('out_act', nn.ReLU()),
    ]))
    optimizer = optim.Adam(model.parameters(), lr=((1 + math.sqrt(5)) / 2) * 0.01)
    model = model.to(device)
    while True:
        print("running")
        size = 300100
        X_batch = [None] * size
        y_batch = [None] * size

        with ProcessPoolExecutor() as executor:
            for i, x, y in executor.map(process_step, range(size)):
                X_batch[i] = x
                y_batch[i] = y
        X_batch = np.array(X_batch, dtype=np.float32)
        y_batch = np.array(y_batch, dtype=np.float32)
        dataset = SimpleDataset(X_batch, y_batch)
        loader = DataLoader(dataset, batch_size=30000, shuffle=True)
        model.train()
        for epoch in range(15):
            total_loss = 0
            total_acc = 0
            count = 0
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                out = model(xb)
                loss = F.mse_loss(out, yb)
                loss.backward()
                optimizer.step()

                # Accumulate loss for logging
                total_loss += loss.item() * xb.size(0)

                # Simple accuracy: fraction of outputs within 0.1 of the target (change tolerance as needed)
                with torch.no_grad():
                    acc = ((out - yb).abs() < 0.1).float().mean().item()
                    total_acc += acc * xb.size(0)
                    count += xb.size(0)

            avg_loss = total_loss / count
            avg_acc = total_acc / count
            print(f"Epoch [{epoch+1}/15] - Loss: {avg_loss:.6f} - Accuracy: {avg_acc:.4f}")

        torch.save(model.state_dict(), "shate.pt")
def process_step(i):
    step = bit_array_to_sha256_bit_array()
    return i, data_to_bit_array(step[0]), data_to_bit_array(step[1])


@app.route('/llm/init', methods=['POST'])
def LlmINIT():
    model = BertForSequenceClassification.from_pretrained("bert-base-uncased").to(device)
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    torch.save({"model_state_dict": model.state_dict()}, "llm_model.pt")

@app.route('/llm/predict', methods=['POST'])
def LLMPred():
    data = request.json
    text = data.get('text')
    if not text:
        return jsonify({"error": "Text is required"}), 400
    predicted_class, probs = predict_llm(text)
    result = {'predicted_class': str(predicted_class), 'probabilities': [float(p) for p in probs]}
    return jsonify(result), 200

def predict_llm(text):
    model = BertForSequenceClassification.from_pretrained("bert-base-uncased").to(device)
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    model.eval()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    for key in inputs:
        inputs[key] = inputs[key].to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = F.softmax(logits, dim=-1)
    predicted_class = torch.argmax(probs, dim=-1).item()
    return predicted_class, probs.cpu().numpy()[0]

def bit_array_to_sha256_bit_array():
    random_data = os.urandom(32)
    sha256_hash = hashlib.sha256()
    sha256_hash.update(random_data)
    hash_bytes = sha256_hash.digest()
    return [hash_bytes, random_data]

def data_to_bit_array(data):
    return [(byte >> i) & 1 for byte in data for i in range(8)]

if __name__ == '__main__':
    if len(sys.argv) < 2:
        app.run(host='0.0.0.0')
