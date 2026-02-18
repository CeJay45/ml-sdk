from flask import Flask, request, jsonify, Response, send_file # type: ignore
import tensorflow as tf
import os
import json
import gc
import numpy as np
from keras import backend as K
from werkzeug.utils import secure_filename
from keras.callbacks import EarlyStopping
from tensorflow.python.client import device_lib
import multiprocessing
import time
import sys
import subprocess

app = Flask(__name__)
os.environ['CUDA_VISIBLE_DEVICES'] = '0,1'
os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'
app.config['UPLOAD_FOLDER'] = 'uploads'

# Directory to save models
MODEL_DIR = 'models'
os.makedirs(MODEL_DIR, exist_ok=True)

gpus = tf.config.experimental.list_physical_devices('GPU')
print(f"Available GPUs: {gpus}")
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)





# Endpoint to compile and store a TensorFlow model
@app.route('/model', methods=['POST'])
def create_model():
    data = request.json
    
    model_id = data.get('id')
    layers = data.get('layers', [])
    activation = data.get('activation', 'tanh')
    inputshape = data.get('input_shape', None)

    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Dense(inputshape, activation=activation, input_shape=(inputshape,)))
    for layer in layers[:-1]:
        model.add(tf.keras.layers.Dense(layer, activation=activation))
    model.add(tf.keras.layers.Dense(layers[-1], activation=activation))
    model.compile(optimizer='adam', loss='mean_squared_error')
    
    model_path = os.path.join(MODEL_DIR, f"{model_id}.h5")
    model.save(model_path)
    
    return jsonify({"model_id": model_id}), 201

@app.route('/upload', methods=['POST'])
def upload_file():
    # Check if a file was uploaded
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    
    # Check if the file has a filename
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    # Save the file to the file system
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    
    return jsonify({'message': 'File uploaded successfully'}), 200


@app.route('/train/<model_id>/<batch_size>/<file>', methods=['POST'])
def train_model(model_id, batch_size, file):
    K.clear_session()
    model_path = os.path.join(MODEL_DIR, f"{model_id}.h5")

    batch_size = int(batch_size)     # Ensure this is also an integer
    
    if not os.path.exists(model_path):
        return jsonify({"error": "Model not found"}), 404
    
    model = tf.keras.models.load_model(model_path)

    # Load training data from the specified JSON file
    json_file_path = os.path.join(app.config['UPLOAD_FOLDER'], file)  # Update with your JSON files directory
    print("Loading training data from JSON")

    X_batch = []
    y_batch = []

    try:
        with open(json_file_path, 'r') as f:
            for line in f:
                json_object = json.loads(line.strip())
                X_batch.append(json_object['X'])  # Assuming each JSON object has an 'X' key
                y_batch.append(json_object['y'])  # Assuming each JSON object has a 'y' key

        # Convert lists to numpy arrays
        X_batch = np.array(X_batch)
        y_batch = np.array(y_batch)

        print("X_batch shape:", X_batch.shape)
        print("y_batch shape:", y_batch.shape)

        optimizer = tf.keras.optimizers.Adam()
        model.compile(optimizer=optimizer, loss='mean_squared_error', metrics=['loss'])

        print("Training model")
        model.fit(X_batch, y_batch, epochs=32, batch_size=batch_size) 
        print("Saving model")
        
        model.save(model_path)

        return jsonify({"message": "Model trained successfully"}), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/autoconfig/<model_id>/<batch_size>/<file>/<max_layersize>/<max_layercount>', methods=['POST'])
def autoconfig(model_id, batch_size, file, max_layersize, max_layercount):
    K.clear_session()
    model_path = os.path.join(MODEL_DIR, f"{model_id}.h5")

    batch_size = int(batch_size)
    max_layersize = int(max_layersize)
    max_layercount = int(max_layercount)

    if os.path.exists(model_path):
        return jsonify({"error": "Model already found"}), 404
    
    json_file_path = os.path.join(app.config['UPLOAD_FOLDER'], file)
    print("Loading training data from JSON")

    X_batch, y_batch = [], []




    best_loss = float('inf')
    X_batchshape = np.load(json_file_path)[0].shape[1]
    y_batchshape = np.load(json_file_path)[1].shape[1]

    while True:
        strategy = tf.distribute.MirroredStrategy(devices=["/gpu:0", "/gpu:1"])
        K.clear_session()
        layer_count = np.random.randint(1, max_layercount + 1)
        with strategy.scope():
            print('Number of devices: {}'.format(strategy.num_replicas_in_sync))
            model = tf.keras.Sequential()
            for _ in range(layer_count):
                neurons = np.random.randint(1, max_layersize + 1)
                model.add(tf.keras.layers.Dense(neurons, activation='tanh', input_shape=(X_batchshape,)))

            model.add(tf.keras.layers.Dense(y_batchshape, activation='tanh'))  # Output layer
            loss = trainV2async(model=model,batchpath=json_file_path)
            

        if loss < best_loss:
            best_loss = loss
            print(best_loss)
            model.save(model_path)
        del model
        gc.collect()
        K.clear_session()
# Endpoint to get predictions from a specified model
@app.route('/predict/<model_id>', methods=['POST'])
def predict(model_id):
    model_path = os.path.join(MODEL_DIR, f"{model_id}.h5")
    
    if not os.path.exists(model_path):
        return jsonify({"error": "Model not found"}), 404
    
    model = tf.keras.models.load_model(model_path)

    input_data = request.json.get('data')
    batch = np.array(input_data).reshape(1, -1)
    
    predictions = model.predict(batch).tolist()

    return jsonify({"Predictions": predictions}), 200

# Endpoint to get all model IDs
@app.route('/models', methods=['GET'])
def get_models():
    models_list = [f[:-3] for f in os.listdir(MODEL_DIR) if f.endswith('.h5')]
    
    return jsonify({"models": models_list}), 200


def trainV2async(model,batchpath):
    model.save("cache.h5")
    subprocess.run(
    ["python", "app.py"] + [batchpath, "test2"],
    text=True,
    capture_output=True
    )
    with open('w', 'r') as f:
        float_string = f.read()
    return float(float_string)
    


if __name__ == '__main__':
    if len(sys.argv) < 2:
        app.run(host='0.0.0.0', debug=True)
    else:
        try:
            X_batch = np.load(sys.argv[1])[0]
            y_batch = np.load(sys.argv[1])[1]
            strategy = tf.distribute.MirroredStrategy(devices=["/gpu:0", "/gpu:1"])
            with strategy.scope():
                model = tf.keras.models.load_model('cache.h5')
                optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
                model.compile(optimizer=optimizer, loss='mean_squared_error')
                early_stopping = EarlyStopping(monitor='val_loss', patience=25)
                history = model.fit(X_batch, y_batch, epochs=100, batch_size=30000, validation_split=0.2, callbacks=[early_stopping])
            model.save("cache.h5")
            with open('w', 'w') as f:
                f.write(str(history.history['val_loss'].pop()))
            sys.exit()
        except Exception as e:
            print(f"An exception occurred: {e}")



        
        