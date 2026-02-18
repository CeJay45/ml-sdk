from flask import Flask, request, jsonify, Response, send_file # type: ignore
from transformers import AutoModelForCausalLM, AutoTokenizer
import tensorflow as tf
import os
import json
import gc
import numpy as np
import hashlib
import math
import random
from keras import backend as K
from werkzeug.utils import secure_filename
from keras.callbacks import EarlyStopping
from tensorflow.python.client import device_lib
from transformers import glue_convert_examples_to_features
from transformers import TFBertModel, BertTokenizer
from tensorflow.keras.regularizers import l2
from tensorflow.keras.layers import Input, Dense, concatenate
from tensorflow.keras.models import Model
import multiprocessing
import time
import sys
import subprocess
from kerastuner.tuners import BayesianOptimization
import keras_tuner as kt

app = Flask(__name__)
os.environ['CUDA_VISIBLE_DEVICES'] = '0,1'
os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'
app.config['UPLOAD_FOLDER'] = 'uploads'
tf.get_logger().setLevel('ERROR')

# Directory to save models
lossFunc = tf.keras.losses.Huber(delta=0.001)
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


@app.route('/details/<model_id>', methods=['GET'])
def get_model_hyperparameters_endpoint(model_id):
    model_path = MODEL_DIR + f'/{model_id}.h5'
    
    try:
        # Load the saved model
        model = tf.keras.models.load_model(model_path)
        model.compile(optimizer='adam', loss=lossFunc)
        # Extract hyperparameters
        hyperparams = {}
        for layer in model.layers:
            if isinstance(layer, tf.keras.layers.Dense):
                hyperparams[f'dense_{layer.name}_units'] = layer.units
                hyperparams[f'dense_{layer.name}_activation'] = layer.activation.__name__
        
        # Add general model parameters
        hyperparams['input_shape'] = model.input.shape.as_list()
        hyperparams['output_shape'] = model.output.shape.as_list()
        hyperparams['output_shape'] = model.output.shape.as_list()
        hyperparams['output_shape'] = model.output.shape.as_list()
        hyperparams['output_shape'] = model.output.shape.as_list()
        val_loss = model.history.history['val_loss'][-1]
        hyperparams['validation_loss'] = val_loss
        return jsonify(hyperparams)
    
    except Exception as e:
        print(f"Error loading model: {e}")
        return jsonify({"error": "Model not found or unable to load"}), 404


# Endpoint to compile and store a TensorFlow model
@app.route('/model', methods=['POST'])
def create_model():
    data = request.json
    
    model_id = data.get('id')
    layers = data.get('layers', [])
    activation = data.get('activation', 'tanh')
    inputshape = data.get('input_shape', None)

    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Input((inputshape,)))
    for layer in layers:
        model.add(tf.keras.layers.Dense(layer, activation=activation, kernel_regularizer=l2(0.01)))
    model.add(tf.keras.layers.Dense(2, activation='softmax'))
    model.compile(optimizer='adam', loss=lossFunc)
    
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
    

    # Load training data from the specified JSON file
    json_file_path = os.path.join(app.config['UPLOAD_FOLDER'], file)  # Update with your JSON files directory
    print("Loading training data from JSON")

    X_batch = []
    y_batch = []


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



    print("Training model")
    strategy = tf.distribute.MirroredStrategy(devices=["/gpu:0", "/gpu:1"])
    with strategy.scope():
        # Load model within strategy scope
        model = tf.keras.models.load_model(model_path)

        # Define metrics and optimizer within strategy scope
        metrics = [
            lossFunc,
            tf.keras.metrics.SparseCategoricalAccuracy(),
            tf.keras.metrics.AUC()
        ]

        optimizer = tf.keras.optimizers.Adam(learning_rate=0.01)

        # Compile model within strategy scope
        model.compile(
            optimizer=optimizer,
            loss=lossFunc,
            metrics=metrics
        )

    # Fit model outside strategy scope
    history = model.fit(
        X_batch,
        y_batch,
        epochs=40,
        batch_size=batch_size * 2,  # Multiply by number of GPUs
        validation_split=0.2,
        verbose=1,
        callbacks=[
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_sparse_categorical_accuracy',
                factor=0.5,
                patience=10,
                min_lr=1e-6
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor='val_sparse_categorical_accuracy',
                patience=10,
                restore_best_weights=True
            )
        ]
    )
    print("Saving model")
    test_loss, test_accuracy = model.evaluate(X_batch, y_batch)
    print(f'Test accuracy: {test_accuracy}')
    model.save(model_path)

    return jsonify({"message": "Model trained successfully"}), 200



@app.route('/autoconfigV2/<model_id>/<batch_size>/<file>/<max_layersize>/<max_layercount>', methods=['POST'])
def autoconfigV2(model_id, batch_size, file, max_layersize, max_layercount):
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

    with open(json_file_path, 'r') as f:
        for line in f:
            json_object = json.loads(line.strip())
            X_batch.append(json_object['X'])
            y_batch.append(json_object['y'])

    X_batch = np.array(X_batch)
    y_batch = np.array(y_batch)

    
    stop_early = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3)
    strategy = tf.distribute.MirroredStrategy(devices=["/gpu:0", "/gpu:1"])
    with strategy.scope():
        tuner = kt.BayesianOptimization(model_builder,alpha=0.0001, beta=2.6,  objective='val_loss')
        tuner.search(X_batch, y_batch, epochs=16, validation_split=0.2,batch_size=20000, callbacks=[stop_early])
        best_hps=tuner.get_best_hyperparameters(num_trials=30)[0]
        print(best_hps)
        model = tuner.hypermodel.build(best_hps)
        model.save(model_path)
    return

@app.route('/autoconfigV3/<model_id>/<batch_size>/<file>/<max_layersize>/<max_layercount>', methods=['POST'])
def autoconfigV3(model_id, batch_size, file, max_layersize, max_layercount):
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

    with open(json_file_path, 'r') as f:
        for line in f:
            json_object = json.loads(line.strip())
            X_batch.append(json_object['X'])
            y_batch.append(json_object['y'])

    X_batch = np.array(X_batch)
    y_batch = np.array(y_batch)

    best_loss = float('inf')
    while True:
        K.clear_session()
        np.save(arr=X_batch, file="Xcache.npy")
        np.save(arr=y_batch, file="ycache.npy")
        subprocess.run(
        ["python", "app.py"] + ["test", "test2", "test2", "test2", "test2", "test2"],
        text=True,
        capture_output=True
        )

        with open('w', 'r') as f:
            loss = float(f.read())
        print(loss)
        if loss < best_loss:
                
            best_loss = loss
            model_path = os.path.join(MODEL_DIR, f"{model_id}.h5")
            model = tf.keras.models.load_model("cache.h5")
            print("----------")
            print(best_loss)
            print("----------")
            model.save(model_path)


@app.route('/autoconfig/<model_id>/<batch_size>/<file>/<max_layersize>/<max_layercount>', methods=['POST'])
def autoconfig(model_id, batch_size, file, max_layersize, max_layercount):
    K.clear_session()
    model_path = os.path.join(MODEL_DIR, f"/{model_id}.h5")

    batch_size = int(batch_size)
    max_layersize = int(max_layersize)
    max_layercount = int(max_layercount)

    if os.path.exists(model_path):
        return jsonify({"error": "Model already found"}), 404
    
    json_file_path = os.path.join(app.config['UPLOAD_FOLDER'], file)
    print("Loading training data from JSON")

    X_batch, y_batch = [], []

    with open(json_file_path, 'r') as f:
        for line in f:
            json_object = json.loads(line.strip())
            X_batch.append(json_object['X'])
            y_batch.append(json_object['y'])

    X_batch = np.array(X_batch)
    y_batch = np.array(y_batch)

    best_loss = float('inf')
    

    while True:
        strategy = tf.distribute.MirroredStrategy(devices=["/gpu:0", "/gpu:1"])
        K.clear_session()
        layer_count = np.random.randint(1, max_layercount + 1)
        with strategy.scope():
            print('Number of devices: {}'.format(strategy.num_replicas_in_sync))
            model = tf.keras.Sequential()
            model.add(tf.keras.layers.Dense(X_batch.shape[1],activation='tanh', input_shape=(X_batch.shape[1],)))
            
            for _ in range(layer_count):
                neurons = np.random.randint(1, max_layersize + 1)
                model.add(tf.keras.layers.Dense(neurons, activation='tanh'))

            model.add(tf.keras.layers.Dense(y_batch.shape[1], activation='tanh'))  # Output layer
            loss = trainV2(model=model, X_batch=X_batch, y_batch=y_batch)
            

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


@app.route('/sha', methods=['Get'])
def sha():

    strategy = tf.distribute.MirroredStrategy(devices=["/gpu:0", "/gpu:1"])
    with strategy.scope():
        model = tf.keras.Sequential()
        model.add(tf.keras.layers.Input((256,)))
        for i in range(25):
            model.add(tf.keras.layers.Dense(2048, kernel_regularizer=l2(0.05), activation="relu"))
        model.add(tf.keras.layers.Dense(256, activation="relu"))
        optimizer = tf.keras.optimizers.Adam(learning_rate=((1 + math.sqrt(5)) / 2)*0.01)
        while True:
            X_batch = []
            y_batch = []
            print("loading Hashes...")
            for i in range(300100):
                step = bit_array_to_sha256_bit_array()
                X_batch.append(data_to_bit_array(step[0]))
                y_batch.append(data_to_bit_array(step[1]))

            X_batch = np.array(X_batch)
            y_batch = np.array(y_batch)

            print(X_batch.shape)
            print(y_batch.shape)

            model.compile(optimizer=optimizer, loss='mse', metrics=['accuracy'])
            model.fit(X_batch, y_batch, epochs=15, batch_size=30000, validation_split=0.2)
            model.save("shate.h5")
            
@app.route('/llm/init', methods=['Post'])
def LlmINIT():
    LlmModel = TFBertModel.from_pretrained("bert-base-uncased")
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")


@app.route('/llm/predict', methods=['Post'])
def LLMPred():
    data = request.json
    text = data.get('text')
    
    if not text:
        return jsonify({"error": "Text is required"}), 400
    
    predicted_class, probs = predict(text)
    
    result = {
        'predicted_class': str(predicted_class),
        'probabilities': [float(p) for p in probs]
    }
    
    return jsonify(result), 200


def predict(text):
    model = TFBertModel.from_pretrained("bert-base-uncased")
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    # Tokenize the input text
    inputs = tokenizer(text, return_tensors="tf", truncation=True, padding=True)
    
    # Make predictions
    outputs = model(inputs["input_ids"], attention_mask=inputs["attention_mask"])
    
    # Get probabilities
    probs = tf.nn.softmax(outputs.logits, axis=-1)
    
    # Get top class
    predicted_class = tf.argmax(probs, axis=-1).numpy()[0]
    
    return predicted_class, probs.numpy()


def bit_array_to_sha256_bit_array():

    # Generate 256 bits of random data
    random_data = os.urandom(32)
    
    # Create a SHA256 hash object
    sha256_hash = hashlib.sha256()
    
    # Update the hash object with the random data
    sha256_hash.update(random_data)
    
    # Get the hexafloat representation of the hash
    hash_bytes = sha256_hash.digest()

    return  [hash_bytes, random_data]

def data_to_bit_array(data):
    return [byte >> i & 1 for byte in data for i in range(8)]




def trainV2(model, X_batch, y_batch):
    np.save(arr=X_batch, file="Xcache.npy")
    np.save(arr=y_batch, file="ycache.npy")
    model.save("cache.h5")
    subprocess.run(
    ["python", "app.py"] + ["test", "test2"],
    text=True,
    capture_output=True
    )
    with open('w', 'r') as f:
        float_string = f.read()
    return float(float_string)
   

def model_builder(hp):
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Dense(2495, activation='tanh', input_shape=(2495,)))
    hp_units = [hp.Int('units0', min_value=-4096, max_value=4096, step=256), hp.Int('units1', min_value=-4096, max_value=4096, step=256), hp.Int('units2', min_value=-4096, max_value=4096, step=256), hp.Int('units3', min_value=-4096, max_value=4096, step=256), hp.Int('units4', min_value=-4096, max_value=4096, step=256), hp.Int('units5', min_value=-4096, max_value=4096, step=256), hp.Int('units6', min_value=-4096, max_value=4096, step=256), hp.Int('units7', min_value=-4096, max_value=4096, step=256), hp.Int('units8', min_value=-4096, max_value=4096, step=256) ]
    for layer in hp_units:
        if(layer > 0):
            model.add(tf.keras.layers.Dense(layer, activation='tanh'))
            
    model.add(tf.keras.layers.Dense(5, activation='tanh'))

    hp_learning_rate = hp.Choice('learning_rate', values=[1e-2, 1e-3, 1e-4])

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=hp_learning_rate),
                  loss=lossFunc
    )

    return model





if __name__ == '__main__':
    if len(sys.argv) < 2:
        app.run(host='0.0.0.0')
    elif len(sys.argv) > 5:
        try:
            X_batch = np.load('Xcache.npy')
            y_batch = np.load('ycache.npy')
            strategy = tf.distribute.MirroredStrategy(devices=["/gpu:0", "/gpu:1"])
            with strategy.scope():
                model = tf.keras.models.load_model('cache.h5')
                optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
                model.compile(optimizer=optimizer, loss=lossFunc)
                early_stopping = EarlyStopping(monitor='val_loss', patience=25)
                history = model.fit(X_batch, y_batch, epochs=100, batch_size=30000, validation_split=0.2, callbacks=[early_stopping])
            model.save("cache.h5")
            with open('w', 'w') as f:
                f.write(str(history.history['val_loss'].pop()))
            sys.exit()
        except Exception as e:
            print(f"An exception occurred: {e}")
    else:
        cwd = os.getcwd()
        print(f"Current Working Directory: {cwd}")
        with open('w', 'w') as f:
            f.write(str(cwd))
        X_batch = np.load('Xcache.npy')
        y_batch = np.load('ycache.npy')
        stop_early = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3)
        strategy = tf.distribute.MirroredStrategy(devices=["/gpu:0", "/gpu:1"])
        with strategy.scope():
            tuner = kt.BayesianOptimization(model_builder,alpha=0.0001, beta=2.6, distribution_strategy=strategy, objective='val_loss')
            tuner.search(X_batch, y_batch, epochs=16, validation_split=0.2,batch_size=20000, callbacks=[stop_early])
            best_model = tuner.get_best_models(num_models=1)[0]
            loss = best_model.evaluate(X_batch, y_batch)
            model = tuner.hypermodel.build(best_model)
            with open('w', 'w') as f:
                f.write(str(loss))
            model.save("cache.h5")
            sys.exit()