from flask import Flask, render_template, request, jsonify, send_file
import numpy as np
import pandas as pd
import pickle
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import os
from werkzeug.utils import secure_filename
import json
from datetime import datetime
import io
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.units import inch

# ============================================================================
# CUSTOM QUANTUM-INSPIRED LAYERS
# ============================================================================

class QuantumInspiredEncoding(layers.Layer):
    def __init__(self, encoding_dim, **kwargs):
        super(QuantumInspiredEncoding, self).__init__(**kwargs)
        self.encoding_dim = encoding_dim
    
    def build(self, input_shape):
        self.phase_weights = self.add_weight(
            shape=(input_shape[-1], self.encoding_dim),
            initializer='glorot_uniform',
            trainable=True,
            name='phase_weights'
        )
        self.amplitude_weights = self.add_weight(
            shape=(input_shape[-1], self.encoding_dim),
            initializer='glorot_uniform',
            trainable=True,
            name='amplitude_weights'
        )
        super(QuantumInspiredEncoding, self).build(input_shape)
    
    def call(self, inputs):
        normalized = tf.nn.l2_normalize(inputs, axis=-1)
        phase = tf.matmul(normalized, self.phase_weights)
        amplitude = tf.matmul(inputs, self.amplitude_weights)
        phase_encoded = tf.cos(phase) * amplitude
        return phase_encoded
    
    def get_config(self):
        config = super(QuantumInspiredEncoding, self).get_config()
        config.update({"encoding_dim": self.encoding_dim})
        return config

class QuantumRotationLayer(layers.Layer):
    def __init__(self, units, **kwargs):
        super(QuantumRotationLayer, self).__init__(**kwargs)
        self.units = units
    
    def build(self, input_shape):
        self.theta = self.add_weight(
            shape=(input_shape[-1], self.units),
            initializer='random_uniform',
            trainable=True,
            name='rotation_theta'
        )
        self.phi = self.add_weight(
            shape=(input_shape[-1], self.units),
            initializer='random_uniform',
            trainable=True,
            name='rotation_phi'
        )
        super(QuantumRotationLayer, self).build(input_shape)
    
    def call(self, inputs):
        rx = tf.cos(tf.matmul(inputs, self.theta))
        ry = tf.sin(tf.matmul(inputs, self.phi))
        rotated = rx * ry
        return rotated
    
    def get_config(self):
        config = super(QuantumRotationLayer, self).get_config()
        config.update({"units": self.units})
        return config

class EntanglementLayer(layers.Layer):
    def __init__(self, **kwargs):
        super(EntanglementLayer, self).__init__(**kwargs)
    
    def build(self, input_shape):
        self.entangle_weights = self.add_weight(
            shape=(input_shape[-1], input_shape[-1]),
            initializer='orthogonal',
            trainable=True,
            name='entangle_weights'
        )
        super(EntanglementLayer, self).build(input_shape)
    
    def call(self, inputs):
        entangled = tf.matmul(inputs, self.entangle_weights)
        entangled = tf.nn.tanh(entangled)
        return inputs + 0.1 * entangled
    
    def get_config(self):
        config = super(EntanglementLayer, self).get_config()
        return config

# ============================================================================
# FLASK APP INITIALIZATION
# ============================================================================

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

print("Loading models and artifacts...")
model = keras.models.load_model('models/quantum_inspired_model.h5', 
                                 custom_objects={
                                     'QuantumInspiredEncoding': QuantumInspiredEncoding,
                                     'QuantumRotationLayer': QuantumRotationLayer,
                                     'EntanglementLayer': EntanglementLayer
                                 })

with open('models/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

gene_names = np.load('models/gene_names.npy', allow_pickle=True)
shap_importance = pd.read_csv('models/shap_importance.csv')
top_gene_indices = np.load('models/top_gene_indices.npy')

print(f"Model loaded: {model.input_shape}")
print(f"Gene names: {len(gene_names)}")
print(f"Top gene indices: {len(top_gene_indices)}")

ALLOWED_EXTENSIONS = {'csv'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# ============================================================================
# COUNTERFACTUAL GENERATION (FIXED)
# ============================================================================

def generate_counterfactual(sample, target_class, current_class, max_iterations=300, lr=0.5):
    """Generate counterfactual explanation"""
    
    # If already at target, show what WOULD need to change
    if current_class == target_class:
        # Flip target to opposite class to show what keeps it in current class
        opposite_target = 1 - target_class
        counterfactual = sample.copy().astype(np.float32)
        original = sample.copy().astype(np.float32)
        
        best_counterfactual = counterfactual.copy()
        best_distance = float('inf')
        
        for iteration in range(max_iterations):
            with tf.GradientTape() as tape:
                cf_input = tf.Variable(counterfactual.reshape(1, -1), dtype=tf.float32)
                prediction = model(cf_input, training=False)[0, 0]
                
                if opposite_target == 1:
                    classification_loss = -tf.math.log(prediction + 1e-10)
                else:
                    classification_loss = -tf.math.log(1 - prediction + 1e-10)
                
                distance = tf.reduce_sum(tf.square(cf_input - original))
                total_loss = classification_loss + 0.005 * distance
            
            gradients = tape.gradient(total_loss, cf_input)
            
            if gradients is not None:
                counterfactual -= lr * gradients.numpy()[0]
                counterfactual = np.clip(counterfactual, 2.0, 15.0)
            
            current_pred = model.predict(counterfactual.reshape(1, -1), verbose=0)[0, 0]
            current_cf_class = 1 if current_pred >= 0.5 else 0
            
            current_distance = np.sum((counterfactual - original) ** 2)
            if current_cf_class == opposite_target and current_distance < best_distance:
                best_counterfactual = counterfactual.copy()
                best_distance = current_distance
            
            if current_cf_class == opposite_target and iteration > 50:
                break
        
        if best_distance < float('inf'):
            counterfactual = best_counterfactual
        
        message = f"To flip from {['Non-Tumor', 'Tumor'][current_class]} to {['Non-Tumor', 'Tumor'][opposite_target]}"
        actual_target = opposite_target
        
    else:
        # Normal counterfactual generation
        counterfactual = sample.copy().astype(np.float32)
        original = sample.copy().astype(np.float32)
        
        best_counterfactual = counterfactual.copy()
        best_distance = float('inf')
        
        for iteration in range(max_iterations):
            with tf.GradientTape() as tape:
                cf_input = tf.Variable(counterfactual.reshape(1, -1), dtype=tf.float32)
                prediction = model(cf_input, training=False)[0, 0]
                
                if target_class == 1:
                    classification_loss = -tf.math.log(prediction + 1e-10)
                else:
                    classification_loss = -tf.math.log(1 - prediction + 1e-10)
                
                distance = tf.reduce_sum(tf.square(cf_input - original))
                total_loss = classification_loss + 0.005 * distance
            
            gradients = tape.gradient(total_loss, cf_input)
            
            if gradients is not None:
                counterfactual -= lr * gradients.numpy()[0]
                counterfactual = np.clip(counterfactual, 2.0, 15.0)
            
            current_pred = model.predict(counterfactual.reshape(1, -1), verbose=0)[0, 0]
            current_cf_class = 1 if current_pred >= 0.5 else 0
            
            current_distance = np.sum((counterfactual - original) ** 2)
            if current_cf_class == target_class and current_distance < best_distance:
                best_counterfactual = counterfactual.copy()
                best_distance = current_distance
            
            if current_cf_class == target_class and iteration > 50:
                break
        
        if best_distance < float('inf'):
            counterfactual = best_counterfactual
        
        message = f"To flip from {['Non-Tumor', 'Tumor'][current_class]} to {['Non-Tumor', 'Tumor'][target_class]}"
        actual_target = target_class
    
    changes = counterfactual - original
    
    # Get ALL gene changes (not just top SHAP genes)
    gene_changes = []
    for i in range(len(gene_names)):
        if abs(changes[i]) > 0.05:  # Meaningful threshold
            gene_changes.append({
                'gene': str(gene_names[i]),
                'gene_index': int(i),
                'original': float(original[i]),
                'counterfactual': float(counterfactual[i]),
                'change': float(changes[i]),
                'percent_change': float((changes[i] / original[i]) * 100) if abs(original[i]) > 0.01 else 0,
                'abs_change': float(abs(changes[i]))
            })
    
    gene_changes.sort(key=lambda x: x['abs_change'], reverse=True)
    
    cf_pred = model.predict(counterfactual.reshape(1, -1), verbose=0)[0, 0]
    original_pred = model.predict(original.reshape(1, -1), verbose=0)[0, 0]
    
    achieved_class = 1 if cf_pred >= 0.5 else 0
    
    # Add top 20 even if small changes
    if len(gene_changes) < 20:
        all_changes = []
        for i in range(len(gene_names)):
            all_changes.append({
                'gene': str(gene_names[i]),
                'gene_index': int(i),
                'original': float(original[i]),
                'counterfactual': float(counterfactual[i]),
                'change': float(changes[i]),
                'percent_change': float((changes[i] / original[i]) * 100) if abs(original[i]) > 0.01 else 0,
                'abs_change': float(abs(changes[i]))
            })
        all_changes.sort(key=lambda x: x['abs_change'], reverse=True)
        gene_changes = all_changes[:20]
    
    return {
        'original_prediction': float(original_pred),
        'counterfactual_prediction': float(cf_pred),
        'target_achieved': achieved_class == actual_target,
        'iterations': iteration + 1,
        'gene_changes': gene_changes[:20],
        'total_genes_changed': len([g for g in gene_changes if abs(g['change']) > 0.05]),
        'average_change': float(np.mean([abs(g['change']) for g in gene_changes[:10]])) if gene_changes else 0,
        'message': message
    }

# ============================================================================
# ROUTES
# ============================================================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload')
def upload():
    return render_template('upload.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file format. Please upload CSV'}), 400
    
    try:
        df = pd.read_csv(file)
        
        # Parse CSV format
        if 'gene_id' in df.columns and 'expression_value' in df.columns:
            # Format: gene_id, expression_value
            sample_dict = dict(zip(df['gene_id'], df['expression_value']))
            sample_data = np.array([sample_dict.get(str(g), np.nan) for g in gene_names])
            
            if np.isnan(sample_data).any():
                missing_count = np.isnan(sample_data).sum()
                return jsonify({'error': f'Missing {missing_count} genes in uploaded file'}), 400
            
        elif len(df.columns) == len(gene_names):
            # Format: All genes as columns
            sample_data = df.iloc[0].values
        else:
            return jsonify({'error': f'Expected {len(gene_names)} genes, got {len(df.columns)}'}), 400
        
        # Ensure correct shape and type
        sample_data = sample_data.astype(np.float32).reshape(1, -1)
        
        print(f"Sample shape: {sample_data.shape}")
        print(f"Sample range: [{sample_data.min():.2f}, {sample_data.max():.2f}]")
        
        # Predict
        prediction_proba = float(model.predict(sample_data, verbose=0)[0, 0])
        prediction_class = 1 if prediction_proba >= 0.5 else 0
        prediction_label = "Tumor (HCC)" if prediction_class == 1 else "Non-Tumor (Normal)"
        
        print(f"Prediction: {prediction_label} ({prediction_proba:.4f})")
        
        # SHAP genes
        top_genes_list = shap_importance.head(10).to_dict('records')
        
        # Counterfactual
        target_class = 0 if prediction_class == 1 else 1
        counterfactual_result = generate_counterfactual(
            sample_data[0], 
            target_class, 
            prediction_class
        )
        
        sample_id = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        result = {
            'sample_id': sample_id,
            'prediction': prediction_label,
            'prediction_class': int(prediction_class),
            'confidence': float(prediction_proba) if prediction_class == 1 else float(1 - prediction_proba),
            'probability_tumor': float(prediction_proba),
            'probability_nontumor': float(1 - prediction_proba),
            'top_genes': top_genes_list,
            'counterfactual': counterfactual_result,
            'timestamp': datetime.now().isoformat()
        }
        
        os.makedirs('results', exist_ok=True)
        with open(f'results/{sample_id}.json', 'w') as f:
            json.dump(result, f, indent=2)
        
        return jsonify(result)
    
    except Exception as e:
        import traceback
        print(f"Error: {str(e)}")
        print(traceback.format_exc())
        return jsonify({'error': f'Processing failed: {str(e)}'}), 500

@app.route('/results/<sample_id>')
def results(sample_id):
    try:
        with open(f'results/{sample_id}.json', 'r') as f:
            result = json.load(f)
        
        return render_template('results.html', result=result)
    
    except FileNotFoundError:
        return "Sample not found", 404

@app.route('/explainability/<sample_id>')
def explainability(sample_id):
    try:
        with open(f'results/{sample_id}.json', 'r') as f:
            result = json.load(f)
        
        return render_template('explainability.html', result=result)
    
    except FileNotFoundError:
        return "Sample not found", 404

@app.route('/download_report/<sample_id>')
def download_report(sample_id):
    try:
        with open(f'results/{sample_id}.json', 'r') as f:
            result = json.load(f)
        
        buffer = io.BytesIO()
        p = canvas.Canvas(buffer, pagesize=letter)
        width, height = letter
        
        p.setFont("Helvetica-Bold", 20)
        p.drawString(1*inch, height - 1*inch, "HCC Prediction Report")
        
        p.setFont("Helvetica", 12)
        y = height - 1.5*inch
        
        p.drawString(1*inch, y, f"Sample ID: {result['sample_id']}")
        y -= 0.3*inch
        p.drawString(1*inch, y, f"Timestamp: {result['timestamp']}")
        y -= 0.5*inch
        
        p.setFont("Helvetica-Bold", 14)
        p.drawString(1*inch, y, "Prediction Result:")
        y -= 0.3*inch
        
        p.setFont("Helvetica", 12)
        p.drawString(1*inch, y, f"Classification: {result['prediction']}")
        y -= 0.3*inch
        p.drawString(1*inch, y, f"Confidence: {result['confidence']*100:.2f}%")
        y -= 0.5*inch
        
        p.setFont("Helvetica-Bold", 14)
        p.drawString(1*inch, y, "Top 10 Important Genes (SHAP):")
        y -= 0.3*inch
        
        p.setFont("Helvetica", 10)
        for i, gene in enumerate(result['top_genes'], 1):
            p.drawString(1*inch, y, f"{i}. {gene['Gene']} (SHAP: {gene['Mean_SHAP']:.4f})")
            y -= 0.2*inch
            if y < 2*inch:
                p.showPage()
                y = height - 1*inch
        
        y -= 0.3*inch
        if y < 2*inch:
            p.showPage()
            y = height - 1*inch
            
        p.setFont("Helvetica-Bold", 14)
        p.drawString(1*inch, y, "Counterfactual Explanation:")
        y -= 0.3*inch
        
        p.setFont("Helvetica", 10)
        cf = result['counterfactual']
        p.drawString(1*inch, y, f"Target Achieved: {cf['target_achieved']}")
        y -= 0.2*inch
        p.drawString(1*inch, y, f"Iterations: {cf['iterations']}")
        y -= 0.2*inch
        p.drawString(1*inch, y, f"Genes Changed: {cf.get('total_genes_changed', len(cf['gene_changes']))}")
        y -= 0.3*inch
        
        p.drawString(1*inch, y, "Top Gene Changes:")
        y -= 0.2*inch
        
        for i, change in enumerate(cf['gene_changes'][:10], 1):
            if y < 1.5*inch:
                p.showPage()
                y = height - 1*inch
            p.drawString(1*inch, y, f"{i}. {change['gene']}: {change['change']:+.3f} ({change['percent_change']:+.1f}%)")
            y -= 0.2*inch
        
        p.showPage()
        p.save()
        
        buffer.seek(0)
        return send_file(buffer, as_attachment=True, download_name=f'report_{sample_id}.pdf', mimetype='application/pdf')
    
    except Exception as e:
        return f"Error generating report: {str(e)}", 500

@app.route('/api/stats')
def api_stats():
    results_dir = 'results'
    if not os.path.exists(results_dir):
        return jsonify({'total_predictions': 0, 'tumor_count': 0, 'nontumor_count': 0})
    
    files = [f for f in os.listdir(results_dir) if f.endswith('.json')]
    
    tumor_count = 0
    nontumor_count = 0
    
    for file in files:
        with open(os.path.join(results_dir, file), 'r') as f:
            data = json.load(f)
            if data['prediction_class'] == 1:
                tumor_count += 1
            else:
                nontumor_count += 1
    
    return jsonify({
        'total_predictions': len(files),
        'tumor_count': tumor_count,
        'nontumor_count': nontumor_count,
        'model_accuracy': 0.9796
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)