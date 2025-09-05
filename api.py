from flask import Flask, jsonify, request
from flask_cors import CORS
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2
from tensorflow.keras.models import load_model, clone_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.datasets import mnist
import tensorflow as tf
import pickle
import random
import os
import io
import base64
from PIL import Image
import uuid
from datetime import datetime, timedelta
import threading
import time
from collections import defaultdict, deque
import json

app = Flask(__name__)
CORS(app)

class MNISTCaptchaGenerator:
    def __init__(self):
        # Cargar dataset MNIST para generar captchas
        (self.x_train, self.y_train), (self.x_test, self.y_test) = mnist.load_data()
        print(f"Dataset MNIST cargado: {len(self.x_train)} imágenes de entrenamiento")
        
    def generate_single_digit(self, digit=None):
        """Genera una imagen de un solo dígito del MNIST"""
        if digit is None:
            digit = random.randint(0, 9)
        
        # Buscar imágenes del dígito especificado
        train_indices = np.where(self.y_train == digit)[0]
        test_indices = np.where(self.y_test == digit)[0]
        
        # Elegir aleatoriamente de train o test
        if len(train_indices) > 0 and (len(test_indices) == 0 or random.random() < 0.8):
            idx = random.choice(train_indices)
            image = self.x_train[idx].copy()
        elif len(test_indices) > 0:
            idx = random.choice(test_indices)
            image = self.x_test[idx].copy()
        else:
            # Fallback: crear imagen en blanco
            image = np.zeros((28, 28), dtype=np.uint8)
            
        return image, digit
    
    def create_captcha_image(self, num_digits=4, width=280, height=100):
        """Crea una imagen CAPTCHA con múltiples dígitos"""
        # Crear lienzo en blanco
        captcha = np.zeros((height, width), dtype=np.uint8)
        
        # Información de los dígitos generados
        true_digits = []
        digit_positions = []
        
        # Calcular espaciado
        digit_width = width // num_digits
        margin = 10
        
        for i in range(num_digits):
            # Generar dígito aleatorio
            digit_img, digit_value = self.generate_single_digit()
            true_digits.append(digit_value)
            
            # Calcular posición
            start_x = i * digit_width + margin
            
            # Redimensionar el dígito (ligeramente más grande)
            scale_factor = random.uniform(2.0, 2.5)  # Hacer los dígitos más grandes
            new_size = int(28 * scale_factor)
            digit_resized = cv2.resize(digit_img, (new_size, new_size))
            
            # Centrar verticalmente
            y_offset = (height - new_size) // 2
            y_offset += random.randint(-10, 10)  # Pequeña variación vertical
            
            # Asegurar que no se salga de los bordes
            y_offset = max(0, min(y_offset, height - new_size))
            x_end = min(start_x + new_size, width)
            y_end = min(y_offset + new_size, height)
            
            # Colocar el dígito en el CAPTCHA
            actual_w = x_end - start_x
            actual_h = y_end - y_offset
            
            if actual_w > 0 and actual_h > 0:
                captcha[y_offset:y_end, start_x:x_end] = digit_resized[:actual_h, :actual_w]
                digit_positions.append((start_x, y_offset, actual_w, actual_h))
        
        # Añadir ruido y distorsiones
        captcha = self.add_captcha_effects(captcha)
        
        return captcha, true_digits, digit_positions
    
    def add_captcha_effects(self, image):
        """Añade efectos típicos de CAPTCHA"""
        result = image.copy()
        
        # 1. Ruido gaussiano
        noise = np.random.normal(0, 20, image.shape).astype(np.int16)
        result = np.clip(result.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        # 2. Líneas de interferencia
        h, w = result.shape
        for _ in range(random.randint(2, 4)):
            x1, y1 = random.randint(0, w-1), random.randint(0, h-1)
            x2, y2 = random.randint(0, w-1), random.randint(0, h-1)
            thickness = random.randint(1, 3)
            cv2.line(result, (x1, y1), (x2, y2), 128, thickness)
        
        # 3. Puntos aleatorios
        for _ in range(random.randint(10, 30)):
            x, y = random.randint(0, w-1), random.randint(0, h-1)
            result[y, x] = random.randint(0, 255)
        
        return result
    
    def segment_digits(self, captcha, positions):
        """Segmenta los dígitos individuales del CAPTCHA"""
        digits = []
        
        for x, y, w, h in positions:
            # Extraer la región del dígito
            digit_region = captcha[y:y+h, x:x+w]
            
            if digit_region.size > 0:
                # Redimensionar a 28x28 (tamaño original de MNIST)
                digit_28x28 = cv2.resize(digit_region, (28, 28))
                digits.append(digit_28x28)
        
        return digits

class ContinuousLearningSystem:
    def __init__(self, model_path='mi_modelo.h5', feedback_buffer_size=1000):
        self.model_path = model_path
        self.feedback_buffer_size = feedback_buffer_size
        
        # Buffer para almacenar ejemplos de entrenamiento
        self.feedback_buffer = deque(maxlen=feedback_buffer_size)
        self.error_buffer = deque(maxlen=500)  # Buffer específico para errores
        
        # Métricas de rendimiento
        self.performance_metrics = {
            'total_predictions': 0,
            'correct_predictions': 0,
            'recent_accuracy': deque(maxlen=100),
            'error_patterns': defaultdict(int),
            'confidence_threshold': 0.8
        }
        
        # Control de reentrenamiento
        self.retrain_threshold = 50  # Número de errores antes de reentrenar
        self.last_retrain = datetime.now()
        self.min_retrain_interval = timedelta(minutes=30)  # Mínimo tiempo entre entrenamientos
        
        # Cargar modelo
        self.load_model()
        
        # Hilo para reentrenamiento automático
        self.training_thread = None
        self.is_training = False
        
        # Archivo para persistir feedback
        self.feedback_file = 'feedback_data.pkl'
        self.load_feedback_data()
        
    def load_model(self):
        """Cargar modelo principal"""
        try:
            self.model = load_model(self.model_path)
            print(f"Modelo cargado desde: {self.model_path}")
        except Exception as e:
            print(f"Error cargando modelo: {e}")
            self.model = None
    
    def save_feedback_data(self):
        """Persistir datos de feedback"""
        try:
            feedback_data = {
                'feedback_buffer': list(self.feedback_buffer),
                'error_buffer': list(self.error_buffer),
                'performance_metrics': {
                    'total_predictions': self.performance_metrics['total_predictions'],
                    'correct_predictions': self.performance_metrics['correct_predictions'],
                    'recent_accuracy': list(self.performance_metrics['recent_accuracy']),
                    'error_patterns': dict(self.performance_metrics['error_patterns']),
                    'confidence_threshold': self.performance_metrics['confidence_threshold']
                }
            }
            with open(self.feedback_file, 'wb') as f:
                pickle.dump(feedback_data, f)
            print(f"Datos de feedback guardados: {len(self.feedback_buffer)} ejemplos")
        except Exception as e:
            print(f"Error guardando feedback: {e}")
    
    def load_feedback_data(self):
        """Cargar datos de feedback persistidos"""
        try:
            if os.path.exists(self.feedback_file):
                with open(self.feedback_file, 'rb') as f:
                    data = pickle.load(f)
                
                self.feedback_buffer.extend(data.get('feedback_buffer', []))
                self.error_buffer.extend(data.get('error_buffer', []))
                
                metrics = data.get('performance_metrics', {})
                self.performance_metrics.update(metrics)
                self.performance_metrics['recent_accuracy'] = deque(
                    metrics.get('recent_accuracy', []), maxlen=100
                )
                self.performance_metrics['error_patterns'] = defaultdict(
                    int, metrics.get('error_patterns', {})
                )
                
                print(f"Datos de feedback cargados: {len(self.feedback_buffer)} ejemplos")
        except Exception as e:
            print(f"No se pudieron cargar datos previos: {e}")
    
    def add_feedback(self, image, true_label, predicted_label, confidence, is_correct):
        """Agregar feedback del usuario o sistema"""
        feedback_entry = {
            'image': image,  # Array numpy 28x28
            'true_label': int(true_label),
            'predicted_label': int(predicted_label),
            'confidence': float(confidence),
            'is_correct': bool(is_correct),
            'timestamp': datetime.now().isoformat(),
            'error_type': self._classify_error_type(true_label, predicted_label, confidence)
        }
        
        # Agregar al buffer principal
        self.feedback_buffer.append(feedback_entry)
        
        # Si es un error, agregar al buffer de errores
        if not is_correct:
            self.error_buffer.append(feedback_entry)
            self.performance_metrics['error_patterns'][feedback_entry['error_type']] += 1
        
        # Actualizar métricas
        self.performance_metrics['total_predictions'] += 1
        if is_correct:
            self.performance_metrics['correct_predictions'] += 1
        
        # Calcular precisión reciente
        recent_accuracy = float(is_correct)
        self.performance_metrics['recent_accuracy'].append(recent_accuracy)
        
        # Guardar datos
        self.save_feedback_data()
        
        # Verificar si necesita reentrenamiento
        self._check_retrain_trigger()
        
        print(f"Feedback agregado: {true_label}→{predicted_label}, "
              f"Correcto: {is_correct}, Confianza: {confidence:.3f}")
    
    def _classify_error_type(self, true_label, predicted_label, confidence):
        """Clasificar el tipo de error"""
        if confidence > 0.9:
            return "high_confidence_error"
        elif confidence > 0.7:
            return "medium_confidence_error"
        elif confidence > 0.5:
            return "low_confidence_error"
        else:
            return "very_low_confidence_error"
    
    def _check_retrain_trigger(self):
        """Verificar si debe activar reentrenamiento automático"""
        current_time = datetime.now()
        
        # Condiciones para reentrenamiento
        should_retrain = (
            len(self.error_buffer) >= self.retrain_threshold and
            (current_time - self.last_retrain) > self.min_retrain_interval and
            not self.is_training and
            len(self.feedback_buffer) >= 100  # Mínimo de ejemplos
        )
        
        if should_retrain:
            print(f"Activando reentrenamiento automático: {len(self.error_buffer)} errores acumulados")
            self.trigger_retraining()
    
    def trigger_retraining(self):
        """Activar reentrenamiento en hilo separado"""
        if self.is_training:
            print("Reentrenamiento ya en progreso...")
            return False
        
        self.training_thread = threading.Thread(target=self._retrain_model)
        self.training_thread.start()
        return True
    
    def _retrain_model(self):
        """Proceso de reentrenamiento del modelo"""
        try:
            self.is_training = True
            print("Iniciando reentrenamiento del modelo...")
            
            # Preparar datos de entrenamiento
            X_feedback, y_feedback = self._prepare_feedback_data()
            
            if len(X_feedback) < 50:
                print("Insuficientes datos para reentrenamiento")
                return
            
            # Crear copia del modelo para reentrenamiento
            retrain_model = clone_model(self.model)
            retrain_model.compile(
                optimizer=Adam(learning_rate=0.0001),  # Learning rate más bajo
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )
            
            # Transferir pesos
            retrain_model.set_weights(self.model.get_weights())
            
            # Entrenar con datos de feedback
            print(f"Entrenando con {len(X_feedback)} ejemplos de feedback...")
            
            # Dar más peso a los errores
            sample_weights = np.array([
                3.0 if not entry['is_correct'] else 1.0 
                for entry in list(self.feedback_buffer)[-len(X_feedback):]
            ])
            
            history = retrain_model.fit(
                X_feedback, y_feedback,
                sample_weight=sample_weights,
                epochs=10,
                batch_size=32,
                validation_split=0.2,
                callbacks=[EarlyStopping(patience=3, restore_best_weights=True)],
                verbose=1
            )
            
            # Validar mejora del modelo
            if self._validate_model_improvement(retrain_model):
                # Guardar backup del modelo anterior
                backup_path = f"{self.model_path}.backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.h5"
                self.model.save(backup_path)
                
                # Actualizar modelo principal
                self.model = retrain_model
                self.model.save(self.model_path)
                
                # Limpiar buffer de errores
                self.error_buffer.clear()
                self.last_retrain = datetime.now()
                
                print("Modelo reentrenado y actualizado exitosamente")
                
                # Ajustar umbral de confianza basado en rendimiento
                self._adjust_confidence_threshold()
                
            else:
                print("El modelo reentrenado no mostró mejoras, manteniendo original")
                
        except Exception as e:
            print(f"Error durante reentrenamiento: {e}")
        finally:
            self.is_training = False
    
    def _prepare_feedback_data(self):
        """Preparar datos de feedback para entrenamiento"""
        if not self.feedback_buffer:
            return np.array([]), np.array([])
        
        # Convertir feedback a arrays de entrenamiento
        images = []
        labels = []
        
        for entry in self.feedback_buffer:
            # Normalizar imagen
            image = entry['image'].astype('float32') / 255.0
            image = image.reshape(28, 28, 1)
            
            images.append(image)
            labels.append(entry['true_label'])
        
        return np.array(images), np.array(labels)
    
    def _validate_model_improvement(self, new_model):
        """Validar que el nuevo modelo es mejor que el anterior"""
        if not self.feedback_buffer:
            return False
        
        # Usar últimos ejemplos para validación
        X_val, y_val = self._prepare_feedback_data()
        
        if len(X_val) < 20:
            return False
        
        # Evaluar modelo original
        old_scores = self.model.evaluate(X_val, y_val, verbose=0)
        old_accuracy = old_scores[1]
        
        # Evaluar nuevo modelo
        new_scores = new_model.evaluate(X_val, y_val, verbose=0)
        new_accuracy = new_scores[1]
        
        improvement = new_accuracy - old_accuracy
        print(f"Precisión anterior: {old_accuracy:.3f}, Nueva: {new_accuracy:.3f}, "
              f"Mejora: {improvement:.3f}")
        
        # Considerar mejora significativa si es mayor al 2%
        return improvement > 0.02
    
    def _adjust_confidence_threshold(self):
        """Ajustar umbral de confianza basado en rendimiento reciente"""
        if len(self.performance_metrics['recent_accuracy']) < 50:
            return
        
        recent_acc = np.mean(list(self.performance_metrics['recent_accuracy']))
        
        if recent_acc > 0.9:
            # Si la precisión es alta, podemos ser más conservadores
            self.performance_metrics['confidence_threshold'] = min(0.9, 
                self.performance_metrics['confidence_threshold'] + 0.05)
        elif recent_acc < 0.7:
            # Si la precisión es baja, ser menos estrictos
            self.performance_metrics['confidence_threshold'] = max(0.5, 
                self.performance_metrics['confidence_threshold'] - 0.05)
        
        print(f"Umbral de confianza ajustado: {self.performance_metrics['confidence_threshold']:.2f}")
    
    def get_performance_report(self):
        """Generar reporte de rendimiento"""
        total = self.performance_metrics['total_predictions']
        correct = self.performance_metrics['correct_predictions']
        
        overall_accuracy = correct / total if total > 0 else 0
        recent_accuracy = np.mean(list(self.performance_metrics['recent_accuracy'])) if self.performance_metrics['recent_accuracy'] else 0
        
        return {
            'overall_accuracy': overall_accuracy,
            'recent_accuracy': recent_accuracy,
            'total_predictions': total,
            'correct_predictions': correct,
            'feedback_examples': len(self.feedback_buffer),
            'error_examples': len(self.error_buffer),
            'confidence_threshold': self.performance_metrics['confidence_threshold'],
            'error_patterns': dict(self.performance_metrics['error_patterns']),
            'last_retrain': self.last_retrain.isoformat(),
            'is_training': self.is_training,
            'retrain_threshold': self.retrain_threshold
        }
    
    def predict_with_feedback_ready(self, image):
        """Predicción preparada para recibir feedback"""
        if self.model is None:
            return None, 0.0
        
        # Preprocesar imagen
        processed = image.astype('float32') / 255.0
        processed = processed.reshape(1, 28, 28, 1)
        
        # Hacer predicción
        prediction = self.model.predict(processed, verbose=0)
        predicted_class = np.argmax(prediction[0])
        confidence = np.max(prediction[0])
        
        return int(predicted_class), float(confidence)

class UnifiedCaptchaPredictor:
    def __init__(self, model_path='mi_modelo.h5'):
        self.continuous_learning = ContinuousLearningSystem(model_path)
        self.generator = MNISTCaptchaGenerator()
        self.class_names = [
            'Cero', 'Uno', 'Dos', 'Tres', 'Cuatro', 
            'Cinco', 'Seis', 'Siete', 'Ocho', 'Nueve'
        ]
    
    def preprocess_digit(self, digit_image):
        """Preprocesa un dígito para que sea compatible con el modelo"""
        normalized = digit_image.astype('float32') / 255.0
        processed = normalized.reshape(1, 28, 28, 1)
        return processed
    
    def predict_single_digit(self, digit_image):
        """Predice un solo dígito"""
        if self.continuous_learning.model is None:
            return random.randint(0, 9), 0.0
        
        prediction, confidence = self.continuous_learning.predict_with_feedback_ready(digit_image)
        return prediction, confidence
    
    def solve_captcha(self, captcha_image=None, num_digits=4):
        """Resuelve un CAPTCHA completo"""
        if captcha_image is None:
            captcha_image, true_digits, positions = self.generator.create_captcha_image(num_digits)
        else:
            true_digits = None
            positions = self.auto_segment_positions(captcha_image, num_digits)
        
        segmented_digits = self.generator.segment_digits(captcha_image, positions)
        
        predictions = []
        confidences = []
        
        for digit_img in segmented_digits:
            pred_digit, confidence = self.predict_single_digit(digit_img)
            predictions.append(pred_digit)
            confidences.append(confidence)
        
        return {
            'captcha_image': captcha_image,
            'true_digits': true_digits,
            'predicted_digits': predictions,
            'confidences': confidences,
            'segmented_digits': segmented_digits,
            'accuracy': self.calculate_accuracy(true_digits, predictions) if true_digits else None,
            'positions': positions
        }
    
    def analyze_existing_captcha(self, captcha_data):
        """Analiza un CAPTCHA existente usando sus datos almacenados"""
        # Convertir la imagen base64 de vuelta a numpy array
        image_data = base64.b64decode(captcha_data['image'])
        image = Image.open(io.BytesIO(image_data))
        captcha_array = np.array(image.convert('L'))  # Convertir a escala de grises
        
        # Usar posiciones aproximadas para segmentar
        positions = self.auto_segment_positions(captcha_array, len(captcha_data['true_digits']))
        
        # Segmentar dígitos
        segmented_digits = self.generator.segment_digits(captcha_array, positions)
        
        # Hacer predicciones
        predictions = []
        confidences = []
        
        for digit_img in segmented_digits:
            pred_digit, confidence = self.predict_single_digit(digit_img)
            predictions.append(pred_digit)
            confidences.append(confidence)
        
        return {
            'captcha_image': captcha_array,
            'true_digits': captcha_data['true_digits'],
            'predicted_digits': predictions,
            'confidences': confidences,
            'segmented_digits': segmented_digits,
            'accuracy': self.calculate_accuracy(captcha_data['true_digits'], predictions)
        }
    
    def auto_segment_positions(self, image, num_digits):
        """Segmentación automática básica por posiciones uniformes"""
        h, w = image.shape
        digit_width = w // num_digits
        positions = []
        
        for i in range(num_digits):
            x = i * digit_width
            y = 0
            positions.append((x, y, digit_width, h))
        
        return positions
    
    def calculate_accuracy(self, true_digits, predictions):
        """Calcula la precisión de las predicciones"""
        if not true_digits or not predictions:
            return 0.0
        
        min_len = min(len(true_digits), len(predictions))
        correct = sum(1 for i in range(min_len) if true_digits[i] == predictions[i])
        return correct / min_len
    
    def submit_feedback(self, digit_image, true_label, predicted_label, confidence):
        """Enviar feedback para mejora del modelo"""
        is_correct = (true_label == predicted_label)
        self.continuous_learning.add_feedback(
            digit_image, true_label, predicted_label, confidence, is_correct
        )
        return is_correct
    
    def get_learning_stats(self):
        """Obtener estadísticas de aprendizaje"""
        return self.continuous_learning.get_performance_report()
    
    def trigger_manual_retrain(self):
        """Activar reentrenamiento manual"""
        return self.continuous_learning.trigger_retraining()

captcha_storage = {}

def numpy_to_base64(image_array):
    """Convierte array numpy a string base64"""
    img = Image.fromarray(image_array)
    buffer = io.BytesIO()
    img.save(buffer, format='PNG')
    img_str = base64.b64encode(buffer.getvalue()).decode()
    return img_str

def create_analysis_plot(result):
    """Crea un plot de análisis del CAPTCHA"""
    captcha = result['captcha_image']
    predictions = result['predicted_digits']
    confidences = result['confidences']
    segmented = result['segmented_digits']
    
    n_digits = len(segmented)
    fig, axes = plt.subplots(2, max(4, n_digits), figsize=(12, 6))
    
    # CAPTCHA original
    axes[0, 0].imshow(captcha, cmap='gray')
    axes[0, 0].set_title('CAPTCHA Original')
    axes[0, 0].axis('off')
    
    # Información de predicciones
    axes[0, 1].text(0.1, 0.7, f'Predicción: {predictions}', fontsize=10, weight='bold')
    avg_confidence = np.mean(confidences) if confidences else 0
    axes[0, 1].text(0.1, 0.3, f'Confianza: {avg_confidence:.1%}', fontsize=10)
    axes[0, 1].set_xlim(0, 1)
    axes[0, 1].set_ylim(0, 1)
    axes[0, 1].axis('off')
    
    # Ocultar axes no utilizados en la primera fila
    for i in range(2, max(4, n_digits)):
        axes[0, i].axis('off')
    
    # Dígitos segmentados
    for i, (digit_img, pred, conf) in enumerate(zip(segmented, predictions, confidences)):
        if i < len(axes[1]):
            axes[1, i].imshow(digit_img, cmap='gray')
            color = 'green' if conf >= 0.8 else 'orange' if conf >= 0.5 else 'red'
            axes[1, i].set_title(f'{pred} ({conf:.1%})', color=color)
            axes[1, i].axis('off')
    
    # Ocultar axes no utilizados en la segunda fila
    for i in range(len(segmented), len(axes[1])):
        axes[1, i].axis('off')
    
    plt.tight_layout()
    
    # Convertir plot a base64
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
    buffer.seek(0)
    plot_data = base64.b64encode(buffer.getvalue()).decode()
    plt.close()
    
    return plot_data

unified_predictor = UnifiedCaptchaPredictor('mi_modelo.h5')


@app.route('/api/health', methods=['GET'])
def health_check():
    """Verificar que la API esté funcionando"""
    return jsonify({
        'status': 'ok',
        'model_loaded': unified_predictor.continuous_learning.model is not None,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/generate-captchas', methods=['GET'])
def generate_captchas():
    """Generar múltiples CAPTCHAs"""
    try:
        count = int(request.args.get('count', 10))
        num_digits = int(request.args.get('digits', 4))
        
        captchas = []
        
        for i in range(count):
            result = unified_predictor.solve_captcha(num_digits=num_digits)
            
            captcha_id = str(uuid.uuid4())
            captcha_data = {
                'id': captcha_id,
                'image': numpy_to_base64(result['captcha_image']),
                'true_digits': result['true_digits'],
                'created_at': datetime.now().isoformat()
            }
            
            # Almacenar el CAPTCHA completo para análisis posterior
            captcha_storage[captcha_id] = {
                'id': captcha_id,
                'image': numpy_to_base64(result['captcha_image']),
                'true_digits': result['true_digits'],
                'created_at': datetime.now().isoformat(),
                'raw_data': result
            }
            
            captchas.append(captcha_data)
        
        print(f"Generados {len(captchas)} CAPTCHAs. Total almacenados: {len(captcha_storage)}")
        
        return jsonify({
            'success': True,
            'count': len(captchas),
            'captchas': captchas
        })
        
    except Exception as e:
        print(f"Error generando CAPTCHAs: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/analyze-captcha', methods=['POST'])
def analyze_captcha():
    """Analizar un CAPTCHA específico"""
    try:
        data = request.get_json()
        captcha_id = data.get('captcha_id')
        
        if not captcha_id:
            return jsonify({
                'success': False,
                'error': 'captcha_id es requerido'
            }), 400
        
        # Buscar el CAPTCHA en el almacenamiento
        if captcha_id not in captcha_storage:
            return jsonify({
                'success': False,
                'error': f'CAPTCHA con ID {captcha_id} no encontrado. Genera nuevos CAPTCHAs primero.'
            }), 404
        
        print(f" Analizando CAPTCHA específico: {captcha_id}")
        captcha_data = captcha_storage[captcha_id]
        
        # Analizar el CAPTCHA
        result = unified_predictor.analyze_existing_captcha(captcha_data)
        
        # Envío automático de feedback para aprendizaje continuo
        for i, (digit_img, true_label, pred_label, confidence) in enumerate(
            zip(result['segmented_digits'], result['true_digits'], 
                result['predicted_digits'], result['confidences'])
        ):
            unified_predictor.submit_feedback(digit_img, true_label, pred_label, confidence)
        
        # Crear plot de análisis
        analysis_plot = create_analysis_plot(result)
        
        # Preparar datos de dígitos segmentados
        segmented_digits_b64 = []
        for digit_img in result['segmented_digits']:
            digit_b64 = numpy_to_base64(digit_img)
            segmented_digits_b64.append(digit_b64)
        
        response_data = {
            'success': True,
            'captcha_id': captcha_id,
            'analysis': {
                'original_image': numpy_to_base64(result['captcha_image']),
                'true_digits': result['true_digits'],
                'predicted_digits': result['predicted_digits'],
                'confidences': result['confidences'],
                'accuracy': result['accuracy'],
                'segmented_digits': segmented_digits_b64,
                'analysis_plot': analysis_plot,
                'class_names': [unified_predictor.class_names[d] for d in result['predicted_digits']],
                'avg_confidence': np.mean(result['confidences']) if result['confidences'] else 0
            },
            'timestamp': datetime.now().isoformat()
        }
        
        print(f"   Análisis completado para CAPTCHA {captcha_id}")
        print(f"   Dígitos reales: {result['true_digits']}")
        print(f"   Predicciones: {result['predicted_digits']}")
        print(f"   Precisión: {result['accuracy']:.1%}")
        
        return jsonify(response_data)
        
    except Exception as e:
        print(f"Error analizando CAPTCHA: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/batch-analyze', methods=['POST'])
def batch_analyze():
    """Analizar múltiples CAPTCHAs y devolver estadísticas"""
    try:
        data = request.get_json()
        count = data.get('count', 5)
        
        results = []
        all_accuracies = []
        all_confidences = []
        
        print(f"Iniciando análisis por lotes de {count} CAPTCHAs...")
        
        for i in range(count):
            result = unified_predictor.solve_captcha(num_digits=4)
            
            # Envío automático de feedback para cada dígito
            if result['true_digits'] and result['segmented_digits']:
                for j, (digit_img, true_label, pred_label, confidence) in enumerate(
                    zip(result['segmented_digits'], result['true_digits'], 
                        result['predicted_digits'], result['confidences'])
                ):
                    unified_predictor.submit_feedback(digit_img, true_label, pred_label, confidence)
            
            if result['accuracy'] is not None:
                all_accuracies.append(result['accuracy'])
            all_confidences.extend(result['confidences'])
            
            results.append({
                'id': i + 1,
                'true_digits': result['true_digits'],
                'predicted_digits': result['predicted_digits'],
                'accuracy': result['accuracy'],
                'avg_confidence': np.mean(result['confidences'])
            })
        
        # Calcular estadísticas generales
        stats = {}
        if all_accuracies:
            stats = {
                'avg_accuracy': np.mean(all_accuracies),
                'max_accuracy': max(all_accuracies),
                'min_accuracy': min(all_accuracies),
                'avg_confidence': np.mean(all_confidences),
                'total_tests': len(all_accuracies)
            }
        
        print(f"   Análisis por lotes completado:")
        print(f"   Precisión promedio: {stats.get('avg_accuracy', 0):.1%}")
        print(f"   Confianza promedio: {stats.get('avg_confidence', 0):.1%}")
        
        return jsonify({
            'success': True,
            'results': results,
            'statistics': stats,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        print(f"Error en análisis por lotes: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/submit-feedback', methods=['POST'])
def submit_feedback():
    """Endpoint para enviar feedback y mejorar el modelo"""
    try:
        data = request.get_json()
        
        # Decodificar imagen
        image_b64 = data.get('image')
        if not image_b64:
            return jsonify({'success': False, 'error': 'Imagen requerida'}), 400
        
        image_data = base64.b64decode(image_b64)
        image = np.array(Image.open(io.BytesIO(image_data)).convert('L'))
        
        # Redimensionar si es necesario
        if image.shape != (28, 28):
            image = cv2.resize(image, (28, 28))
        
        true_label = int(data.get('true_label'))
        predicted_label = int(data.get('predicted_label'))
        confidence = float(data.get('confidence'))
        
        # Enviar feedback
        is_correct = unified_predictor.submit_feedback(
            image, true_label, predicted_label, confidence
        )
        
        # Obtener estadísticas actualizadas
        stats = unified_predictor.get_learning_stats()
        
        return jsonify({
            'success': True,
            'feedback_processed': True,
            'was_correct': is_correct,
            'learning_stats': stats,
            'message': f"Feedback procesado. Precisión actual: {stats['recent_accuracy']:.1%}"
        })
        
    except Exception as e:
        print(f"Error procesando feedback: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/learning-stats', methods=['GET'])
def get_learning_stats():
    """Obtener estadísticas de aprendizaje del modelo"""
    try:
        stats = unified_predictor.get_learning_stats()
        return jsonify({
            'success': True,
            'stats': stats
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/trigger-retrain', methods=['POST'])
def trigger_manual_retrain():
    """Activar reentrenamiento manual"""
    try:
        success = unified_predictor.trigger_manual_retrain()
        return jsonify({
            'success': success,
            'message': 'Reentrenamiento iniciado' if success else 'Reentrenamiento ya en progreso'
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/predict-with-learning', methods=['POST'])
def predict_with_learning():
    """Predicción mejorada con capacidad de aprendizaje"""
    try:
        data = request.get_json()
        image_b64 = data.get('image')
        
        if not image_b64:
            return jsonify({'success': False, 'error': 'Imagen requerida'}), 400
        
        # Decodificar imagen
        image_data = base64.b64decode(image_b64)
        image = np.array(Image.open(io.BytesIO(image_data)).convert('L'))
        
        if image.shape != (28, 28):
            image = cv2.resize(image, (28, 28))
        
        # Hacer predicción
        prediction, confidence = unified_predictor.predict_single_digit(image)
        
        return jsonify({
            'success': True,
            'prediction': int(prediction),
            'confidence': float(confidence),
            'class_name': unified_predictor.class_names[prediction],
            'learning_stats': unified_predictor.get_learning_stats()
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/captcha-storage-info', methods=['GET'])
def captcha_storage_info():
    """Información sobre los CAPTCHAs almacenados"""
    return jsonify({
        'total_stored': len(captcha_storage),
        'captcha_ids': list(captcha_storage.keys()),
        'timestamp': datetime.now().isoformat()
    })

if __name__ == '__main__':
    print("Iniciando API Unificada de CAPTCHAs con Aprendizaje Continuo...")
    print("Endpoints disponibles:")
    print("- GET  /api/health")
    print("- GET  /api/generate-captchas?count=10&digits=4")
    print("- POST /api/analyze-captcha")
    print("- POST /api/batch-analyze")
    print("- POST /api/submit-feedback")
    print("- GET  /api/learning-stats")  
    print("- POST /api/trigger-retrain")
    print("- POST /api/predict-with-learning")
    print("- GET  /api/captcha-storage-info")
    
    app.run(debug=True, host='0.0.0.0', port=5000)