import cv2
import numpy as np
import os
import threading
from datetime import datetime
import pandas as pd
from tkinter import *
from tkinter import ttk, messagebox
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import kagglehub
from collections import defaultdict
import json

# Emotion labels
EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

# Global variables
current_model = None
model_loaded = False
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
emotion_logs = []
analytics_data = defaultdict(int)

# Paths
dataset_path = None
models_dir = "emotion_models"
logs_dir = "emotion_logs"
analytics_path = os.path.join(logs_dir, "emotion_analytics.json")

# Create directories
os.makedirs(models_dir, exist_ok=True)
os.makedirs(logs_dir, exist_ok=True)

# ==================== DATA PREPARATION ====================

def download_dataset():
    """Download emotion dataset from Kaggle"""
    global dataset_path
    try:
        print("Downloading dataset...")
        dataset_path = kagglehub.dataset_download("jonathanoheix/face-expression-recognition-dataset")
        print(f"Dataset downloaded to: {dataset_path}")
        return True
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return False

def load_and_preprocess_data():
    """Load and preprocess the emotion dataset"""
    global dataset_path
    
    if dataset_path is None:
        if not download_dataset():
            return None, None, None, None
    
    try:
        print(f"Loading dataset from: {dataset_path}")
        
        # Find the correct train and validation paths
        train_dir = None
        val_dir = None
        
        # Search for train and validation directories
        for root, dirs, files in os.walk(dataset_path):
            if 'train' in dirs and 'validation' in dirs:
                train_dir = os.path.join(root, 'train')
                val_dir = os.path.join(root, 'validation')
                # Check if emotion folders exist inside
                if os.path.exists(train_dir):
                    emotion_folders = [d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]
                    if any(emotion in emotion_folders for emotion in EMOTIONS):
                        print(f"Found train directory: {train_dir}")
                        print(f"Found validation directory: {val_dir}")
                        break
        
        if train_dir is None or val_dir is None:
            print("Could not find train/validation directories")
            return None, None, None, None
        
        # Load training data
        print("\nLoading training data...")
        X_train, y_train = load_images_from_folder(train_dir)
        
        # Load validation data (use as test)
        print("\nLoading validation data...")
        X_test, y_test = load_images_from_folder(val_dir)
        
        print(f"\nData loaded successfully!")
        print(f"Train: {X_train.shape}, Test: {X_test.shape}")
        print(f"Train labels distribution: {np.bincount(y_train.astype(int))}")
        print(f"Test labels distribution: {np.bincount(y_test.astype(int))}")
        
        return X_train, y_train, X_test, y_test
    
    except Exception as e:
        import traceback
        print(f"Error loading data: {e}")
        traceback.print_exc()
        return None, None, None, None

def load_images_from_folder(folder_path):
    """Load images from folder structure"""
    X_data = []
    y_data = []
    
    for emotion_idx, emotion_name in enumerate(EMOTIONS):
        emotion_folder = os.path.join(folder_path, emotion_name)
        if os.path.exists(emotion_folder):
            image_files = [f for f in os.listdir(emotion_folder) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            print(f"  Loading {emotion_name}: {len(image_files)} images")
            
            for img_file in image_files:
                img_path = os.path.join(emotion_folder, img_file)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    img = cv2.resize(img, (48, 48))
                    X_data.append(img)
                    y_data.append(emotion_idx)
    
    X_data = np.array(X_data, dtype='float32') / 255.0
    y_data = np.array(y_data)
    
    # Reshape for PyTorch (batch, channels, height, width)
    X_data = X_data.reshape(-1, 1, 48, 48)
    
    return X_data, y_data

# ==================== PYTORCH MODELS ====================

class SimpleCNN(nn.Module):
    """Simple CNN for emotion recognition"""
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.fc1 = nn.Linear(128 * 6 * 6, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 7)
        
    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.pool(torch.relu(self.conv3(x)))
        x = x.view(-1, 128 * 6 * 6)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class DeepCNN(nn.Module):
    """Deeper CNN with batch normalization"""
    def __init__(self):
        super(DeepCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 64, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout(0.25)
        
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 128, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        self.dropout2 = nn.Dropout(0.25)
        
        self.conv5 = nn.Conv2d(128, 256, 3, padding=1)
        self.bn5 = nn.BatchNorm2d(256)
        self.dropout3 = nn.Dropout(0.25)
        
        self.fc1 = nn.Linear(256 * 6 * 6, 256)
        self.bn6 = nn.BatchNorm1d(256)
        self.dropout4 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, 7)
        
    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = self.dropout1(x)
        
        x = torch.relu(self.bn3(self.conv3(x)))
        x = torch.relu(self.bn4(self.conv4(x)))
        x = self.pool(x)
        x = self.dropout2(x)
        
        x = torch.relu(self.bn5(self.conv5(x)))
        x = self.pool(x)
        x = self.dropout3(x)
        
        x = x.view(-1, 256 * 6 * 6)
        x = torch.relu(self.bn6(self.fc1(x)))
        x = self.dropout4(x)
        x = self.fc2(x)
        return x

class TransferLearningModel(nn.Module):
    """Transfer learning with ResNet"""
    def __init__(self):
        super(TransferLearningModel, self).__init__()
        from torchvision import models
        resnet = models.resnet18(pretrained=False)
        # Modify first layer for grayscale
        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.avgpool = resnet.avgpool
        self.fc = nn.Linear(512, 7)
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

class EmotionDataset(Dataset):
    """Custom dataset for emotion images"""
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ==================== MODEL ARCHITECTURES ====================

def create_simple_cnn():
    """Simple CNN for emotion recognition"""
    return SimpleCNN()

def create_deep_cnn():
    """Deeper CNN with batch normalization"""
    return DeepCNN()

def create_transfer_learning_model():
    """Transfer learning with ResNet"""
    return TransferLearningModel()

# ==================== MODEL TRAINING ====================

def train_model(model_type, epochs=30):
    """Train the selected model"""
    print(f"Training {model_type} model...")
    
    X_train, y_train, X_test, y_test = load_and_preprocess_data()
    if X_train is None:
        return False
    
    # Create datasets
    train_dataset = EmotionDataset(X_train, y_train)
    test_dataset = EmotionDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    # Create model
    print(f"Using device: {device}")
    
    if model_type == "Simple CNN":
        model = create_simple_cnn()
    elif model_type == "Deep CNN":
        model = create_deep_cnn()
    elif model_type == "Transfer Learning":
        model = create_transfer_learning_model()
    else:
        return False
    
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Training loop
    best_acc = 0
    patience = 5
    patience_counter = 0
    model_path = os.path.join(models_dir, f"{model_type.replace(' ', '_').lower()}.pth")
    
    try:
        for epoch in range(epochs):
            model.train()
            train_loss = 0
            train_correct = 0
            train_total = 0
            
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = outputs.max(1)
                train_total += labels.size(0)
                train_correct += predicted.eq(labels).sum().item()
            
            # Validation
            model.eval()
            val_loss = 0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for inputs, labels in test_loader:
                    inputs, labels = inputs.to(device), labels.to(device)
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    
                    val_loss += loss.item()
                    _, predicted = outputs.max(1)
                    val_total += labels.size(0)
                    val_correct += predicted.eq(labels).sum().item()
            
            train_acc = 100. * train_correct / train_total
            val_acc = 100. * val_correct / val_total
            
            print(f'Epoch {epoch+1}/{epochs}: Train Loss: {train_loss/len(train_loader):.3f}, '
                  f'Train Acc: {train_acc:.2f}%, Val Loss: {val_loss/len(test_loader):.3f}, '
                  f'Val Acc: {val_acc:.2f}%')
            
            # Early stopping
            if val_acc > best_acc:
                best_acc = val_acc
                patience_counter = 0
                # Save best model
                torch.save(model.state_dict(), model_path)
                print(f"✓ Saved checkpoint (Val Acc: {val_acc:.2f}%)")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
    
    except KeyboardInterrupt:
        print("\n" + "="*60)
        print("⚠️  Training interrupted by user (Ctrl+C)")
        print("="*60)
        
        if best_acc > 0:
            print(f"✓ Best model saved with validation accuracy: {best_acc:.2f}%")
            print(f"✓ Model saved at: {model_path}")
            print("\nYou can use this partially trained model or retrain later.")
            return True
        else:
            print("✗ No checkpoint was saved (training stopped too early)")
            print("Recommendation: Restart training to get at least one epoch completed.")
            return False
    
    except Exception as e:
        print(f"\n✗ Training error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print(f"\n{'='*60}")
    print(f"✓ Training completed!")
    print(f"✓ Best validation accuracy: {best_acc:.2f}%")
    print(f"✓ Model saved to: {model_path}")
    print(f"{'='*60}\n")
    return True

def load_model(model_type):
    """Load a trained model"""
    global current_model, model_loaded
    
    model_path = os.path.join(models_dir, f"{model_type.replace(' ', '_').lower()}.pth")
    
    if not os.path.exists(model_path):
        return False
    
    try:
        if model_type == "Simple CNN":
            current_model = create_simple_cnn()
        elif model_type == "Deep CNN":
            current_model = create_deep_cnn()
        elif model_type == "Transfer Learning":
            current_model = create_transfer_learning_model()
        
        current_model.load_state_dict(torch.load(model_path, map_location=device))
        current_model = current_model.to(device)
        current_model.eval()
        model_loaded = True
        print(f"Model {model_type} loaded successfully")
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

# ==================== EMOTION DETECTION ====================

def detect_emotion(face_img):
    """Detect emotion from face image"""
    if not model_loaded or current_model is None:
        return None, 0.0
    
    try:
        # Preprocess
        face_img = cv2.resize(face_img, (48, 48))
        face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        face_img = face_img / 255.0
        face_img = torch.FloatTensor(face_img).unsqueeze(0).unsqueeze(0).to(device)
        
        # Predict
        with torch.no_grad():
            outputs = current_model(face_img)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        emotion_idx = predicted.item()
        confidence = confidence.item()
        
        return EMOTIONS[emotion_idx], confidence
    
    except Exception as e:
        print(f"Error detecting emotion: {e}")
        return None, 0.0

def log_emotion(emotion, confidence):
    """Log detected emotion with timestamp"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    emotion_logs.append({
        'timestamp': timestamp,
        'emotion': emotion,
        'confidence': confidence
    })
    analytics_data[emotion] += 1

def save_analytics():
    """Save emotion analytics to file"""
    analytics = {
        'total_detections': sum(analytics_data.values()),
        'emotion_counts': dict(analytics_data),
        'logs': emotion_logs[-100:]  # Last 100 logs
    }
    
    with open(analytics_path, 'w') as f:
        json.dump(analytics, f, indent=4)
    
    print(f"Analytics saved to {analytics_path}")

# ==================== WEBCAM DETECTION ====================

def run_emotion_detection():
    """Run real-time emotion detection"""
    if not model_loaded:
        messagebox.showerror("Error", "Please load a model first!")
        return
    
    cap = cv2.VideoCapture(0)
    cv2.namedWindow("Emotion Detection", cv2.WINDOW_NORMAL)
    
    # Color map for emotions
    emotion_colors = {
        'angry': (0, 0, 255),      # Red
        'disgust': (0, 255, 0),    # Green
        'fear': (128, 0, 128),     # Purple
        'happy': (0, 255, 255),    # Yellow
        'sad': (255, 0, 0),        # Blue
        'surprise': (255, 165, 0), # Orange
        'neutral': (255, 255, 255) # White
    }
    
    detection_count = 0
    
    while True:
        success, frame = cap.read()
        if not success:
            break
        
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        # Display info
        cv2.putText(frame, f'Faces detected: {len(faces)}', (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        for (x, y, w, h) in faces:
            face_roi = frame[y:y+h, x:x+w]
            emotion, confidence = detect_emotion(face_roi)
            
            if emotion:
                detection_count += 1
                if detection_count % 30 == 0:  # Log every 30 frames
                    log_emotion(emotion, confidence)
                
                color = emotion_colors.get(emotion, (255, 255, 255))
                
                # Draw rectangle around face
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
                
                # Draw emotion label background
                label = f"{emotion.upper()} ({confidence*100:.1f}%)"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                cv2.rectangle(frame, (x, y-35), (x+label_size[0], y), color, cv2.FILLED)
                
                # Draw emotion label
                cv2.putText(frame, label, (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
                
                # Draw confidence bar
                bar_width = int((confidence * w))
                cv2.rectangle(frame, (x, y+h+5), (x+bar_width, y+h+15), color, cv2.FILLED)
        
        # Display legend
        legend_y = 60
        for emotion, color in emotion_colors.items():
            cv2.rectangle(frame, (10, legend_y), (30, legend_y+20), color, cv2.FILLED)
            cv2.putText(frame, emotion, (40, legend_y+15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            legend_y += 25
        
        cv2.imshow("Emotion Detection", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    save_analytics()

# ==================== GUI ====================

def open_model_selection():
    """Open model selection window"""
    selection_window = Toplevel(root)
    selection_window.title("Select AI Method")
    selection_window.geometry("400x350")
    
    Label(selection_window, text="Select Emotion Detection Method", 
          font=("Arial", 14, "bold")).pack(pady=20)
    
    model_var = StringVar(value="Simple CNN")
    
    models = ["Simple CNN", "Deep CNN", "Transfer Learning"]
    
    for model in models:
        Radiobutton(selection_window, text=model, variable=model_var, 
                   value=model, font=("Arial", 12)).pack(pady=5)
    
    def load_and_start():
        selected_model = model_var.get()
        
        if load_model(selected_model):
            selection_window.destroy()
            threading.Thread(target=run_emotion_detection, daemon=True).start()
        else:
            response = messagebox.askyesno(
                "Model Not Found", 
                f"{selected_model} not found. Would you like to train it?\n(This may take 15-30 minutes)"
            )
            if response:
                selection_window.destroy()
                train_window = Toplevel(root)
                train_window.title("Training Model")
                train_window.geometry("300x150")
                Label(train_window, text=f"Training {selected_model}...", 
                     font=("Arial", 12)).pack(pady=20)
                Label(train_window, text="Please wait...", font=("Arial", 10)).pack()
                
                def train_thread():
                    success = train_model(selected_model)
                    train_window.destroy()
                    if success:
                        messagebox.showinfo("Success", "Model trained successfully!")
                        if load_model(selected_model):
                            threading.Thread(target=run_emotion_detection, daemon=True).start()
                    else:
                        messagebox.showerror("Error", "Failed to train model")
                
                threading.Thread(target=train_thread, daemon=True).start()
    
    Button(selection_window, text="Load & Start Detection", 
           command=load_and_start, font=("Arial", 12), 
           bg="#4CAF50", fg="white", width=20).pack(pady=20)
    
    Button(selection_window, text="Cancel", 
           command=selection_window.destroy, font=("Arial", 12), width=20).pack()

def show_analytics():
    """Display emotion analytics"""
    if not os.path.exists(analytics_path):
        messagebox.showinfo("Info", "No analytics data available yet. Start detection first!")
        return
    
    with open(analytics_path, 'r') as f:
        analytics = json.load(f)
    
    analytics_window = Toplevel(root)
    analytics_window.title("Emotion Analytics")
    analytics_window.geometry("500x400")
    
    Label(analytics_window, text="Emotion Analytics Dashboard", 
          font=("Arial", 16, "bold")).pack(pady=10)
    
    total = analytics['total_detections']
    Label(analytics_window, text=f"Total Detections: {total}", 
          font=("Arial", 12)).pack(pady=5)
    
    Label(analytics_window, text="\nEmotion Distribution:", 
          font=("Arial", 12, "bold")).pack()
    
    frame = Frame(analytics_window)
    frame.pack(pady=10, fill=BOTH, expand=True)
    
    for emotion, count in sorted(analytics['emotion_counts'].items(), 
                                 key=lambda x: x[1], reverse=True):
        percentage = (count / total * 100) if total > 0 else 0
        Label(frame, text=f"{emotion.capitalize()}: {count} ({percentage:.1f}%)", 
              font=("Arial", 10)).pack(anchor=W, padx=20)
    
    Button(analytics_window, text="Export to CSV", 
           command=lambda: export_to_csv(analytics)).pack(pady=10)
    
    Button(analytics_window, text="Close", 
           command=analytics_window.destroy).pack()

def export_to_csv(analytics):
    """Export analytics to CSV"""
    csv_path = os.path.join(logs_dir, f"emotion_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    
    df = pd.DataFrame(analytics['logs'])
    df.to_csv(csv_path, index=False)
    
    messagebox.showinfo("Success", f"Report exported to {csv_path}")
    os.startfile(csv_path)

def about_window():
    """Show about information"""
    about = Toplevel(root)
    about.title("About")
    about.geometry("400x300")
    
    Label(about, text="Emotion Recognition System", 
          font=("Arial", 16, "bold")).pack(pady=20)
    
    info_text = """
    This system uses AI to detect emotions in real-time.
    
    Features:
    • Multiple AI detection methods
    • Real-time emotion recognition
    • Analytics and logging
    • Visual feedback with color coding
    
    Emotions Detected:
    Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral
    
    Press 'Q' to quit camera view.
    """
    
    Label(about, text=info_text, font=("Arial", 10), justify=LEFT).pack(padx=20)
    
    Button(about, text="Close", command=about.destroy).pack(pady=10)

# ==================== MAIN GUI ====================

root = Tk()
root.title("AI Emotion Recognition System")
root.geometry("450x400")
root.configure(bg="#f0f0f0")

# Header
header_frame = Frame(root, bg="#2196F3", height=80)
header_frame.pack(fill=X)
header_frame.pack_propagate(False)

Label(header_frame, text="AI Emotion Recognition", 
      font=("Arial", 20, "bold"), bg="#2196F3", fg="white").pack(pady=25)

# Main content
content_frame = Frame(root, bg="#f0f0f0")
content_frame.pack(expand=True, fill=BOTH, padx=20, pady=20)

Button(content_frame, text="🎥 Start Emotion Detection", 
       command=open_model_selection, font=("Arial", 12, "bold"),
       bg="#4CAF50", fg="white", width=30, height=2).pack(pady=10)

Button(content_frame, text="📊 View Analytics", 
       command=show_analytics, font=("Arial", 12),
       bg="#2196F3", fg="white", width=30, height=2).pack(pady=10)

Button(content_frame, text="ℹ️ About", 
       command=about_window, font=("Arial", 12),
       bg="#FF9800", fg="white", width=30, height=2).pack(pady=10)

Button(content_frame, text="❌ Exit", 
       command=root.quit, font=("Arial", 12),
       bg="#f44336", fg="white", width=30, height=2).pack(pady=10)

# Footer
Label(root, text="Press 'Q' in camera window to quit detection", 
      font=("Arial", 8), bg="#f0f0f0", fg="gray").pack(side=BOTTOM, pady=5)

if __name__ == "__main__":
    print("AI Emotion Recognition System")
    print("Initializing...")
    root.mainloop()
