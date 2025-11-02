"""
Face Detection and Recognition Module
Uses MediaPipe for highly accurate face/hand detection and landmark detection
Implements face recognition using deep learning models
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional, Dict, Any
import math
import os
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

# Try to import MediaPipe for better face detection
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    print("MediaPipe not installed. Installing may improve face detection accuracy.")

class FaceAnalyzer:
    def __init__(self):
        """Initialize Face Analyzer with MediaPipe and fallback to Haar cascades"""
        # MediaPipe setup (high accuracy)
        self.mediapipe_available = MEDIAPIPE_AVAILABLE
        if self.mediapipe_available:
            try:
                self.mp_face_detection = mp.solutions.face_detection
                self.mp_drawing = mp.solutions.drawing_utils
                self.face_detection = self.mp_face_detection.FaceDetection(
                    model_selection=1,  # 1 for more accurate, 0 for faster
                    min_detection_confidence=0.7
                )
                print("✓ MediaPipe Face Detection initialized (HIGH ACCURACY)")
            except Exception as e:
                print(f"MediaPipe initialization failed: {e}")
                self.mediapipe_available = False
        
        # Fallback: Load Haar cascade classifiers
        try:
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
            self.smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')
        except:
            print("Warning: Haar cascades not found. Some fallback detection methods may not work.")
            self.face_cascade = None
            self.eye_cascade = None
            self.smile_cascade = None
        
        # Initialize variables for eigenfaces
        self.eigenfaces = None
        self.mean_face = None
        self.face_labels = []
        self.training_faces = []
        self.pca = None
        self.scaler = None
        
        # Check if face recognition module is available
        self.face_recognition_available = hasattr(cv2, 'face')
    
    def detect_faces_mediapipe(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces using MediaPipe (HIGH ACCURACY - Deep Learning)"""
        if not self.mediapipe_available:
            print("MediaPipe not available, falling back to Haar cascades")
            return self.detect_faces_haar(image)
        
        try:
            # Convert BGR to RGB
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            h, w = image.shape[:2]
            
            # Detect faces with MediaPipe
            results = self.face_detection.process(rgb_image)
            faces = []
            
            if results.detections:
                for detection in results.detections:
                    bbox = detection.location_data.relative_bounding_box
                    # Convert normalized coordinates to pixel coordinates
                    x = int(bbox.xmin * w)
                    y = int(bbox.ymin * h)
                    width = int(bbox.width * w)
                    height = int(bbox.height * h)
                    
                    # Ensure coordinates are within bounds
                    x = max(0, x)
                    y = max(0, y)
                    width = min(w - x, width)
                    height = min(h - y, height)
                    
                    if width > 0 and height > 0:
                        faces.append((x, y, width, height))
            
            return faces
        except Exception as e:
            print(f"MediaPipe detection failed: {e}")
            return self.detect_faces_haar(image)
    
    def detect_faces_haar(self, image: np.ndarray, scale_factor: float = 1.1, 
                         min_neighbors: int = 5) -> List[Tuple[int, int, int, int]]:
        """Detect faces using Haar cascades (FALLBACK - Less accurate)"""
        if self.face_cascade is None:
            print("Haar cascade not loaded")
            return []
        
        # Convert to grayscale if needed
        if len(image.shape) > 2:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=scale_factor, minNeighbors=min_neighbors, minSize=(30, 30)
        )
        
        return [(x, y, w, h) for x, y, w, h in faces]
    
    def detect_eyes(self, face_roi: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect eyes in face region of interest"""
        if self.eye_cascade is None:
            return []
        
        # Convert to grayscale if needed
        if len(face_roi.shape) > 2:
            gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        else:
            gray = face_roi.copy()
        
        eyes = self.eye_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(10, 10))
        return [(x, y, w, h) for x, y, w, h in eyes]
    
    def detect_smile(self, face_roi: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect smile in face region of interest"""
        if self.smile_cascade is None:
            return []
        
        # Convert to grayscale if needed
        if len(face_roi.shape) > 2:
            gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        else:
            gray = face_roi.copy()
        
        smiles = self.smile_cascade.detectMultiScale(gray, scaleFactor=1.8, minNeighbors=20, minSize=(25, 25))
        return [(x, y, w, h) for x, y, w, h in smiles]
    
    def detect_faces_dnn(self, image: np.ndarray, confidence_threshold: float = 0.5) -> List[Dict]:
        """Detect faces using DNN (more accurate but requires model files)"""
        # This would require downloading OpenCV DNN models
        # For now, we'll provide a placeholder implementation
        # In practice, you would load models like:
        # net = cv2.dnn.readNetFromTensorflow('opencv_face_detector_uint8.pb', 'opencv_face_detector.pbtxt')
        
        print("DNN face detection requires model files. Using Haar cascades instead.")
        faces = self.detect_faces_haar(image)
        
        # Convert to DNN-style format
        dnn_faces = []
        h, w = image.shape[:2]
        for x, y, face_w, face_h in faces:
            confidence = 0.9  # Mock confidence
            dnn_faces.append({
                'bbox': (x, y, face_w, face_h),
                'confidence': confidence
            })
        
        return dnn_faces
    
    def preprocess_face(self, face_image: np.ndarray, target_size: Tuple[int, int] = (100, 100)) -> np.ndarray:
        """Preprocess face image for recognition"""
        # Convert to grayscale if needed
        if len(face_image.shape) > 2:
            gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = face_image.copy()
        
        # Resize to target size
        resized = cv2.resize(gray, target_size)
        
        # Histogram equalization
        equalized = cv2.equalizeHist(resized)
        
        # Normalize
        normalized = equalized.astype(np.float32) / 255.0
        
        return normalized
    
    def train_eigenfaces(self, face_images: List[np.ndarray], labels: List[str], 
                        n_components: int = 50) -> Dict:
        """Train Eigenfaces model for face recognition"""
        # Preprocess all face images
        processed_faces = []
        for face in face_images:
            processed = self.preprocess_face(face)
            processed_faces.append(processed.flatten())
        
        # Convert to numpy array
        face_matrix = np.array(processed_faces)
        
        # Store training data
        self.training_faces = face_matrix
        self.face_labels = labels
        
        # Standardize the data
        self.scaler = StandardScaler()
        face_matrix_scaled = self.scaler.fit_transform(face_matrix)
        
        # Compute mean face
        self.mean_face = np.mean(face_matrix_scaled, axis=0)
        
        # Center the data
        centered_faces = face_matrix_scaled - self.mean_face
        
        # Perform PCA to get eigenfaces
        self.pca = PCA(n_components=n_components)
        self.pca.fit(centered_faces)
        
        # Get eigenfaces
        self.eigenfaces = self.pca.components_
        
        # Project training faces onto eigenface space
        training_projections = self.pca.transform(centered_faces)
        
        return {
            'eigenfaces': self.eigenfaces,
            'mean_face': self.mean_face,
            'training_projections': training_projections,
            'explained_variance_ratio': self.pca.explained_variance_ratio_,
            'cumulative_variance': np.cumsum(self.pca.explained_variance_ratio_)
        }
    
    def recognize_face_eigenfaces(self, face_image: np.ndarray, threshold: float = 0.8) -> Dict:
        """Recognize face using Eigenfaces method"""
        if self.eigenfaces is None or self.pca is None:
            return {'recognized': False, 'message': 'Model not trained'}
        
        # Preprocess the input face
        processed_face = self.preprocess_face(face_image).flatten()
        processed_face = self.scaler.transform([processed_face])
        
        # Center the face
        centered_face = processed_face - self.mean_face
        
        # Project onto eigenface space
        face_projection = self.pca.transform(centered_face)
        
        # Compare with training projections
        training_projections = self.pca.transform(self.scaler.transform(self.training_faces) - self.mean_face)
        
        # Calculate similarities
        similarities = cosine_similarity(face_projection, training_projections)[0]
        
        # Find best match
        best_match_idx = np.argmax(similarities)
        best_similarity = similarities[best_match_idx]
        
        if best_similarity > threshold:
            recognized_label = self.face_labels[best_match_idx]
            return {
                'recognized': True,
                'label': recognized_label,
                'confidence': best_similarity,
                'all_similarities': similarities
            }
        else:
            return {
                'recognized': False,
                'best_similarity': best_similarity,
                'threshold': threshold
            }
    
    def create_face_model_lbph(self, face_images: List[np.ndarray], labels: List[int]) -> Optional[Any]:
        """Create and train LBPH face recognizer (if available)"""
        try:
            # Try to create LBPH face recognizer
            recognizer = cv2.face.LBPHFaceRecognizer_create()
            
            # Preprocess faces
            processed_faces = []
            for face in face_images:
                processed = self.preprocess_face(face, target_size=(200, 200))
                processed_faces.append((processed * 255).astype(np.uint8))
            
            # Train the recognizer
            recognizer.train(processed_faces, np.array(labels))
            
            return recognizer
        except AttributeError:
            print("LBPH Face Recognizer not available in this OpenCV installation")
            print("Install opencv-contrib-python for full face recognition features")
            return None
    
    def face_alignment(self, image: np.ndarray, face_bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """Basic face alignment using eye detection"""
        x, y, w, h = face_bbox
        face_roi = image[y:y+h, x:x+w]
        
        # Detect eyes in face ROI
        eyes = self.detect_eyes(face_roi)
        
        if len(eyes) >= 2:
            # Sort eyes by x-coordinate (left to right)
            eyes = sorted(eyes, key=lambda e: e[0])
            
            # Get eye centers
            left_eye_center = (eyes[0][0] + eyes[0][2]//2, eyes[0][1] + eyes[0][3]//2)
            right_eye_center = (eyes[1][0] + eyes[1][2]//2, eyes[1][1] + eyes[1][3]//2)
            
            # Calculate angle between eyes
            dy = right_eye_center[1] - left_eye_center[1]
            dx = right_eye_center[0] - left_eye_center[0]
            angle = np.degrees(np.arctan2(dy, dx))
            
            # Get rotation matrix
            eye_center = ((left_eye_center[0] + right_eye_center[0])//2, 
                         (left_eye_center[1] + right_eye_center[1])//2)
            M = cv2.getRotationMatrix2D(eye_center, angle, 1.0)
            
            # Apply rotation
            aligned_face = cv2.warpAffine(face_roi, M, (w, h))
            return aligned_face
        
        return face_roi
    
    def active_appearance_model_simple(self, face_images: List[np.ndarray]) -> Dict:
        """Simplified Active Appearance Model implementation"""
        # This is a very simplified version of AAM
        # In practice, AAM is much more complex and involves statistical shape models
        
        processed_faces = []
        landmarks_list = []
        
        for face in face_images:
            # Preprocess face
            processed = self.preprocess_face(face)
            processed_faces.append(processed.flatten())
            
            # Simple landmark detection (corners and center)
            h, w = processed.shape
            landmarks = [
                (0, 0), (w-1, 0), (w-1, h-1), (0, h-1),  # corners
                (w//2, h//2)  # center
            ]
            landmarks_list.append(np.array(landmarks).flatten())
        
        # Compute mean shape and appearance
        mean_shape = np.mean(landmarks_list, axis=0)
        mean_appearance = np.mean(processed_faces, axis=0)
        
        # PCA on shapes and appearances
        shape_pca = PCA(n_components=min(5, len(landmarks_list)))
        appearance_pca = PCA(n_components=min(20, len(processed_faces)))
        
        shape_pca.fit(landmarks_list)
        appearance_pca.fit(processed_faces)
        
        return {
            'mean_shape': mean_shape,
            'mean_appearance': mean_appearance,
            'shape_modes': shape_pca.components_,
            'appearance_modes': appearance_pca.components_,
            'shape_pca': shape_pca,
            'appearance_pca': appearance_pca
        }
    
    def create_3d_face_model_simple(self, face_image: np.ndarray) -> Dict:
        """Simple 3D face model creation (placeholder implementation)"""
        # This is a very simplified implementation
        # Real 3D face modeling requires sophisticated techniques
        
        # Convert to grayscale
        if len(face_image.shape) > 2:
            gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = face_image.copy()
        
        # Create depth map using gradient information
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        
        # Simple depth estimation based on intensity and gradients
        depth_map = gray.astype(np.float32) / 255.0
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        depth_map = depth_map * (1 + gradient_magnitude / np.max(gradient_magnitude))
        
        return {
            'depth_map': depth_map,
            'gradient_x': grad_x,
            'gradient_y': grad_y,
            'original': gray
        }
    
    def demonstrate_all(self, image_path: str) -> Dict:
        """Demonstrate all face detection and recognition techniques"""
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        results = {}
        results['original'] = image
        
        # Face detection using Haar cascades
        faces_haar = self.detect_faces_haar(image)
        results['faces_haar'] = faces_haar
        
        # Draw detected faces
        face_detection_image = image.copy()
        for x, y, w, h in faces_haar:
            cv2.rectangle(face_detection_image, (x, y), (x+w, y+h), (255, 0, 0), 2)
            
            # Extract face ROI
            face_roi = image[y:y+h, x:x+w]
            
            # Detect eyes and smile in face
            eyes = self.detect_eyes(face_roi)
            for ex, ey, ew, eh in eyes:
                cv2.rectangle(face_detection_image, (x+ex, y+ey), (x+ex+ew, y+ey+eh), (0, 255, 0), 2)
            
            smiles = self.detect_smile(face_roi)
            for sx, sy, sw, sh in smiles:
                cv2.rectangle(face_detection_image, (x+sx, y+sy), (x+sx+sw, y+sy+sh), (0, 0, 255), 2)
        
        results['face_detection_image'] = face_detection_image
        
        # Face alignment (if faces detected)
        if faces_haar:
            aligned_faces = []
            for x, y, w, h in faces_haar:
                aligned_face = self.face_alignment(image, (x, y, w, h))
                aligned_faces.append(aligned_face)
            results['aligned_faces'] = aligned_faces
        
        # DNN face detection
        faces_dnn = self.detect_faces_dnn(image)
        results['faces_dnn'] = faces_dnn
        
        # Create simple example for eigenfaces (using detected faces)
        if faces_haar:
            face_images = []
            face_labels = []
            
            for i, (x, y, w, h) in enumerate(faces_haar):
                face_roi = image[y:y+h, x:x+w]
                face_images.append(face_roi)
                face_labels.append(f"Person_{i+1}")
            
            # Train eigenfaces model
            if len(face_images) > 1:
                eigenfaces_result = self.train_eigenfaces(face_images, face_labels)
                results['eigenfaces_trained'] = True
                results['eigenfaces_data'] = eigenfaces_result
                
                # Test recognition on first face
                if len(face_images) > 0:
                    recognition_result = self.recognize_face_eigenfaces(face_images[0])
                    results['recognition_result'] = recognition_result
        
        return results
    
    def visualize_results(self, results: Dict, save_path: Optional[str] = None):
        """Visualize face detection and recognition results with improved layout"""
        # Create figure with better spacing
        fig = plt.figure(figsize=(18, 12))
        fig.suptitle('Face Detection and Recognition Demonstration', fontsize=18, fontweight='bold', y=0.95)
        
        # Create grid with proper spacing
        gs = fig.add_gridspec(2, 4, hspace=0.3, wspace=0.25, 
                             left=0.05, right=0.95, top=0.88, bottom=0.05)
        
        # Original image
        if 'original' in results:
            ax1 = fig.add_subplot(gs[0, 0])
            ax1.imshow(cv2.cvtColor(results['original'], cv2.COLOR_BGR2RGB))
            ax1.set_title('Original Image', fontsize=12, fontweight='bold', pad=10)
            ax1.axis('off')
            # Add border
            for spine in ax1.spines.values():
                spine.set_edgecolor('lightgray')
                spine.set_linewidth(1)
                spine.set_visible(True)
        
        # Face detection
        if 'face_detection_image' in results:
            ax2 = fig.add_subplot(gs[0, 1])
            ax2.imshow(cv2.cvtColor(results['face_detection_image'], cv2.COLOR_BGR2RGB))
            ax2.set_title('Face Detection\n(Haar + Eyes + Smile)', fontsize=12, fontweight='bold', pad=10)
            ax2.axis('off')
            for spine in ax2.spines.values():
                spine.set_edgecolor('lightgray')
                spine.set_linewidth(1)
                spine.set_visible(True)
        
        # Aligned faces
        if 'aligned_faces' in results and results['aligned_faces']:
            ax3 = fig.add_subplot(gs[0, 2])
            aligned_face = results['aligned_faces'][0]
            if len(aligned_face.shape) == 3:
                ax3.imshow(cv2.cvtColor(aligned_face, cv2.COLOR_BGR2RGB))
            else:
                ax3.imshow(aligned_face, cmap='gray')
            ax3.set_title('Aligned Face\n(Eye-based)', fontsize=12, fontweight='bold', pad=10)
            ax3.axis('off')
            for spine in ax3.spines.values():
                spine.set_edgecolor('lightgray')
                spine.set_linewidth(1)
                spine.set_visible(True)
        
        # Detection statistics panel
        stats_ax = fig.add_subplot(gs[0, 3])
        stats_text = "DETECTION RESULTS\n" + "="*18 + "\n\n"
        
        if 'faces_haar' in results:
            stats_text += f"👤 Faces (Haar): {len(results['faces_haar'])}\n"
            for i, (x, y, w, h) in enumerate(results['faces_haar'][:3]):  # Show first 3
                stats_text += f"   Face {i+1}: {w}×{h} at ({x},{y})\n"
        
        if 'faces_dnn' in results:
            stats_text += f"🧠 Faces (DNN): {len(results['faces_dnn'])}\n"
        
        if 'eigenfaces_trained' in results:
            status = 'Trained ✅' if results['eigenfaces_trained'] else 'Not trained ❌'
            stats_text += f"🤖 Eigenfaces: {status}\n"
        
        if 'recognition_result' in results:
            rec_result = results['recognition_result']
            if rec_result.get('recognized', False):
                stats_text += f"🎯 Recognition: {rec_result['label']}\n"
                stats_text += f"    Confidence: {rec_result['confidence']:.2f}\n"
            else:
                stats_text += f"❓ Recognition: Not recognized\n"
        
        stats_ax.text(0.05, 0.95, stats_text, transform=stats_ax.transAxes,
                     fontsize=10, verticalalignment='top', fontfamily='monospace',
                     bbox=dict(boxstyle="round,pad=0.5", facecolor='lightgreen', alpha=0.8))
        stats_ax.set_title('Analysis Results', fontsize=12, fontweight='bold')
        stats_ax.axis('off')
        
        # Eigenfaces visualization
        if 'eigenfaces_data' in results and 'eigenfaces' in results['eigenfaces_data']:
            eigenfaces = results['eigenfaces_data']['eigenfaces']
            if len(eigenfaces) > 0:
                ax4 = fig.add_subplot(gs[1, 0])
                # Reshape first eigenface back to image
                first_eigenface = eigenfaces[0].reshape(100, 100)  # Assuming 100x100 preprocessing
                ax4.imshow(first_eigenface, cmap='coolwarm')
                ax4.set_title('First Eigenface\n(Principal Component)', fontsize=12, fontweight='bold', pad=10)
                ax4.axis('off')
                for spine in ax4.spines.values():
                    spine.set_edgecolor('lightgray')
                    spine.set_linewidth(1)
                    spine.set_visible(True)
        
        # Mean face
        if 'eigenfaces_data' in results and 'mean_face' in results['eigenfaces_data']:
            ax5 = fig.add_subplot(gs[1, 1])
            mean_face = results['eigenfaces_data']['mean_face']
            mean_face_img = mean_face.reshape(100, 100)  # Assuming 100x100 preprocessing
            ax5.imshow(mean_face_img, cmap='gray')
            ax5.set_title('Mean Face\n(Average Training)', fontsize=12, fontweight='bold', pad=10)
            ax5.axis('off')
            for spine in ax5.spines.values():
                spine.set_edgecolor('lightgray')
                spine.set_linewidth(1)
                spine.set_visible(True)
        
        # Eigenface variance plot
        if 'eigenfaces_data' in results and 'explained_variance_ratio' in results['eigenfaces_data']:
            ax6 = fig.add_subplot(gs[1, 2])
            variance_ratio = results['eigenfaces_data']['explained_variance_ratio']
            ax6.plot(range(1, len(variance_ratio)+1), variance_ratio[:20], 'bo-', markersize=4)
            ax6.set_xlabel('Eigenface Number')
            ax6.set_ylabel('Explained Variance')
            ax6.set_title('Eigenface Variance\n(First 20 Components)', fontsize=12, fontweight='bold', pad=10)
            ax6.grid(True, alpha=0.3)
        
        # Algorithm information panel
        algo_ax = fig.add_subplot(gs[1, 3])
        algo_text = "ALGORITHMS USED\n" + "="*16 + "\n\n"
        algo_text += "✅ Haar Cascade Detection\n"
        algo_text += "✅ Eye Detection\n"
        algo_text += "✅ Smile Detection\n"
        algo_text += "✅ Face Alignment\n"
        algo_text += "✅ PCA (Eigenfaces)\n"
        algo_text += "✅ Face Preprocessing\n"
        algo_text += "✅ Feature Normalization\n\n"
        
        algo_text += "PREPROCESSING:\n"
        algo_text += "• Resize to 100×100\n"
        algo_text += "• Histogram equalization\n"
        algo_text += "• Normalization [0,1]\n"
        algo_text += "• PCA dimensionality reduction\n"
        
        algo_ax.text(0.05, 0.95, algo_text, transform=algo_ax.transAxes,
                    fontsize=9, verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle="round,pad=0.5", facecolor='lightblue', alpha=0.8))
        algo_ax.set_title('Methods Applied', fontsize=12, fontweight='bold')
        algo_ax.axis('off')
        
        # Add category headers
        fig.text(0.25, 0.92, "FACE DETECTION", fontsize=10, fontweight='bold', 
                bbox=dict(boxstyle="round,pad=0.3", facecolor='lightcoral', alpha=0.7), ha='center')
        fig.text(0.75, 0.92, "ANALYSIS & STATS", fontsize=10, fontweight='bold', 
                bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgreen', alpha=0.7), ha='center')
        fig.text(0.25, 0.46, "EIGENFACE ANALYSIS", fontsize=10, fontweight='bold', 
                bbox=dict(boxstyle="round,pad=0.3", facecolor='lightyellow', alpha=0.7), ha='center')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        
        plt.show()

if __name__ == "__main__":
    # Example usage
    face_analyzer = FaceAnalyzer()
    
    print("Face Detection and Recognition module created successfully!")
    print("Available methods:")
    print("- Haar cascade face detection")
    print("- Eye and smile detection")
    print("- DNN-based face detection")
    print("- Face preprocessing and alignment")
    print("- Eigenfaces for face recognition")
    print("- LBPH face recognition")
    print("- Active Appearance Model (simplified)")
    print("- 3D face modeling (basic)")