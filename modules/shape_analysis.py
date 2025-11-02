"""
Shapes and Regions Analysis Module
Implements binary shape analysis, contour detection, shape recognition, and descriptors
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from skimage import measure, morphology, segmentation
from typing import List, Tuple, Optional, Dict
import math

class ShapeAnalyzer:
    def __init__(self):
        """Initialize the Shape Analyzer"""
        pass
    
    def find_contours(self, binary_image: np.ndarray) -> List[np.ndarray]:
        """Find contours in binary image"""
        contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return contours
    
    def analyze_connectivity(self, binary_image: np.ndarray, connectivity: int = 8) -> np.ndarray:
        """Analyze connected components"""
        labeled_image, num_labels = ndimage.label(binary_image, structure=ndimage.generate_binary_structure(2, connectivity))
        return labeled_image, num_labels
    
    def count_objects(self, binary_image: np.ndarray) -> int:
        """Count objects in binary image"""
        _, num_objects = self.analyze_connectivity(binary_image)
        return num_objects - 1  # Subtract background
    
    def size_filtering(self, binary_image: np.ndarray, min_size: int = 100, max_size: int = 10000) -> np.ndarray:
        """Filter objects by size"""
        labeled_image, _ = self.analyze_connectivity(binary_image)
        filtered_image = morphology.remove_small_objects(labeled_image.astype(bool), min_size=min_size)
        
        # Remove large objects
        props = measure.regionprops(labeled_image)
        for prop in props:
            if prop.area > max_size:
                labeled_image[labeled_image == prop.label] = 0
        
        return (labeled_image > 0).astype(np.uint8) * 255
    
    def compute_distance_transform(self, binary_image: np.ndarray, distance_type: str = 'euclidean') -> np.ndarray:
        """Compute distance transform"""
        if distance_type == 'euclidean':
            dist_transform = cv2.distanceTransform(binary_image, cv2.DIST_L2, 5)
        elif distance_type == 'manhattan':
            dist_transform = cv2.distanceTransform(binary_image, cv2.DIST_L1, 5)
        elif distance_type == 'chessboard':
            dist_transform = cv2.distanceTransform(binary_image, cv2.DIST_C, 5)
        else:
            raise ValueError("Invalid distance type")
        
        return dist_transform
    
    def compute_skeleton(self, binary_image: np.ndarray) -> np.ndarray:
        """Compute morphological skeleton"""
        skeleton = morphology.skeletonize(binary_image > 0)
        return skeleton.astype(np.uint8) * 255
    
    def thinning_zhang_suen(self, binary_image: np.ndarray) -> np.ndarray:
        """Zhang-Suen thinning algorithm"""
        # Convert to binary if needed
        if binary_image.max() > 1:
            binary_image = (binary_image > 0).astype(np.uint8)
        
        skeleton = morphology.thin(binary_image)
        return skeleton.astype(np.uint8) * 255
    
    def track_boundary(self, contour: np.ndarray) -> np.ndarray:
        """Track object boundary"""
        # Simplify contour
        epsilon = 0.02 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        return approx
    
    def compute_chain_codes(self, contour: np.ndarray) -> List[int]:
        """Compute Freeman chain codes for contour"""
        # Direction codes: 0=right, 1=up-right, 2=up, 3=up-left, 4=left, 5=down-left, 6=down, 7=down-right
        chain_codes = []
        
        for i in range(len(contour) - 1):
            p1 = contour[i][0]
            p2 = contour[i + 1][0]
            
            dx = p2[0] - p1[0]
            dy = p2[1] - p1[1]
            
            # Normalize to unit steps
            if dx != 0:
                dx = int(dx / abs(dx))
            if dy != 0:
                dy = int(dy / abs(dy))
            
            # Convert to chain code
            if dx == 1 and dy == 0:
                code = 0
            elif dx == 1 and dy == -1:
                code = 1
            elif dx == 0 and dy == -1:
                code = 2
            elif dx == -1 and dy == -1:
                code = 3
            elif dx == -1 and dy == 0:
                code = 4
            elif dx == -1 and dy == 1:
                code = 5
            elif dx == 0 and dy == 1:
                code = 6
            elif dx == 1 and dy == 1:
                code = 7
            else:
                code = 0  # Default
            
            chain_codes.append(code)
        
        return chain_codes
    
    def compute_fourier_descriptors(self, contour: np.ndarray, num_descriptors: int = 20) -> np.ndarray:
        """Compute Fourier descriptors for shape"""
        # Convert contour to complex representation
        contour_complex = contour[:, 0, 0] + 1j * contour[:, 0, 1]
        
        # Compute FFT
        fourier_result = np.fft.fft(contour_complex)
        
        # Take only the first num_descriptors coefficients
        descriptors = fourier_result[:num_descriptors]
        
        # Normalize (translation invariant)
        descriptors = descriptors / descriptors[0] if descriptors[0] != 0 else descriptors
        
        return np.abs(descriptors)
    
    def compute_moments(self, binary_image: np.ndarray) -> Dict:
        """Compute various moments"""
        # Find contours first
        contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return {}
        
        # Use the largest contour
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Compute moments
        moments = cv2.moments(largest_contour)
        
        # Compute centroid
        if moments['m00'] != 0:
            cx = int(moments['m10'] / moments['m00'])
            cy = int(moments['m01'] / moments['m00'])
        else:
            cx, cy = 0, 0
        
        # Compute Hu moments (invariant moments)
        hu_moments = cv2.HuMoments(moments)
        
        # Compute additional shape properties
        area = cv2.contourArea(largest_contour)
        perimeter = cv2.arcLength(largest_contour, True)
        
        # Compute bounding rectangle
        x, y, w, h = cv2.boundingRect(largest_contour)
        aspect_ratio = float(w) / h if h != 0 else 0
        
        # Compute minimum enclosing circle
        (circle_x, circle_y), radius = cv2.minEnclosingCircle(largest_contour)
        
        # Compute convex hull
        hull = cv2.convexHull(largest_contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area != 0 else 0
        
        # Compute extent
        rect_area = w * h
        extent = area / rect_area if rect_area != 0 else 0
        
        return {
            'moments': moments,
            'hu_moments': hu_moments.flatten(),
            'centroid': (cx, cy),
            'area': area,
            'perimeter': perimeter,
            'aspect_ratio': aspect_ratio,
            'solidity': solidity,
            'extent': extent,
            'bounding_rect': (x, y, w, h),
            'min_enclosing_circle': ((circle_x, circle_y), radius)
        }
    
    def recognize_shape(self, contour: np.ndarray) -> str:
        """Basic shape recognition"""
        # Approximate the contour
        epsilon = 0.02 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        
        # Number of vertices
        vertices = len(approx)
        
        # Compute area and perimeter
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        
        # Compute circularity
        if perimeter > 0:
            circularity = 4 * np.pi * area / (perimeter * perimeter)
        else:
            circularity = 0
        
        # Shape classification based on vertices and circularity
        if vertices == 3:
            return "Triangle"
        elif vertices == 4:
            # Check if rectangle or square
            x, y, w, h = cv2.boundingRect(approx)
            aspect_ratio = float(w) / h
            if 0.95 <= aspect_ratio <= 1.05:
                return "Square"
            else:
                return "Rectangle"
        elif vertices == 5:
            return "Pentagon"
        elif vertices == 6:
            return "Hexagon"
        elif circularity > 0.7:
            return "Circle"
        else:
            return f"Polygon ({vertices} vertices)"
    
    def compute_centroidal_profile(self, contour: np.ndarray) -> np.ndarray:
        """Compute centroidal profile (distance from centroid to boundary)"""
        # Compute centroid
        M = cv2.moments(contour)
        if M['m00'] != 0:
            cx = int(M['m10'] / M['m00'])
            cy = int(M['m01'] / M['m00'])
        else:
            cx, cy = 0, 0
        
        # Compute distances from centroid to each boundary point
        distances = []
        for point in contour:
            px, py = point[0]
            distance = np.sqrt((px - cx)**2 + (py - cy)**2)
            distances.append(distance)
        
        return np.array(distances)
    
    def handle_occlusion(self, binary_image: np.ndarray) -> np.ndarray:
        """Basic occlusion handling using morphological operations"""
        # Use closing to connect nearby objects
        kernel = np.ones((5, 5), np.uint8)
        closed = cv2.morphologyEx(binary_image, cv2.MORPH_CLOSE, kernel)
        
        # Use opening to separate touching objects
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)
        
        return opened
    
    def demonstrate_all(self, image_path: str) -> dict:
        """Demonstrate all shape analysis techniques"""
        # Load and preprocess image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        
        results = {}
        results['original'] = image
        results['binary'] = binary
        
        # Connectivity analysis
        labeled, num_labels = self.analyze_connectivity(binary)
        results['connected_components'] = (labeled * (255 // max(1, num_labels))).astype(np.uint8)
        results['num_objects'] = self.count_objects(binary)
        
        # Size filtering
        results['size_filtered'] = self.size_filtering(binary, min_size=50, max_size=5000)
        
        # Distance transform
        results['distance_transform'] = self.compute_distance_transform(binary)
        
        # Skeleton and thinning
        results['skeleton'] = self.compute_skeleton(binary)
        results['thinned'] = self.thinning_zhang_suen(binary)
        
        # Contour analysis
        contours = self.find_contours(binary)
        contour_image = image.copy()
        cv2.drawContours(contour_image, contours, -1, (0, 255, 0), 2)
        results['contours'] = contour_image
        
        # Shape recognition and analysis
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Shape recognition
            shape_name = self.recognize_shape(largest_contour)
            results['shape_recognition'] = shape_name
            
            # Moments
            moments_data = self.compute_moments(binary)
            results['moments'] = moments_data
            
            # Fourier descriptors
            fourier_desc = self.compute_fourier_descriptors(largest_contour)
            results['fourier_descriptors'] = fourier_desc
            
            # Chain codes
            chain_codes = self.compute_chain_codes(largest_contour)
            results['chain_codes'] = chain_codes[:20]  # First 20 codes
            
            # Centroidal profile
            centroidal_profile = self.compute_centroidal_profile(largest_contour)
            results['centroidal_profile'] = centroidal_profile
        
        # Occlusion handling
        results['occlusion_handled'] = self.handle_occlusion(binary)
        
        return results
    
    def visualize_results(self, results: dict, save_path: Optional[str] = None):
        """Visualize shape analysis results with improved layout"""
        # Create figure with better spacing
        fig = plt.figure(figsize=(20, 15))
        fig.suptitle('Shape Analysis Techniques Demonstration', fontsize=18, fontweight='bold', y=0.95)
        
        # Define visualization items
        items = [
            ('original', 'Original Image', 'color'),
            ('binary', 'Binary Image', 'gray'),
            ('connected_components', 'Connected Components', 'tab10'),
            ('size_filtered', 'Size Filtered', 'gray'),
            ('distance_transform', 'Distance Transform', 'plasma'),
            ('skeleton', 'Skeleton', 'gray'),
            ('thinned', 'Thinned', 'gray'),
            ('contours', 'Contours Detected', 'color'),
            ('occlusion_handled', 'Occlusion Handled', 'gray'),
        ]
        
        # Create grid with proper spacing
        gs = fig.add_gridspec(3, 4, hspace=0.4, wspace=0.3, 
                             left=0.05, right=0.95, top=0.88, bottom=0.05)
        
        for i, (key, title, cmap) in enumerate(items):
            if i >= 12:  # Maximum 12 subplots
                break
            
            row = i // 4
            col = i % 4
            
            ax = fig.add_subplot(gs[row, col])
            
            if key in results:
                img = results[key]
                
                if cmap == 'color' and len(img.shape) == 3:
                    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                elif cmap == 'gray':
                    im = ax.imshow(img, cmap='gray')
                else:
                    im = ax.imshow(img, cmap=cmap)
                    # Add colorbar for non-gray images
                    if cmap in ['plasma', 'hot', 'tab10']:
                        from mpl_toolkits.axes_grid1 import make_axes_locatable
                        divider = make_axes_locatable(ax)
                        cax = divider.append_axes("right", size="5%", pad=0.05)
                        plt.colorbar(im, cax=cax)
                
                ax.set_title(title, fontsize=11, fontweight='bold', pad=8)
                ax.axis('off')
                
                # Add subtle border
                for spine in ax.spines.values():
                    spine.set_edgecolor('lightgray')
                    spine.set_linewidth(1)
                    spine.set_visible(True)
        
        # Add detailed information panel
        info_ax = fig.add_subplot(gs[2, 3])
        info_text = "SHAPE ANALYSIS RESULTS\n" + "="*25 + "\n\n"
        
        if 'num_objects' in results:
            info_text += f"🔍 Objects detected: {results['num_objects']}\n\n"
        if 'shape_recognition' in results:
            info_text += f"📐 Primary shape: {results['shape_recognition']}\n\n"
        if 'moments' in results and isinstance(results['moments'], dict):
            moments = results['moments']
            if 'area' in moments:
                info_text += f"📏 Area: {moments['area']:.1f} pixels\n"
            if 'perimeter' in moments:
                info_text += f"📏 Perimeter: {moments['perimeter']:.1f} pixels\n"
            if 'aspect_ratio' in moments:
                info_text += f"📏 Aspect Ratio: {moments['aspect_ratio']:.2f}\n"
            if 'solidity' in moments:
                info_text += f"📏 Solidity: {moments['solidity']:.2f}\n"
            if 'extent' in moments:
                info_text += f"📏 Extent: {moments['extent']:.2f}\n"
        
        if 'chain_codes' in results:
            info_text += f"\n🔗 Chain codes: {len(results['chain_codes'])} codes\n"
        if 'fourier_descriptors' in results:
            info_text += f"🌊 Fourier desc.: {len(results['fourier_descriptors'])} coeff.\n"
        
        info_ax.text(0.05, 0.95, info_text, transform=info_ax.transAxes, 
                    fontsize=9, verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle="round,pad=0.5", facecolor='lightblue', alpha=0.8))
        info_ax.set_title('Analysis Summary', fontsize=11, fontweight='bold')
        info_ax.axis('off')
        
        # Add category headers
        fig.text(0.25, 0.92, "PREPROCESSING", fontsize=10, fontweight='bold', 
                bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgreen', alpha=0.7), ha='center')
        fig.text(0.75, 0.92, "SHAPE ANALYSIS", fontsize=10, fontweight='bold', 
                bbox=dict(boxstyle="round,pad=0.3", facecolor='lightcoral', alpha=0.7), ha='center')
        fig.text(0.25, 0.60, "MORPHOLOGICAL OPS", fontsize=10, fontweight='bold', 
                bbox=dict(boxstyle="round,pad=0.3", facecolor='lightyellow', alpha=0.7), ha='center')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        
        plt.show()

if __name__ == "__main__":
    # Example usage
    analyzer = ShapeAnalyzer()
    
    print("Shape Analysis module created successfully!")
    print("Available methods:")
    print("- Connected component analysis")
    print("- Object counting and size filtering")
    print("- Distance transform")
    print("- Skeleton and thinning")
    print("- Contour detection and tracking")
    print("- Shape recognition")
    print("- Moment calculation (including Hu moments)")
    print("- Fourier descriptors")
    print("- Chain codes")
    print("- Centroidal profiles")
    print("- Basic occlusion handling")