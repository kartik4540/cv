"""
Image Processing Foundations Module
Implements classical filtering, thresholding, edge detection, and morphological operations
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from skimage import filters, morphology, feature, segmentation
from typing import Tuple, Optional

class ImageProcessor:
    def __init__(self):
        """Initialize the Image Processor"""
        pass
    
    def apply_gaussian_filter(self, image: np.ndarray, kernel_size: int = 5, sigma: float = 1.0) -> np.ndarray:
        """Apply Gaussian blur filter"""
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)
    
    def apply_median_filter(self, image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """Apply median filter for noise reduction"""
        return cv2.medianBlur(image, kernel_size)
    
    def apply_bilateral_filter(self, image: np.ndarray, d: int = 9, sigma_color: float = 75, sigma_space: float = 75) -> np.ndarray:
        """Apply bilateral filter to preserve edges while smoothing"""
        return cv2.bilateralFilter(image, d, sigma_color, sigma_space)
    
    def apply_threshold(self, image: np.ndarray, threshold_type: str = 'binary', threshold_value: int = 127) -> np.ndarray:
        """
        Apply various thresholding techniques
        threshold_type: 'binary', 'otsu', 'adaptive_mean', 'adaptive_gaussian'
        """
        if len(image.shape) > 2:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        if threshold_type == 'binary':
            _, thresholded = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY)
        elif threshold_type == 'otsu':
            _, thresholded = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        elif threshold_type == 'adaptive_mean':
            thresholded = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2)
        elif threshold_type == 'adaptive_gaussian':
            thresholded = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
        else:
            raise ValueError("Invalid threshold type")
        
        return thresholded
    
    def detect_edges(self, image: np.ndarray, method: str = 'canny') -> np.ndarray:
        """
        Edge detection using various methods
        method: 'canny', 'sobel', 'laplacian', 'scharr'
        """
        if len(image.shape) > 2:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        if method == 'canny':
            edges = cv2.Canny(gray, 50, 150)
        elif method == 'sobel':
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            edges = np.sqrt(sobelx**2 + sobely**2)
            edges = np.uint8(edges / np.max(edges) * 255)
        elif method == 'laplacian':
            edges = cv2.Laplacian(gray, cv2.CV_64F)
            edges = np.uint8(np.absolute(edges))
        elif method == 'scharr':
            scharrx = cv2.Scharr(gray, cv2.CV_64F, 1, 0)
            scharry = cv2.Scharr(gray, cv2.CV_64F, 0, 1)
            edges = np.sqrt(scharrx**2 + scharry**2)
            edges = np.uint8(edges / np.max(edges) * 255)
        else:
            raise ValueError("Invalid edge detection method")
        
        return edges
    
    def detect_corners(self, image: np.ndarray, method: str = 'harris') -> np.ndarray:
        """
        Corner and interest point detection
        method: 'harris', 'shi_tomasi', 'sift', 'orb'
        """
        if len(image.shape) > 2:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        if method == 'harris':
            # Ensure we have proper grayscale image
            if gray.dtype != np.uint8:
                gray = cv2.convertScaleAbs(gray)
            
            # Apply Harris corner detection
            corners = cv2.cornerHarris(gray, 2, 3, 0.04)
            corners = cv2.dilate(corners, None)
            
            # Create visualization image
            result = image.copy()
            
            # Threshold and mark corners
            threshold = 0.01 * corners.max()
            corner_points = np.where(corners > threshold)
            
            # Draw corners on the original image
            if len(corner_points[0]) > 0:
                for y, x in zip(corner_points[0], corner_points[1]):
                    cv2.circle(result, (x, y), 3, (0, 0, 255), -1)
            
            return result
        elif method == 'shi_tomasi':
            corners = cv2.goodFeaturesToTrack(gray, 25, 0.01, 10)
            result = image.copy()
            if corners is not None:
                corners = np.int0(corners)
                for corner in corners:
                    x, y = corner.ravel()
                    cv2.circle(result, (x, y), 3, (0, 255, 0), -1)
            return result
        elif method == 'sift':
            sift = cv2.SIFT_create()
            keypoints, descriptors = sift.detectAndCompute(gray, None)
            result = cv2.drawKeypoints(image, keypoints, None)
            return result
        elif method == 'orb':
            orb = cv2.ORB_create()
            keypoints, descriptors = orb.detectAndCompute(gray, None)
            result = cv2.drawKeypoints(image, keypoints, None)
            return result
        else:
            raise ValueError("Invalid corner detection method")
    
    def apply_morphology(self, image: np.ndarray, operation: str = 'opening', kernel_size: int = 5) -> np.ndarray:
        """
        Mathematical morphology operations
        operation: 'erosion', 'dilation', 'opening', 'closing', 'gradient', 'tophat', 'blackhat'
        """
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        
        if operation == 'erosion':
            return cv2.erode(image, kernel, iterations=1)
        elif operation == 'dilation':
            return cv2.dilate(image, kernel, iterations=1)
        elif operation == 'opening':
            return cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
        elif operation == 'closing':
            return cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
        elif operation == 'gradient':
            return cv2.morphologyEx(image, cv2.MORPH_GRADIENT, kernel)
        elif operation == 'tophat':
            return cv2.morphologyEx(image, cv2.MORPH_TOPHAT, kernel)
        elif operation == 'blackhat':
            return cv2.morphologyEx(image, cv2.MORPH_BLACKHAT, kernel)
        else:
            raise ValueError("Invalid morphological operation")
    
    def analyze_texture(self, image: np.ndarray, method: str = 'lbp') -> np.ndarray:
        """
        Texture analysis methods
        method: 'lbp' (Local Binary Patterns), 'glcm' (Gray Level Co-occurrence Matrix)
        """
        if len(image.shape) > 2:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        if method == 'lbp':
            from skimage.feature import local_binary_pattern
            # LBP parameters
            radius = 3
            n_points = 8 * radius
            lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
            return lbp.astype(np.uint8)
        elif method == 'glcm':
            from skimage.feature import graycomatrix, graycoprops
            # Compute GLCM
            glcm = graycomatrix(gray, distances=[5], angles=[0], levels=256, symmetric=True, normed=True)
            # Calculate texture properties
            contrast = graycoprops(glcm, 'contrast')[0, 0]
            dissimilarity = graycoprops(glcm, 'dissimilarity')[0, 0]
            homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
            energy = graycoprops(glcm, 'energy')[0, 0]
            
            # Return a simple visualization (contrast map)
            return np.full_like(gray, contrast * 255 / np.max([contrast, dissimilarity, homogeneity, energy]))
        else:
            raise ValueError("Invalid texture analysis method")
    
    def demonstrate_all(self, image_path: str) -> dict:
        """Demonstrate all image processing techniques on a given image"""
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        results = {}
        results['original'] = image
        
        # Filtering
        results['gaussian_filter'] = self.apply_gaussian_filter(image)
        results['median_filter'] = self.apply_median_filter(image)
        results['bilateral_filter'] = self.apply_bilateral_filter(image)
        
        # Thresholding
        results['binary_threshold'] = self.apply_threshold(image, 'binary')
        results['otsu_threshold'] = self.apply_threshold(image, 'otsu')
        results['adaptive_threshold'] = self.apply_threshold(image, 'adaptive_gaussian')
        
        # Edge detection
        results['canny_edges'] = self.detect_edges(image, 'canny')
        results['sobel_edges'] = self.detect_edges(image, 'sobel')
        results['laplacian_edges'] = self.detect_edges(image, 'laplacian')
        
        # Corner detection
        results['harris_corners'] = self.detect_corners(image, 'harris')
        results['shi_tomasi_corners'] = self.detect_corners(image, 'shi_tomasi')
        
        # Morphological operations (on binary image)
        binary_img = self.apply_threshold(image, 'otsu')
        results['morphology_opening'] = self.apply_morphology(binary_img, 'opening')
        results['morphology_closing'] = self.apply_morphology(binary_img, 'closing')
        results['morphology_gradient'] = self.apply_morphology(binary_img, 'gradient')
        
        # Texture analysis
        results['lbp_texture'] = self.analyze_texture(image, 'lbp')
        results['glcm_texture'] = self.analyze_texture(image, 'glcm')
        
        return results
    
    def visualize_results(self, results: dict, save_path: Optional[str] = None):
        """Visualize all results in a grid with improved spacing and layout"""
        # Create figure with better spacing
        fig = plt.figure(figsize=(24, 20))
        fig.suptitle('Image Processing Techniques Demonstration', fontsize=20, fontweight='bold', y=0.995)
        
        # Define the order and titles for visualization
        items = [
            ('original', 'Original Image'),
            ('gaussian_filter', 'Gaussian Filter'),
            ('median_filter', 'Median Filter'),
            ('bilateral_filter', 'Bilateral Filter'),
            ('binary_threshold', 'Binary Threshold'),
            ('otsu_threshold', 'Otsu Threshold'),
            ('adaptive_threshold', 'Adaptive Threshold'),
            ('canny_edges', 'Canny Edges'),
            ('sobel_edges', 'Sobel Edges'),
            ('laplacian_edges', 'Laplacian Edges'),
            ('harris_corners', 'Harris Corners'),
            ('shi_tomasi_corners', 'Shi-Tomasi Corners'),
            ('morphology_opening', 'Morphology Opening'),
            ('morphology_closing', 'Morphology Closing'),
            ('morphology_gradient', 'Morphology Gradient'),
            ('lbp_texture', 'LBP Texture'),
            ('glcm_texture', 'GLCM Texture'),
        ]
        
        # Create grid with proper spacing - adjust top margin for headers
        gs = fig.add_gridspec(4, 5, hspace=0.35, wspace=0.25, 
                             left=0.05, right=0.95, top=0.90, bottom=0.05)
        
        for i, (key, title) in enumerate(items):
            if i >= 20:  # Maximum 20 subplots (4x5)
                break
            
            row = i // 5
            col = i % 5
            
            ax = fig.add_subplot(gs[row, col])
            
            if key in results:
                img = results[key]
                
                # Handle different image types
                if len(img.shape) == 3:
                    # Color image (BGR to RGB for matplotlib)
                    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                else:
                    # Grayscale image
                    ax.imshow(img, cmap='gray')
                
                ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
                ax.axis('off')
                
                # Add border around each subplot
                for spine in ax.spines.values():
                    spine.set_edgecolor('lightgray')
                    spine.set_linewidth(1)
                    spine.set_visible(True)
            else:
                # Hide subplot if no data
                ax.axis('off')
        
        # Add technique categories as text boxes - positioned below main title
        categories = [
            (0.2, 0.935, "FILTERING TECHNIQUES", 'lightblue'),
            (0.6, 0.935, "THRESHOLDING METHODS", 'lightgreen'),
            (0.2, 0.705, "EDGE DETECTION", 'lightyellow'),
            (0.6, 0.705, "CORNER DETECTION", 'lightpink'),
            (0.2, 0.475, "MORPHOLOGICAL OPS", 'lightcoral'),
            (0.6, 0.475, "TEXTURE ANALYSIS", 'lightsteelblue')
        ]
        
        for x, y, text, color in categories:
            fig.text(x, y, text, fontsize=9, fontweight='bold', 
                    bbox=dict(boxstyle="round,pad=0.25", facecolor=color, alpha=0.8),
                    ha='center', va='center')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        
        plt.show()

if __name__ == "__main__":
    # Example usage
    processor = ImageProcessor()
    
    # You can test with any image
    # results = processor.demonstrate_all('sample_images/test_image.jpg')
    # processor.visualize_results(results, 'output/image_processing_results.png')
    
    print("Image Processing module created successfully!")
    print("Available methods:")
    print("- Gaussian, Median, Bilateral filtering")
    print("- Binary, Otsu, Adaptive thresholding")
    print("- Canny, Sobel, Laplacian, Scharr edge detection")
    print("- Harris, Shi-Tomasi, SIFT, ORB corner detection")
    print("- Erosion, Dilation, Opening, Closing morphology")
    print("- LBP and GLCM texture analysis")