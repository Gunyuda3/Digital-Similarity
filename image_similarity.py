import cv2
import numpy as np
from PIL import Image
import imagehash
from skimage.metrics import structural_similarity as ssim
import os

def check_image_similarity(image1_path, image2_path, algorithm='phash'):
    """
    Check similarity between two images
    """
    try:
        if algorithm == 'phash':
            return perceptual_hash_similarity(image1_path, image2_path)
        elif algorithm == 'ssim':
            return structural_similarity(image1_path, image2_path)
        elif algorithm == 'histogram':
            return histogram_similarity(image1_path, image2_path)
        elif algorithm == 'orb':
            return feature_based_similarity(image1_path, image2_path)
        else:
            return combined_image_similarity(image1_path, image2_path)
    except Exception as e:
        return {
            'similarity_score': 0,
            'algorithm': algorithm,
            'error': str(e)
        }

def perceptual_hash_similarity(image1_path, image2_path):
    """Perceptual hash similarity"""
    try:
        # Load images
        image1 = Image.open(image1_path)
        image2 = Image.open(image2_path)
        
        # Calculate perceptual hashes
        hash1 = imagehash.phash(image1)
        hash2 = imagehash.phash(image2)
        
        # Calculate similarity (0 = identical, higher = more different)
        hamming_distance = hash1 - hash2
        similarity = max(0, 100 - (hamming_distance * 100 / 64))  # Convert to percentage
        
        return {
            'similarity_score': round(similarity, 2),
            'algorithm': 'perceptual_hash',
            'hash1': str(hash1),
            'hash2': str(hash2),
            'hamming_distance': hamming_distance,
            'analysis': get_image_similarity_level(similarity)
        }
    except Exception as e:
        return {'similarity_score': 0, 'algorithm': 'perceptual_hash', 'error': str(e)}

def structural_similarity(image1_path, image2_path):
    """Structural Similarity Index (SSIM)"""
    try:
        # Load images as grayscale
        image1 = cv2.imread(image1_path, cv2.IMREAD_GRAYSCALE)
        image2 = cv2.imread(image2_path, cv2.IMREAD_GRAYSCALE)
        
        # Resize images to same dimensions
        if image1.shape != image2.shape:
            # Resize to smaller dimensions
            min_height = min(image1.shape[0], image2.shape[0])
            min_width = min(image1.shape[1], image2.shape[1])
            image1 = cv2.resize(image1, (min_width, min_height))
            image2 = cv2.resize(image2, (min_width, min_height))
        
        # Calculate SSIM
        similarity_index, _ = ssim(image1, image2, full=True)
        similarity = max(0, similarity_index * 100)
        
        return {
            'similarity_score': round(similarity, 2),
            'algorithm': 'structural_similarity',
            'analysis': get_image_similarity_level(similarity)
        }
    except Exception as e:
        return {'similarity_score': 0, 'algorithm': 'structural_similarity', 'error': str(e)}

def histogram_similarity(image1_path, image2_path):
    """Histogram-based similarity"""
    try:
        # Load images
        image1 = cv2.imread(image1_path)
        image2 = cv2.imread(image2_path)
        
        # Resize images to same dimensions
        if image1.shape != image2.shape:
            min_height = min(image1.shape[0], image2.shape[0])
            min_width = min(image1.shape[1], image2.shape[1])
            image1 = cv2.resize(image1, (min_width, min_height))
            image2 = cv2.resize(image2, (min_width, min_height))
        
        # Calculate histograms
        hist1 = cv2.calcHist([image1], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
        hist2 = cv2.calcHist([image2], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
        
        # Normalize histograms
        cv2.normalize(hist1, hist1)
        cv2.normalize(hist2, hist2)
        
        # Calculate correlation
        similarity = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
        similarity = max(0, (similarity + 1) * 50)  # Convert to percentage
        
        return {
            'similarity_score': round(similarity, 2),
            'algorithm': 'histogram',
            'analysis': get_image_similarity_level(similarity)
        }
    except Exception as e:
        return {'similarity_score': 0, 'algorithm': 'histogram', 'error': str(e)}

def feature_based_similarity(image1_path, image2_path):
    """Feature-based similarity using ORB"""
    try:
        # Load images as grayscale
        image1 = cv2.imread(image1_path, cv2.IMREAD_GRAYSCALE)
        image2 = cv2.imread(image2_path, cv2.IMREAD_GRAYSCALE)
        
        # Initialize ORB detector
        orb = cv2.ORB_create()