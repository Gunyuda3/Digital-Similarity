from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os
from dotenv import load_dotenv
import uuid
import json
from datetime import datetime
import base64
from io import BytesIO

# Import utility functions
from utils.code_similarity import check_code_similarity, extract_code_features
from utils.text_similarity import check_text_similarity, preprocess_text
from utils.image_similarity import check_image_similarity, extract_image_features
from utils.repo_similarity import check_repo_similarity, analyze_github_repo
from models.database import save_check_result, get_check_history

load_dotenv()

app = Flask(__name__)
CORS(app)

# Konfigurasi
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size
app.config['UPLOAD_FOLDER'] = 'temp/uploads'
app.config['RESULTS_FOLDER'] = 'results'

# Buat folder jika belum ada
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)

@app.route('/')
def home():
    return jsonify({
        "message": "Similarity Suite API",
        "version": "1.0",
        "endpoints": {
            "code_similarity": "/api/code-similarity",
            "text_similarity": "/api/text-similarity", 
            "image_similarity": "/api/image-similarity",
            "repo_similarity": "/api/repo-similarity",
            "check_history": "/api/check-history",
            "health": "/api/health"
        }
    })

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({"status": "healthy", "timestamp": datetime.now().isoformat()})

# CODE SIMILARITY ENDPOINT
@app.route('/api/code-similarity', methods=['POST'])
def code_similarity_endpoint():
    try:
        if 'code1' not in request.form and 'file1' not in request.files:
            return jsonify({"error": "Either 'code1' or 'file1' must be provided"}), 400
        
        if 'code2' not in request.form and 'file2' not in request.files:
            return jsonify({"error": "Either 'code2' or 'file2' must be provided"}), 400

        # Process first code input
        code1 = request.form.get('code1', '')
        if 'file1' in request.files and request.files['file1'].filename:
            file1 = request.files['file1']
            file1_content = file1.read().decode('utf-8')
            code1 = file1_content if not code1 else code1 + "\n" + file1_content

        # Process second code input  
        code2 = request.form.get('code2', '')
        if 'file2' in request.files and request.files['file2'].filename:
            file2 = request.files['file2']
            file2_content = file2.read().decode('utf-8')
            code2 = file2_content if not code2 else code2 + "\n" + file2_content

        if not code1.strip() or not code2.strip():
            return jsonify({"error": "Both code inputs must contain content"}), 400

        language = request.form.get('language', 'auto')
        algorithm = request.form.get('algorithm', 'tokens')

        # Check code similarity
        result = check_code_similarity(code1, code2, language, algorithm)
        
        # Save result
        result_id = save_similarity_result('code', result, {
            'code1_preview': code1[:200] + '...' if len(code1) > 200 else code1,
            'code2_preview': code2[:200] + '...' if len(code2) > 200 else code2,
            'language': language,
            'algorithm': algorithm
        })
        result['result_id'] = result_id

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": f"Code similarity error: {str(e)}"}), 500

# TEXT SIMILARITY ENDPOINT
@app.route('/api/text-similarity', methods=['POST'])
def text_similarity_endpoint():
    try:
        if 'text1' not in request.form and 'file1' not in request.files:
            return jsonify({"error": "Either 'text1' or 'file1' must be provided"}), 400
        
        if 'text2' not in request.form and 'file2' not in request.files:
            return jsonify({"error": "Either 'text2' or 'file2' must be provided"}), 400

        # Process first text input
        text1 = request.form.get('text1', '')
        if 'file1' in request.files and request.files['file1'].filename:
            file1 = request.files['file1']
            file1_content = extract_text_from_file(file1)
            text1 = file1_content if not text1 else text1 + "\n" + file1_content

        # Process second text input
        text2 = request.form.get('text2', '')
        if 'file2' in request.files and request.files['file2'].filename:
            file2 = request.files['file2']
            file2_content = extract_text_from_file(file2)
            text2 = file2_content if not text2 else text2 + "\n" + file2_content

        if not text1.strip() or not text2.strip():
            return jsonify({"error": "Both text inputs must contain content"}), 400

        algorithm = request.form.get('algorithm', 'cosine')
        language = request.form.get('language', 'english')

        # Check text similarity
        result = check_text_similarity(text1, text2, algorithm, language)
        
        # Save result
        result_id = save_similarity_result('text', result, {
            'text1_preview': text1[:200] + '...' if len(text1) > 200 else text1,
            'text2_preview': text2[:200] + '...' if len(text2) > 200 else text2,
            'algorithm': algorithm,
            'language': language
        })
        result['result_id'] = result_id

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": f"Text similarity error: {str(e)}"}), 500

# IMAGE SIMILARITY ENDPOINT
@app.route('/api/image-similarity', methods=['POST'])
def image_similarity_endpoint():
    try:
        if 'image1' not in request.files or 'image2' not in request.files:
            return jsonify({"error": "Both image1 and image2 files are required"}), 400

        image1 = request.files['image1']
        image2 = request.files['image2']

        if not image1.filename or not image2.filename:
            return jsonify({"error": "Both image files must be provided"}), 400

        # Save images temporarily
        image1_path = save_temp_file(image1)
        image2_path = save_temp_file(image2)

        try:
            # Check image similarity
            algorithm = request.form.get('algorithm', 'phash')
            result = check_image_similarity(image1_path, image2_path, algorithm)
            
            # Convert images to base64 for preview
            result['image1_preview'] = image_to_base64(image1_path)
            result['image2_preview'] = image_to_base64(image2_path)
            
            # Save result
            result_id = save_similarity_result('image', result, {
                'algorithm': algorithm,
                'image1_name': image1.filename,
                'image2_name': image2.filename
            })
            result['result_id'] = result_id

            return jsonify(result)
        finally:
            # Cleanup temp files
            if os.path.exists(image1_path):
                os.remove(image1_path)
            if os.path.exists(image2_path):
                os.remove(image2_path)

    except Exception as e:
        return jsonify({"error": f"Image similarity error: {str(e)}"}), 500

# REPOSITORY SIMILARITY ENDPOINT
@app.route('/api/repo-similarity', methods=['POST'])
def repo_similarity_endpoint():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "JSON data required"}), 400

        repo1_url = data.get('repo1_url')
        repo2_url = data.get('repo2_url')
        
        if not repo1_url or not repo2_url:
            return jsonify({"error": "Both repo1_url and repo2_url are required"}), 400

        analysis_type = data.get('analysis_type', 'structure')
        file_extensions = data.get('file_extensions', ['py', 'js', 'java', 'cpp'])

        # Check repository similarity
        result = check_repo_similarity(repo1_url, repo2_url, analysis_type, file_extensions)
        
        # Save result
        result_id = save_similarity_result('repository', result, {
            'repo1_url': repo1_url,
            'repo2_url': repo2_url,
            'analysis_type': analysis_type,
            'file_extensions': file_extensions
        })
        result['result_id'] = result_id

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": f"Repository similarity error: {str(e)}"}), 500

@app.route('/api/check-history', methods=['GET'])
def get_check_history_endpoint():
    try:
        check_type = request.args.get('type', 'all')
        limit = int(request.args.get('limit', 10))
        
        history = get_check_history(check_type, limit)
        return jsonify({"history": history})
    except Exception as e:
        return jsonify({"error": f"Error retrieving history: {str(e)}"}), 500

# UTILITY FUNCTIONS
def extract_text_from_file(file):
    """Extract text from various file formats"""
    from utils.text_similarity import extract_text_from_file as extract_text
    return extract_text(file)

def save_temp_file(file):
    """Save uploaded file temporarily"""
    file_id = str(uuid.uuid4())
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{file_id}_{file.filename}")
    file.save(file_path)
    return file_path

def image_to_base64(image_path):
    """Convert image to base64 for preview"""
    try:
        with open(image_path, 'rb') as img_file:
            return base64.b64encode(img_file.read()).decode('utf-8')
    except:
        return None

def save_similarity_result(check_type, result, metadata):
    """Save similarity check result"""
    result_id = str(uuid.uuid4())
    
    full_result = {
        'result_id': result_id,
        'check_type': check_type,
        'timestamp': datetime.now().isoformat(),
        'similarity_score': result.get('similarity_score', 0),
        'metadata': metadata,
        'result': result
    }
    
    save_check_result(result_id, full_result)
    return result_id

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
    app = Flask(__name__)
CORS(app)

# Konfigurasi
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size
app.config['UPLOAD_FOLDER'] = 'temp/uploads'
app.config['RESULTS_FOLDER'] = 'results'

# Buat folder jika belum ada
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)

@app.route('/')
def home():
    return jsonify({
        "message": "Similarity Suite API",
        "version": "1.0",
        "endpoints": {
            "code_similarity": "/api/code-similarity",
            "text_similarity": "/api/text-similarity", 
            "image_similarity": "/api/image-similarity",
            "repo_similarity": "/api/repo-similarity",
            "check_history": "/api/check-history",
            "health": "/api/health"
        }
    })

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({"status": "healthy", "timestamp": datetime.now().isoformat()})

# CODE SIMILARITY ENDPOINT
@app.route('/api/code-similarity', methods=['POST'])
def code_similarity_endpoint():
    try:
        if 'code1' not in request.form and 'file1' not in request.files:
            return jsonify({"error": "Either 'code1' or 'file1' must be provided"}), 400
        
        if 'code2' not in request.form and 'file2' not in request.files:
            return jsonify({"error": "Either 'code2' or 'file2' must be provided"}), 400

        # Process first code input
        code1 = request.form.get('code1', '')
        if 'file1' in request.files and request.files['file1'].filename:
            file1 = request.files['file1']
            file1_content = file1.read().decode('utf-8')
            code1 = file1_content if not code1 else code1 + "\n" + file1_content

        # Process second code input  
        code2 = request.form.get('code2', '')
        if 'file2' in request.files and request.files['file2'].filename:
            file2 = request.files['file2']
            file2_content = file2.read().decode('utf-8')
            code2 = file2_content if not code2 else code2 + "\n" + file2_content

        if not code1.strip() or not code2.strip():
            return jsonify({"error": "Both code inputs must contain content"}), 400

        language = request.form.get('language', 'auto')
        algorithm = request.form.get('algorithm', 'tokens')

        # Check code similarity
        result = check_code_similarity(code1, code2, language, algorithm)
        
        # Save result
        result_id = save_similarity_result('code', result, {
            'code1_preview': code1[:200] + '...' if len(code1) > 200 else code1,
            'code2_preview': code2[:200] + '...' if len(code2) > 200 else code2,
            'language': language,
            'algorithm': algorithm
        })
        result['result_id'] = result_id

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": f"Code similarity error: {str(e)}"}), 500

# TEXT SIMILARITY ENDPOINT
@app.route('/api/text-similarity', methods=['POST'])
def text_similarity_endpoint():
    try:
        if 'text1' not in request.form and 'file1' not in request.files:
            return jsonify({"error": "Either 'text1' or 'file1' must be provided"}), 400
        
        if 'text2' not in request.form and 'file2' not in request.files:
            return jsonify({"error": "Either 'text2' or 'file2' must be provided"}), 400

        # Process first text input
        text1 = request.form.get('text1', '')
        if 'file1' in request.files and request.files['file1'].filename:
            file1 = request.files['file1']
            file1_content = extract_text_from_file(file1)
            text1 = file1_content if not text1 else text1 + "\n" + file1_content

        # Process second text input
        text2 = request.form.get('text2', '')
        if 'file2' in request.files and request.files['file2'].filename:
            file2 = request.files['file2']
            file2_content = extract_text_from_file(file2)
            text2 = file2_content if not text2 else text2 + "\n" + file2_content

        if not text1.strip() or not text2.strip():
            return jsonify({"error": "Both text inputs must contain content"}), 400

        algorithm = request.form.get('algorithm', 'cosine')
        language = request.form.get('language', 'english')

        # Check text similarity
        result = check_text_similarity(text1, text2, algorithm, language)
        
        # Save result
        result_id = save_similarity_result('text', result, {
            'text1_preview': text1[:200] + '...' if len(text1) > 200 else text1,
            'text2_preview': text2[:200] + '...' if len(text2) > 200 else text2,
            'algorithm': algorithm,
            'language': language
        })
        result['result_id'] = result_id

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": f"Text similarity error: {str(e)}"}), 500

# IMAGE SIMILARITY ENDPOINT
@app.route('/api/image-similarity', methods=['POST'])
def image_similarity_endpoint():
    try:
        if 'image1' not in request.files or 'image2' not in request.files:
            return jsonify({"error": "Both image1 and image2 files are required"}), 400

        image1 = request.files['image1']
        image2 = request.files['image2']

        if not image1.filename or not image2.filename:
            return jsonify({"error": "Both image files must be provided"}), 400

        # Save images temporarily
        image1_path = save_temp_file(image1)
        image2_path = save_temp_file(image2)

        try:
            # Check image similarity
            algorithm = request.form.get('algorithm', 'phash')
            result = check_image_similarity(image1_path, image2_path, algorithm)
            
            # Convert images to base64 for preview
            result['image1_preview'] = image_to_base64(image1_path)
            result['image2_preview'] = image_to_base64(image2_path)
            
            # Save result
            result_id = save_similarity_result('image', result, {
                'algorithm': algorithm,
                'image1_name': image1.filename,
                'image2_name': image2.filename
            })
            result['result_id'] = result_id

            return jsonify(result)
        finally:
            # Cleanup temp files
            if os.path.exists(image1_path):
                os.remove(image1_path)
            if os.path.exists(image2_path):
                os.remove(image2_path)

    except Exception as e:
        return jsonify({"error": f"Image similarity error: {str(e)}"}), 500

# REPOSITORY SIMILARITY ENDPOINT
@app.route('/api/repo-similarity', methods=['POST'])
def repo_similarity_endpoint():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "JSON data required"}), 400

        repo1_url = data.get('repo1_url')
        repo2_url = data.get('repo2_url')
        
        if not repo1_url or not repo2_url:
            return jsonify({"error": "Both repo1_url and repo2_url are required"}), 400

        analysis_type = data.get('analysis_type', 'structure')
        file_extensions = data.get('file_extensions', ['py', 'js', 'java', 'cpp'])

        # Check repository similarity
        result = check_repo_similarity(repo1_url, repo2_url, analysis_type, file_extensions)
        
        # Save result
        result_id = save_similarity_result('repository', result, {
            'repo1_url': repo1_url,
            'repo2_url': repo2_url,
            'analysis_type': analysis_type,
            'file_extensions': file_extensions
        })
        result['result_id'] = result_id

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": f"Repository similarity error: {str(e)}"}), 500

@app.route('/api/check-history', methods=['GET'])
def get_check_history_endpoint():
    try:
        check_type = request.args.get('type', 'all')
        limit = int(request.args.get('limit', 10))
        
        history = get_check_history(check_type, limit)
        return jsonify({"history": history})
    except Exception as e:
        return jsonify({"error": f"Error retrieving history: {str(e)}"}), 500

# UTILITY FUNCTIONS
def extract_text_from_file(file):
    """Extract text from various file formats"""
    from utils.text_similarity import extract_text_from_file as extract_text
    return extract_text(file)

def save_temp_file(file):
    """Save uploaded file temporarily"""
    file_id = str(uuid.uuid4())
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{file_id}_{file.filename}")
    file.save(file_path)
    return file_path

def image_to_base64(image_path):
    """Convert image to base64 for preview"""
    try:
        with open(image_path, 'rb') as img_file:
            return base64.b64encode(img_file.read()).decode('utf-8')
    except:
        return None

def save_similarity_result(check_type, result, metadata):
    """Save similarity check result"""
    result_id = str(uuid.uuid4())
    
    full_result = {
        'result_id': result_id,
        'check_type': check_type,
        'timestamp': datetime.now().isoformat(),
        'similarity_score': result.get('similarity_score', 0),
        'metadata': metadata,
        'result': result
    }
    
    save_check_result(result_id, full_result)
    return result_id

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000