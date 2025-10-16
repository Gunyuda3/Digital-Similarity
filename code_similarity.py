import ast
import tokenize
from io import StringIO
import difflib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import re

def check_code_similarity(code1, code2, language='auto', algorithm='tokens'):
    """
    Check similarity between two code snippets
    """
    if algorithm == 'tokens':
        return token_based_similarity(code1, code2)
    elif algorithm == 'ast':
        return ast_based_similarity(code1, code2)
    elif algorithm == 'levenshtein':
        return levenshtein_similarity(code1, code2)
    elif algorithm == 'cosine':
        return cosine_code_similarity(code1, code2)
    else:
        return combined_similarity(code1, code2)

def token_based_similarity(code1, code2):
    """Token-based code similarity"""
    try:
        # Tokenize both code snippets
        tokens1 = tokenize_code(code1)
        tokens2 = tokenize_code(code2)
        
        # Calculate Jaccard similarity
        set1, set2 = set(tokens1), set(tokens2)
        intersection = len(set1.intersection(set2))
        union = len(set1.union(set2))
        
        jaccard_sim = intersection / union if union > 0 else 0
        
        # Calculate sequence similarity
        seq_sim = sequence_similarity(tokens1, tokens2)
        
        # Combined score
        similarity = (jaccard_sim * 0.4 + seq_sim * 0.6) * 100
        
        return {
            'similarity_score': round(similarity, 2),
            'algorithm': 'token_based',
            'token_count1': len(tokens1),
            'token_count2': len(tokens2),
            'common_tokens': list(set1.intersection(set2))[:20],
            'analysis': get_similarity_level(similarity)
        }
    except Exception as e:
        return {
            'similarity_score': 0,
            'algorithm': 'token_based',
            'error': str(e)
        }

def tokenize_code(code):
    """Tokenize code while ignoring comments and whitespace"""
    try:
        tokens = []
        # Remove comments and strings
        code = remove_comments_and_strings(code)
        
        # Simple tokenization
        tokens = re.findall(r'[a-zA-Z_][a-zA-Z0-9_]*|[0-9]+|[+\-*/=<>!&|^~%]+|[:;.,(){}[\]]', code)
        
        # Filter out very common tokens
        common_tokens = {'if', 'else', 'for', 'while', 'return', 'def', 'class', 'import'}
        tokens = [t for t in tokens if t not in common_tokens and len(t) > 1]
        
        return tokens
    except:
        # Fallback: simple split
        return re.findall(r'\b\w+\b', code)

def remove_comments_and_strings(code):
    """Remove comments and string literals from code"""
    # Remove single-line comments
    code = re.sub(r'#.*$', '', code, flags=re.MULTILINE)
    # Remove multi-line comments
    code = re.sub(r"'''.*?'''", '', code, flags=re.DOTALL)
    code = re.sub(r'""".*?"""', '', code, flags=re.DOTALL)
    # Remove string literals
    code = re.sub(r'"[^"]*"', '""', code)
    code = re.sub(r"'[^']*'", "''", code)
    return code

def ast_based_similarity(code1, code2):
    """AST-based code similarity (for Python)"""
    try:
        # Parse ASTs
        tree1 = ast.parse(code1)
        tree2 = ast.parse(code2)
        
        # Extract structure features
        features1 = extract_ast_features(tree1)
        features2 = extract_ast_features(tree2)
        
        # Calculate similarity based on structure
        similarity = structural_similarity(features1, features2)
        
        return {
            'similarity_score': round(similarity * 100, 2),
            'algorithm': 'ast_based',
            'features1': features1,
            'features2': features2,
            'analysis': get_similarity_level(similarity * 100)
        }
    except Exception as e:
        return {
            'similarity_score': 0,
            'algorithm': 'ast_based',
            'error': f'AST parsing failed: {str(e)}'
        }

def extract_ast_features(tree):
    """Extract features from AST"""
    features = {
        'functions': 0,
        'classes': 0,
        'imports': 0,
        'loops': 0,
        'conditionals': 0,
        'assignments': 0
    }
    
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            features['functions'] += 1
        elif isinstance(node, ast.ClassDef):
            features['classes'] += 1
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            features['imports'] += 1
        elif isinstance(node, (ast.For, ast.While)):
            features['loops'] += 1
        elif isinstance(node, (ast.If, ast.IfExp)):
            features['conditionals'] += 1
        elif isinstance(node, ast.Assign):
            features['assignments'] += 1
    
    return features

def structural_similarity(features1, features2):
    """Calculate structural similarity between feature sets"""
    keys = list(features1.keys())
    vec1 = np.array([features1[k] for k in keys])
    vec2 = np.array([features2[k] for k in keys])
    
    # Normalize
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    if norm1 == 0 or norm2 == 0:
        return 0
    
    return np.dot(vec1, vec2) / (norm1 * norm2)

def levenshtein_similarity(code1, code2):
    """Levenshtein distance-based similarity"""
    # Normalize code
    code1 = normalize_code(code1)
    code2 = normalize_code(code2)
    
    # Calculate similarity ratio
    similarity = difflib.SequenceMatcher(None, code1, code2).ratio()
    
    return {
        'similarity_score': round(similarity * 100, 2),
        'algorithm': 'levenshtein',
        'analysis': get_similarity_level(similarity * 100)
    }

def cosine_code_similarity(code1, code2):
    """Cosine similarity for code"""
    # Create TF-IDF vectors
    vectorizer = TfidfVectorizer()
    try:
        tfidf_matrix = vectorizer.fit_transform([code1, code2])
        similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        
        return {
            'similarity_score': round(similarity * 100, 2),
            'algorithm': 'cosine',
            'analysis': get_similarity_level(similarity * 100)
        }
    except:
        return {'similarity_score': 0, 'algorithm': 'cosine'}

def sequence_similarity(seq1, seq2):
    """Calculate sequence similarity between two token sequences"""
    return difflib.SequenceMatcher(None, seq1, seq2).ratio()

def normalize_code(code):
    """Normalize code by removing extra whitespace and standardizing"""
    # Remove extra whitespace
    code = re.sub(r'\s+', ' ', code)
    # Remove comments
    code = re.sub(r'#.*$', '', code, flags=re.MULTILINE)
    return code.strip()

def combined_similarity(code1, code2):
    """Combined similarity using multiple algorithms"""
    results = []
    
    # Try different algorithms
    algorithms = [token_based_similarity, levenshtein_similarity]
    
    for algo in algorithms:
        try:
            result = algo(code1, code2)
            if 'similarity_score' in result:
                results.append(result['similarity_score'])
        except:
            continue
    
    if results:
        avg_similarity = sum(results) / len(results)
    else:
        avg_similarity = 0
    
    return {
        'similarity_score': round(avg_similarity, 2),
        'algorithm': 'combined',
        'component_scores': results,
        'analysis': get_similarity_level(avg_similarity)
    }

def get_similarity_level(score):
    """Get textual analysis of similarity score"""
    if score >= 90:
        return "Very High - Likely duplicated code"
    elif score >= 70:
        return "High - Significant similarity"
    elif score >= 50:
        return "Medium - Moderate similarity"
    elif score >= 30:
        return "Low - Some similarity"
    else:
        return "Very Low - Minimal similarity"

def extract_code_features(code):
    """Extract various features from code for analysis"""
    features = {
        'length': len(code),
        'lines': len(code.split('\n')),
        'tokens': len(tokenize_code(code)),
        'complexity': estimate_complexity(code)
    }
    return features

def estimate_complexity(code):
    """Simple complexity estimation"""
    complexity = 0
    complexity += code.count('if') + code.count('for') + code.count('while')
    complexity += code.count('def ') + code.count('class ')
    return complexity