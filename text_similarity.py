import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
import PyPDF2
from docx import Document
import difflib
import jaccard
import numpy as np

# Download NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

def check_text_similarity(text1, text2, algorithm='cosine', language='english'):
    """
    Check similarity between two text documents
    """
    if algorithm == 'cosine':
        return cosine_text_similarity(text1, text2, language)
    elif algorithm == 'jaccard':
        return jaccard_similarity(text1, text2, language)
    elif algorithm == 'levenshtein':
        return levenshtein_text_similarity(text1, text2)
    elif algorithm == 'word_embedding':
        return word_embedding_similarity(text1, text2, language)
    else:
        return combined_text_similarity(text1, text2, language)

def preprocess_text(text, language='english'):
    """Preprocess text for similarity checking"""
    # Convert to lowercase
    text = text.lower()
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Remove numbers
    text = re.sub(r'\d+', '', text)
    
    # Tokenize
    tokens = word_tokenize(text)
    
    # Remove stopwords
    if language == 'english':
        stop_words = set(stopwords.words('english'))
    elif language == 'indonesian':
        try:
            stop_words = set(stopwords.words('indonesian'))
        except:
            stop_words = set(stopwords.words('english'))
    else:
        stop_words = set()
    
    filtered_tokens = [word for word in tokens if word not in stop_words and len(word) > 2]
    
    # Lemmatization
    lemmatizer = WordNetLemmatizer()
    lemmatized_tokens = [lemmatizer.lemmatize(word) for word in filtered_tokens]
    
    return ' '.join(lemmatized_tokens)

def cosine_text_similarity(text1, text2, language='english'):
    """Cosine similarity for text"""
    # Preprocess texts
    processed1 = preprocess_text(text1, language)
    processed2 = preprocess_text(text2, language)
    
    # Create TF-IDF vectors
    vectorizer = TfidfVectorizer()
    try:
        tfidf_matrix = vectorizer.fit_transform([processed1, processed2])
        similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        
        # Get common words
        words1 = set(processed1.split())
        words2 = set(processed2.split())
        common_words = list(words1.intersection(words2))[:20]
        
        return {
            'similarity_score': round(similarity * 100, 2),
            'algorithm': 'cosine',
            'common_words': common_words,
            'word_count1': len(words1),
            'word_count2': len(words2),
            'analysis': get_text_similarity_level(similarity * 100)
        }
    except Exception as e:
        return {'similarity_score': 0, 'algorithm': 'cosine', 'error': str(e)}

def jaccard_similarity(text1, text2, language='english'):
    """Jaccard similarity for text"""
    processed1 = preprocess_text(text1, language)
    processed2 = preprocess_text(text2, language)
    
    words1 = set(processed1.split())
    words2 = set(processed2.split())
    
    intersection = len(words1.intersection(words2))
    union = len(words1.union(words2))
    
    similarity = intersection / union if union > 0 else 0
    
    return {
        'similarity_score': round(similarity * 100, 2),
        'algorithm': 'jaccard',
        'common_words': list(words1.intersection(words2))[:20],
        'unique_words1': list(words1 - words2)[:10],
        'unique_words2': list(words2 - words1)[:10],
        'analysis': get_text_similarity_level(similarity * 100)
    }

def levenshtein_text_similarity(text1, text2):
    """Levenshtein distance-based similarity for text"""
    similarity = difflib.SequenceMatcher(None, text1, text2).ratio()
    
    return {
        'similarity_score': round(similarity * 100, 2),
        'algorithm': 'levenshtein',
        'analysis': get_text_similarity_level(similarity * 100)
    }

def word_embedding_similarity(text1, text2, language='english'):
    """Simple word embedding similarity (using average vectors)"""
    processed1 = preprocess_text(text1, language)
    processed2 = preprocess_text(text2, language)
    
    words1 = processed1.split()
    words2 = processed2.split()
    
    # Simple character-based embeddings (in production, use Word2Vec/GloVe)
    def get_avg_vector(words):
        if not words:
            return np.zeros(10)
        vectors = []
        for word in words:
            # Simple character frequency vector
            vec = [ord(c) for c in word[:10]]
            vec.extend([0] * (10 - len(vec)))  # Pad to 10 dimensions
            vectors.append(vec)
        return np.mean(vectors, axis=0)
    
    vec1 = get_avg_vector(words1)
    vec2 = get_avg_vector(words2)
    
    # Cosine similarity
    similarity = cosine_similarity([vec1], [vec2])[0][0]
    
    return {
        'similarity_score': round(similarity * 100, 2),
        'algorithm': 'word_embedding',
        'analysis': get_text_similarity_level(similarity * 100)
    }

def combined_text_similarity(text1, text2, language='english'):
    """Combined similarity using multiple algorithms"""
    algorithms = [cosine_text_similarity, jaccard_similarity]
    results = []
    
    for algo in algorithms:
        try:
            result = algo(text1, text2, language)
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
        'analysis': get_text_similarity_level(avg_similarity)
    }

def get_text_similarity_level(score):
    """Get textual analysis of similarity score"""
    if score >= 80:
        return "Very High - Likely plagiarized or duplicated content"
    elif score >= 60:
        return "High - Significant content overlap"
    elif score >= 40:
        return "Medium - Moderate similarity"
    elif score >= 20:
        return "Low - Some common phrases"
    else:
        return "Very Low - Minimal similarity"

def extract_text_from_file(file):
    """Extract text from various file formats"""
    text = ""
    filename = file.filename.lower()
    
    try:
        if filename.endswith('.pdf'):
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
                
        elif filename.endswith(('.docx', '.doc')):
            doc = Document(file)
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
                
        elif filename.endswith('.txt'):
            text = file.read().decode('utf-8')
            
        else:
            # Try to read as text
            text = file.read().decode('utf-8', errors='ignore')
            
    except Exception as e:
        raise Exception(f"Error extracting text from file: {str(e)}")
    
    return text.strip()

def find_text_differences(text1, text2):
    """Find specific differences between two texts"""
    diff = difflib.unified_diff(
        text1.splitlines(),
        text2.splitlines(),
        lineterm='',
        fromfile='text1',
        tofile='text2'
    )
    
    differences = list(diff)
    return differences[:50]  # Return first 50 differences