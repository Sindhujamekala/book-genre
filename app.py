"""
Book Genre Classification - Gradio App
Predicts book genre from description and metadata
Model: LinearSVC (98% accuracy)
"""

import gradio as gr
import pickle
import numpy as np
import pandas as pd
import re
import string
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import nltk
from scipy.sparse import hstack, csr_matrix
import warnings

warnings.filterwarnings('ignore')

# Download NLTK data
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

# Initialize preprocessing tools
STOP_WORDS = set(stopwords.words('english'))
STEMMER = PorterStemmer()

# Load models - INCLUDING SCALER (CRITICAL FIX!)
try:
    with open('D11_Book_Genre_best_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('D11_Book_Genre_tfidf.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    with open('D11_Book_Genre_label_encoder.pkl', 'rb') as f:
        label_encoder = pickle.load(f)
    with open('D11_Book_Genre_scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    print("✅ All models loaded successfully!")
except Exception as e:
    print(f"❌ Error loading models: {e}")
    raise


def clean_text(text):
    """Clean and preprocess text"""
    if not isinstance(text, str):
        return ""
    
    # Lowercase
    text = text.lower()
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Tokenize, remove stopwords, and stem
    tokens = text.split()
    tokens = [STEMMER.stem(word) for word in tokens if word not in STOP_WORDS]
    
    return ' '.join(tokens)


def predict_genre(title, author, year, pages, publisher, rating, reviews, description):
    """
    Predict book genre from input features
    
    Args:
        title: Book title
        author: Author name
        year: Publication year
        pages: Number of pages
        publisher: Publisher name
        rating: Book rating (out of 5)
        reviews: Number of reviews
        description: Book description
    
    Returns:
        Dictionary with predictions and confidence scores
    """
    try:
        # Validate inputs
        if not description or description.strip() == "":
            return {
                "error": "⚠️ Please provide a book description",
                "prediction": None,
                "confidence": None
            }
        
        # Clean text
        cleaned_desc = clean_text(description)
        
        # Transform text with TF-IDF
        tfidf_features = tfidf.transform([cleaned_desc])
        
        # Prepare numerical features - MUST MATCH TRAINING ORDER
        # Training order: year, pages, rating, reviews
        numerical_features = np.array([[
            float(year) if year else 1990,
            float(pages) if pages else 400,
            float(rating) if rating else 4.0,
            float(reviews) if reviews else 100000
        ]])
        
        # CRITICAL FIX: Scale numerical features using the saved scaler
        # This fixes the "always same genre" bug!
        numerical_scaled = scaler.transform(numerical_features)
        
        # Convert to sparse matrix
        numerical_sparse = csr_matrix(numerical_scaled)
        
        # Combine features (same way as training)
        X = hstack([tfidf_features, numerical_sparse])
        
        # Make prediction
        prediction = model.predict(X)[0]
        genre = label_encoder.inverse_transform([prediction])[0]
        
        # Get confidence scores if available
        confidence_scores = {}
        if hasattr(model, 'decision_function'):
            scores = model.decision_function(X)[0]
            # Normalize scores to probabilities (approximate)
            exp_scores = np.exp(scores - np.max(scores))
            probs = exp_scores / exp_scores.sum()
            
            # Create confidence dictionary
            for idx, genre_name in enumerate(label_encoder.classes_):
                confidence_scores[genre_name] = float(probs[idx])
        
        return {
            "prediction": genre,
            "confidence_scores": confidence_scores,
            "cleaned_description": cleaned_desc[:200] + "..." if len(cleaned_desc) > 200 else cleaned_desc
        }
    
    except Exception as e:
        return {
            "error": f"❌ Prediction error: {str(e)}",
            "prediction": None,
            "confidence": None
        }


def format_output(result):
    """Format prediction results for display"""
    if "error" in result:
        return result["error"], {}
    
    prediction = result["prediction"]
    confidence_scores = result.get("confidence_scores", {})
    
    # Sort confidence scores
    sorted_scores = dict(sorted(confidence_scores.items(), key=lambda x: x[1], reverse=True))
    
    # Create output text
    output_text = f"""
📚 **Predicted Genre: {prediction}**

📊 **Confidence Scores:**
"""
    
    for genre, score in sorted_scores.items():
        bar_length = int(score * 50)
        bar = "█" * bar_length + "░" * (50 - bar_length)
        emoji = "🎯" if genre == prediction else "  "
        output_text += f"\n{emoji} {genre:15s} {bar} {score*100:.1f}%"
    
    return output_text, sorted_scores


def predict_and_format(title, author, year, pages, publisher, rating, reviews, description):
    """Combined prediction and formatting function"""
    result = predict_genre(title, author, year, pages, publisher, rating, reviews, description)
    output_text, confidence_dict = format_output(result)
    return output_text, confidence_dict


# Gradio Interface
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 📚 Book Genre Classifier
    ### Predict book genres using AI with 98% accuracy
    
    This model classifies books into **9 genres**: Biography, Fiction, History, Horror, Mystery, 
    Non-Fiction, Romance, Science Fiction, and Self-Help.
    
    **Model:** LinearSVC trained on 10,000 books | **Accuracy:** 98%
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📖 Book Details")
            
            title_input = gr.Textbox(
                label="📕 Book Title",
                placeholder="e.g., The Martian",
                info="Enter the book title"
            )
            
            author_input = gr.Textbox(
                label="✍️ Author",
                placeholder="e.g., Andy Weir",
                info="Author name"
            )
            
            with gr.Row():
                year_input = gr.Number(
                    label="📅 Publication Year",
                    value=2014,
                    minimum=1900,
                    maximum=2025,
                    info="Year published"
                )
                pages_input = gr.Number(
                    label="📄 Number of Pages",
                    value=400,
                    minimum=1,
                    maximum=2000,
                    info="Total pages"
                )
            
            publisher_input = gr.Dropdown(
                label="📰 Publisher",
                choices=["Penguin Random House", "HarperCollins", "Simon & Schuster", 
                        "Macmillan", "Hachette", "Other"],
                value="Penguin Random House",
                info="Publishing house"
            )
            
            with gr.Row():
                rating_input = gr.Slider(
                    label="⭐ Rating",
                    minimum=0,
                    maximum=5,
                    value=4.0,
                    step=0.1,
                    info="Book rating (0-5)"
                )
                reviews_input = gr.Number(
                    label="👥 Number of Reviews",
                    value=100000,
                    info="Review count"
                )
            
            description_input = gr.Textbox(
                label="📝 Book Description",
                placeholder="Enter a detailed book description...",
                lines=8,
                info="The more detailed, the better the prediction"
            )
            
            with gr.Row():
                predict_btn = gr.Button("🎯 Predict Genre", variant="primary", size="lg")
                clear_btn = gr.ClearButton(
                    components=[title_input, author_input, year_input, pages_input,
                               publisher_input, rating_input, reviews_input, description_input],
                    value="🔄 Clear"
                )
        
        with gr.Column(scale=1):
            gr.Markdown("### 🎯 Prediction Results")
            
            output_text = gr.Textbox(
                label="Predicted Genre & Confidence",
                lines=15,
                interactive=False
            )
            
            confidence_plot = gr.Label(
                label="Top Predictions",
                num_top_classes=5
            )
    
    # Example inputs
    gr.Markdown("### 💡 Try These Examples")
    gr.Examples(
        examples=[
            [
                "The Martian",
                "Andy Weir",
                2014,
                369,
                "Penguin Random House",
                4.4,
                850000,
                "Six days ago, astronaut Mark Watney became one of the first people to walk on Mars. Now, he's sure he'll be the first person to die there. After a dust storm nearly kills him and forces his crew to evacuate while thinking him dead, Mark finds himself stranded and completely alone with no way to even signal Earth that he's alive. With limited supplies, he must use his ingenuity and engineering skills to survive on the hostile planet."
            ],
            [
                "Becoming",
                "Michelle Obama",
                2018,
                448,
                "Penguin Random House",
                4.6,
                920000,
                "In her memoir, a work of deep reflection and mesmerizing storytelling, Michelle Obama invites readers into her world, chronicling the experiences that have shaped her—from her childhood on the South Side of Chicago to her years as an executive balancing the demands of motherhood and work, to her time spent at the world's most famous address."
            ],
            [
                "The Shining",
                "Stephen King",
                1977,
                447,
                "Penguin Random House",
                4.2,
                750000,
                "Jack Torrance's new job at the Overlook Hotel is the perfect chance for a fresh start. As the off-season caretaker at the atmospheric old hotel, he'll have plenty of time to spend reconnecting with his family and working on his writing. But as the harsh winter weather sets in, the idyllic location feels ever more remote...and more sinister. And the only one to notice the strange and terrible forces gathering around the Overlook is Danny Torrance, a uniquely gifted five-year-old."
            ],
            [
                "Sapiens",
                "Yuval Noah Harari",
                2011,
                443,
                "HarperCollins",
                4.4,
                960000,
                "From a renowned historian comes a groundbreaking narrative of humanity's creation and evolution—a number one international best seller—that explores the ways in which biology and history have defined us and enhanced our understanding of what it means to be human. One hundred thousand years ago, at least six different species of humans inhabited Earth. Yet today there is only one—homo sapiens. What happened to the others? And what may happen to us?"
            ],
            [
                "Gone Girl",
                "Gillian Flynn",
                2012,
                422,
                "Penguin Random House",
                4.0,
                1200000,
                "On a warm summer morning in North Carthage, Missouri, it is Nick and Amy Dunne's fifth wedding anniversary. Presents are being wrapped and reservations are being made when Nick's clever and beautiful wife disappears. Husband-of-the-Year Nick isn't doing himself any favors with cringe-worthy daydreams about the slope and shape of his wife's head, but passages from Amy's diary reveal the alpha-girl perfectionist could have put anyone dangerously on edge."
            ]
        ],
        inputs=[title_input, author_input, year_input, pages_input, publisher_input,
                rating_input, reviews_input, description_input],
        outputs=[output_text, confidence_plot],
        fn=predict_and_format,
        cache_examples=False
    )
    
    # Connect the predict button
    predict_btn.click(
        fn=predict_and_format,
        inputs=[title_input, author_input, year_input, pages_input, publisher_input,
                rating_input, reviews_input, description_input],
        outputs=[output_text, confidence_plot]
    )
    
    gr.Markdown("""
    ---
    ### 📊 Model Information
    - **Algorithm:** LinearSVC (Support Vector Machine)
    - **Features:** TF-IDF text vectorization + numerical metadata
    - **Training Data:** 10,000 books
    - **Accuracy:** 98%
    - **Genres:** Biography, Fiction, History, Horror, Mystery, Non-Fiction, Romance, Science Fiction, Self-Help
    
    ### 🔬 How it works
    1. **Text Processing:** The description is cleaned, tokenized, and converted to TF-IDF features
    2. **Feature Engineering:** Metadata (year, pages, rating, reviews) is combined with text features
    3. **Classification:** LinearSVC model predicts the most likely genre
    4. **Confidence Scores:** Shows probability distribution across all genres
    
    ### 📈 Performance Highlights
    - Fiction: 97% F1-score
    - Science Fiction: 95% F1-score
    - Mystery: 98% F1-score
    - Horror: 99% F1-score
    - Biography: 99% F1-score
    - All genres achieve >95% accuracy
    """)

# Launch the app
if __name__ == "__main__":
    demo.launch()