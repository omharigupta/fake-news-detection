"""
Streamlit Web Dashboard for Fake News Detection
Interactive UI for Model Testing and Visualization
"""

import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import json
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Fake News Detection System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .fake-news {
        background-color: #fee;
        border-left: 5px solid #f44;
    }
    .real-news {
        background-color: #efe;
        border-left: 5px solid #4f4;
    }
</style>
""", unsafe_allow_html=True)

# API Configuration
API_URL = "http://localhost:8000"


def check_api_health():
    """Check if API is running"""
    try:
        response = requests.get(f"{API_URL}/")
        return response.status_code == 200
    except:
        return False


def predict_text(text, model_type="bert", return_explanation=False):
    """Make prediction via API"""
    try:
        response = requests.post(
            f"{API_URL}/predict",
            json={
                "text": text,
                "model_type": model_type,
                "return_explanation": return_explanation
            }
        )
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"API Error: {response.text}")
            return None
    except Exception as e:
        st.error(f"Connection Error: {e}")
        return None


def main():
    # Header
    st.markdown('<h1 class="main-header">🔍 Advanced Fake News Detection System</h1>', unsafe_allow_html=True)
    st.markdown("### MTech-Level Multi-Model AI System with Explainable AI")
    
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/000000/news.png", width=100)
        st.title("⚙️ Settings")
        
        # Check API status
        api_status = check_api_health()
        if api_status:
            st.success("✅ API Connected")
        else:
            st.error("❌ API Disconnected")
            st.info("Please start the API server:\n```bash\npython api/api.py\n```")
        
        # Model selection
        model_type = st.selectbox(
            "Select Model",
            ["bert", "roberta", "distilbert", "ensemble"],
            help="Choose the AI model for prediction"
        )
        
        # Explainability
        show_explanation = st.checkbox(
            "Show Explanation",
            value=False,
            help="Display AI reasoning (LIME/Attention)"
        )
        
        st.markdown("---")
        st.markdown("### 📊 About")
        st.info("""
        This system uses state-of-the-art transformer models:
        - **BERT**: Bidirectional Encoder
        - **RoBERTa**: Optimized BERT
        - **DistilBERT**: Lightweight BERT
        - **Ensemble**: Combined models
        """)
    
    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["🔍 Single Prediction", "📝 Batch Analysis", "📈 Model Performance", "ℹ️ About"])
    
    with tab1:
        st.header("Single Text Analysis")
        
        # Example texts
        examples = {
            "Select an example...": "",
            "Example 1 - Fake": "Scientists have discovered that the Earth is actually flat and NASA has been lying to us all along!",
            "Example 2 - Real": "The Federal Reserve announced today that it will maintain interest rates at current levels following the latest economic data.",
            "Example 3 - Fake": "Breaking: Drinking coffee cures all types of cancer, according to a study that doesn't exist!",
            "Example 4 - Real": "The stock market closed higher today as investors reacted positively to strong corporate earnings reports."
        }
        
        selected_example = st.selectbox("Try an example:", list(examples.keys()))
        
        # Text input
        default_text = examples[selected_example] if selected_example != "Select an example..." else ""
        user_text = st.text_area(
            "Enter news text to analyze:",
            value=default_text,
            height=150,
            placeholder="Paste or type the news article here..."
        )
        
        col1, col2, col3 = st.columns([1, 1, 3])
        with col1:
            analyze_button = st.button("🔍 Analyze", type="primary", use_container_width=True)
        with col2:
            clear_button = st.button("🗑️ Clear", use_container_width=True)
        
        if clear_button:
            st.rerun()
        
        if analyze_button and user_text:
            with st.spinner("Analyzing with AI models..."):
                result = predict_text(user_text, model_type, show_explanation)
                
                if result:
                    # Display prediction
                    prediction = result['prediction']
                    confidence = result['confidence']
                    
                    # Prediction box
                    box_class = "fake-news" if prediction == "Fake" else "real-news"
                    st.markdown(f"""
                    <div class="prediction-box {box_class}">
                        <h2>{'🚨 FAKE NEWS DETECTED' if prediction == 'Fake' else '✅ LIKELY REAL NEWS'}</h2>
                        <h3>Confidence: {confidence*100:.2f}%</h3>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Metrics
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Prediction", prediction)
                    with col2:
                        st.metric("Confidence", f"{confidence*100:.1f}%")
                    with col3:
                        st.metric("Model", model_type.upper())
                    
                    # Probability distribution
                    st.subheader("📊 Probability Distribution")
                    probs_df = pd.DataFrame({
                        'Class': list(result['probabilities'].keys()),
                        'Probability': list(result['probabilities'].values())
                    })
                    
                    fig = px.bar(
                        probs_df,
                        x='Class',
                        y='Probability',
                        color='Class',
                        color_discrete_map={'Fake': '#ff4444', 'Real': '#44ff44'},
                        text='Probability'
                    )
                    fig.update_traces(texttemplate='%{text:.2%}', textposition='outside')
                    fig.update_layout(showlegend=False, yaxis_range=[0, 1])
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Explanation
                    if show_explanation and result.get('explanation'):
                        st.subheader("🧠 AI Explanation")
                        st.info("These are the words the AI focused on when making its decision:")
                        
                        explanation = result['explanation']
                        if 'top_attended_tokens' in explanation:
                            tokens_df = pd.DataFrame(
                                explanation['top_attended_tokens'],
                                columns=['Token', 'Attention Weight']
                            )
                            st.dataframe(tokens_df, use_container_width=True)
                    
                    # Save result
                    if st.button("💾 Save Result"):
                        results_dir = Path("results/predictions")
                        results_dir.mkdir(parents=True, exist_ok=True)
                        
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        filename = results_dir / f"prediction_{timestamp}.json"
                        
                        with open(filename, 'w') as f:
                            json.dump(result, f, indent=2)
                        
                        st.success(f"✅ Result saved to {filename}")
    
    with tab2:
        st.header("Batch Text Analysis")
        st.info("Upload a CSV file with a 'text' column to analyze multiple news articles at once.")
        
        uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])
        
        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            st.write(f"Loaded {len(df)} articles")
            st.dataframe(df.head())
            
            if 'text' in df.columns:
                if st.button("🚀 Analyze All"):
                    progress_bar = st.progress(0)
                    results = []
                    
                    for idx, text in enumerate(df['text']):
                        result = predict_text(text, model_type)
                        if result:
                            results.append({
                                'text': text[:100] + '...',
                                'prediction': result['prediction'],
                                'confidence': result['confidence']
                            })
                        progress_bar.progress((idx + 1) / len(df))
                    
                    results_df = pd.DataFrame(results)
                    st.success(f"✅ Analyzed {len(results)} articles")
                    
                    # Summary statistics
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        fake_count = sum(results_df['prediction'] == 'Fake')
                        st.metric("Fake News", fake_count)
                    with col2:
                        real_count = sum(results_df['prediction'] == 'Real')
                        st.metric("Real News", real_count)
                    with col3:
                        avg_conf = results_df['confidence'].mean()
                        st.metric("Avg Confidence", f"{avg_conf*100:.1f}%")
                    
                    # Results table
                    st.dataframe(results_df, use_container_width=True)
                    
                    # Download results
                    csv = results_df.to_csv(index=False)
                    st.download_button(
                        "📥 Download Results",
                        csv,
                        "batch_results.csv",
                        "text/csv"
                    )
            else:
                st.error("CSV must contain a 'text' column")
    
    with tab3:
        st.header("Model Performance Metrics")
        
        # Load performance data if available
        results_path = Path("results/training_results.json")
        if results_path.exists():
            with open(results_path, 'r') as f:
                performance_data = json.load(f)
            
            # Create comparison chart
            models = list(performance_data.keys())
            accuracies = [performance_data[m]['test_acc'] for m in models]
            f1_scores = [performance_data[m]['test_metrics']['f1'] for m in models]
            
            comparison_df = pd.DataFrame({
                'Model': models,
                'Accuracy': accuracies,
                'F1 Score': f1_scores
            })
            
            fig = go.Figure()
            fig.add_trace(go.Bar(name='Accuracy', x=comparison_df['Model'], y=comparison_df['Accuracy']))
            fig.add_trace(go.Bar(name='F1 Score', x=comparison_df['Model'], y=comparison_df['F1 Score']))
            fig.update_layout(barmode='group', title='Model Performance Comparison')
            st.plotly_chart(fig, use_container_width=True)
            
            # Detailed metrics table
            st.subheader("Detailed Metrics")
            st.dataframe(comparison_df, use_container_width=True)
        else:
            st.warning("No performance data available. Please train the models first.")
    
    with tab4:
        st.header("About This System")
        
        st.markdown("""
        ## 🎓 MTech-Level Fake News Detection System
        
        ### Features
        - **Multi-Model Architecture**: BERT, RoBERTa, DistilBERT, and Ensemble
        - **Explainable AI**: LIME and Attention-based explanations
        - **Real-time Predictions**: Fast inference via REST API
        - **Batch Processing**: Analyze multiple articles simultaneously
        - **Production-Ready**: Scalable architecture with MLflow tracking
        
        ### Technology Stack
        - **Deep Learning**: PyTorch, Transformers
        - **API**: FastAPI
        - **Frontend**: Streamlit
        - **Explainability**: LIME, SHAP
        - **Experiment Tracking**: MLflow
        
        ### Models
        1. **BERT** (Bidirectional Encoder Representations from Transformers)
        2. **RoBERTa** (Robustly Optimized BERT)
        3. **DistilBERT** (Distilled BERT - 40% smaller, 60% faster)
        4. **Ensemble** (Weighted combination of all models)
        
        ### Research Components
        - Cross-validation with statistical significance
        - Comprehensive evaluation metrics (Accuracy, Precision, Recall, F1, ROC-AUC, MCC, Kappa)
        - Attention visualization
        - Feature importance analysis
        - Error analysis and failure case studies
        
        ### Citation
        If you use this system in your research, please cite:
        ```
        @misc{fakenews2024,
          title={Advanced Fake News Detection using Multi-Model Ensemble and Explainable AI},
          author={MTech Research Project},
          year={2024}
        }
        ```
        """)


if __name__ == "__main__":
    main()
