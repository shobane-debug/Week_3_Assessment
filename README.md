# Week 3 – Weekly Assessment

## Deep Learning + NLP

### Project Overview

This project covers four major areas of Deep Learning and Natural Language Processing (NLP). All four assessment tasks are implemented in a single Jupyter Notebook.

### Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- PyTorch
- Scikit-learn
- Gensim
- Hugging Face Transformers
- FastAPI

### Tasks Completed

**Task 1 – Neural Network Fundamentals**
- NumPy-based 2-4-1 XOR neural network.
- ReLU, Sigmoid, Softmax, MSE and Cross Entropy.
- Forward propagation and backpropagation.
- PyTorch Autograd gradient verification.
- Loss visualization and learning rate comparison.
- Dropout, BatchNorm and Early Stopping.

**Task 2 – PyTorch Training Pipeline**
- Breast Cancer dataset.
- Feature scaling and custom Dataset class.
- DataLoader implementation.
- MLP using Linear, ReLU, Dropout and BatchNorm.
- Adam optimizer and early stopping.
- Model saving and loading.
- Logistic Regression comparison.

**Task 3 – Classical NLP and Embeddings**
- Text preprocessing.
- TF-IDF and Logistic Regression.
- Accuracy, Macro F1 and confusion matrix.
- Important word extraction.
- GloVe embeddings and word similarity.
- Sentence vector generation.

**Task 4 – Transformers and Deployment**
- DistilBERT tokenizer.
- Sentiment analysis and NER pipelines.
- DistilBERT fine-tuning using Trainer API.
- Model evaluation and comparison.
- FastAPI sentiment prediction endpoint.

### Project Structure

```text
Week_3_Assessment/
│
├── Week_3_Assessment.ipynb
├── app.py
├── README.md
├── requirements.txt
├── saved_distilbert_model/
│
└── Screenshots/
```

### Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Execution

1. Open `Week_3_Assessment.ipynb` using Jupyter Notebook or VS Code.
2. Install all required libraries.
3. Run all notebook cells in order.
4. Ensure the trained model is saved.
5. Start the FastAPI application:

```bash
python -m uvicorn app:app --reload
```

6. Open the API documentation:

```text
http://127.0.0.1:8000/docs
```

7. Test the `/predict` endpoint using sample text.

### Evaluation Metrics

- Accuracy
- Macro F1 Score
- Confusion Matrix
- Training Time
- Inference Time

### Learning Outcomes

- Neural network implementation.
- Deep learning with PyTorch.
- Natural Language Processing.
- Word embeddings.
- Transformer fine-tuning.
- Model deployment using FastAPI.

### Author

**Shoban E**

### Conclusion

Successfully implemented the Week 3 Deep Learning and NLP assessment in a single Jupyter Notebook, covering neural networks, NLP classification, transformer models and API deployment.
