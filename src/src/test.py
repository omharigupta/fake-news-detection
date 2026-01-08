# import torch
# from transformers import BertTokenizer, BertForSequenceClassification

# tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
# model = BertForSequenceClassification.from_pretrained('./results')  # path to saved model
# model.eval()

# def predict(text):
#     encoding = tokenizer(text, return_tensors='pt', truncation=True, padding='max_length', max_length=128)
#     with torch.no_grad():
#         outputs = model(**encoding)
#     probs = torch.softmax(outputs.logits, dim=1)
#     label = torch.argmax(probs, dim=1).item()
#     return label

# # Example
# text = "This is a fake news example"
# print("Predicted label:", predict(text))

from sklearn.metrics import classification_report
import torch
import pandas as pd
import pickle
from torch.utils.data import DataLoader
from train import BiLSTM, FakeNewsLSTMDataset

def run_test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open("models/vocab.pkl", "rb") as f:
        vocab = pickle.load(f)
    
    test_df = pd.read_csv("data/processed/test_clean.csv")
    binary_map = {'true':1, 'mostly-true':1, 'half-true':1, 'real':1, 'false':0, 'barely-true':0, 'pants-on-fire':0, 'fake':0}
    test_df['target'] = test_df['label'].astype(str).str.lower().str.strip().map(binary_map)
    test_df = test_df.dropna(subset=['target'])
    
    test_loader = DataLoader(FakeNewsLSTMDataset(test_df['statement'], test_df['target'].values, vocab), batch_size=32)
    model = BiLSTM(len(vocab), 100, 128, 1).to(device)
    model.load_state_dict(torch.load("models/lstm_model.pt", map_location=device))
    model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for texts, labels in test_loader:
            outputs = model(texts.to(device)).squeeze()
            preds = (outputs > 0.5).float().cpu().numpy()
            y_pred.extend(preds if preds.ndim > 0 else [preds.item()])
            y_true.extend(labels.numpy())

    report = classification_report(y_true, y_pred, target_names=['Fake', 'True'])
    with open("output1/classification_report.txt", "w") as f:
        f.write(report)
    print("Test Report saved to output1/classification_report.txt")

if __name__ == "__main__":
    run_test()