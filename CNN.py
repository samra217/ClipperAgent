import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from sklearn.model_selection import KFold
from sklearn.metrics import ndcg_score

import numpy as np

class CNN(nn.Module):
    def __init__(self, c_in=34, h=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(c_in,32,5,padding=2), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(32,h,5,padding=2), nn.ReLU(), nn.MaxPool1d(5)
        )
        self.head = nn.Sequential(
            nn.Conv1d(h,h,5,padding=2), nn.ReLU(), nn.Dropout(0.3),
            nn.Conv1d(h,1,1)
        )
        self.pos_bias = nn.Parameter(torch.zeros(100))

    def forward(self, x):
        return self.head(self.encoder(x)).squeeze(1)+self.pos_bias


X = np.load("training_data.npy").astype(np.float32)
Y = np.load("y.npy").astype(np.float32)

# z-normalisering: X per kanal och video, Y per video
X = (X - X.mean(2, keepdims=True)) / (X.std(2, keepdims=True) + 1e-8)
Yz = (Y - Y.mean(1, keepdims=True)) / (Y.std(1, keepdims=True) + 1e-8)

Xt = torch.tensor(X, device="mps")
Yt = torch.tensor(Yz, device="mps")

def train(idx):
    EPOCHS = 60
    cnn = CNN(c_in=X.shape[1]).to("mps")
    opt = torch.optim.Adam(cnn.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(EPOCHS):
        cnn.train()
        for b in np.array_split(np.random.permutation(idx),len(idx)//8):
            loss = F.mse_loss(cnn(Xt[b]), Yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return cnn.eval()


scores = {"slump": [], "prior": [], "CNN": []}
oof = np.zeros_like(Y)   # prediktion för varje video från modellen där den var testvideo
for tr, te in KFold(5,shuffle=True, random_state=0).split(X):
    model = train(tr)
    with torch.no_grad():
        pred = model(Xt[te]).cpu().numpy()
    oof[te] = pred
    scores["CNN"].append(ndcg_score(Y[te],pred,k=10))
    scores["prior"].append(ndcg_score(Y[te], np.tile(Y[tr].mean(0),(len(te),1)),k=10))
    scores["slump"].append(ndcg_score(Y[te], np.random.rand(len(te),100),k=10))


for name, s in scores.items():
    print(f"{name:6s} NDCG@10 = {np.mean(s):.3f} +- {np.std(s):.3f}")

np.save("pred.npy", oof)
torch.save(train(np.arange(len(X))).state_dict(), "cnn.pt")

    


    



