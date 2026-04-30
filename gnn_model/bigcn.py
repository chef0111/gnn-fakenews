import os, argparse, glob, random, datetime, copy
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool
from torch_geometric.nn import GCNConv
from torch_geometric.loader import DataLoader
from torch_geometric.data import Dataset
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score

class TAGFNDataset(Dataset):
    def __init__(self, root, indices):
        super().__init__(root)
        self.root_dir = root
        self.processed_indices = [idx for idx in indices if os.path.exists(os.path.join(root, f'data_{idx}.pt'))]
    def len(self): return len(self.processed_indices)
    def get(self, idx):
        return torch.load(os.path.join(self.root_dir, f'data_{self.processed_indices[idx]}.pt'), weights_only=False)

class TDrumorGCN(torch.nn.Module):
    def __init__(self, in_feats, hid_feats, out_feats):
        super(TDrumorGCN, self).__init__()
        self.conv1 = GCNConv(in_feats, hid_feats)
        self.conv2 = GCNConv(hid_feats+in_feats, out_feats)
    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x1 = copy.copy(x.float())
        x = F.relu(self.conv1(x, edge_index))
        rootindex = data.root_index
        root_extend = torch.zeros(len(data.batch), x1.size(1)).to(x.device)
        for i in range(max(data.batch)+1):
            root_extend[data.batch == i] = x1[rootindex[i]]
        x = torch.cat((x, root_extend), 1)
        x = F.dropout(F.relu(self.conv2(x, edge_index)), p=0.2, training=self.training)
        return global_mean_pool(x, data.batch)

class BUrumorGCN(torch.nn.Module):
    def __init__(self, in_feats, hid_feats, out_feats):
        super(BUrumorGCN, self).__init__()
        self.conv1 = GCNConv(in_feats, hid_feats)
        self.conv2 = GCNConv(hid_feats+in_feats, out_feats)
    def forward(self, data):
        x, edge_index = data.x, data.BU_edge_index
        x1 = copy.copy(x.float())
        x = F.relu(self.conv1(x, edge_index))
        root_extend = torch.zeros(len(data.batch), x1.size(1)).to(x.device)
        for i in range(max(data.batch)+1):
            root_extend[data.batch == i] = x1[data.root_index[i]]
        x = torch.cat((x, root_extend), 1)
        x = F.relu(self.conv2(x, edge_index))
        return global_mean_pool(x, data.batch)

class Net(torch.nn.Module):
    def __init__(self, in_feats, hid_feats, out_feats):
        super(Net, self).__init__()
        self.TD = TDrumorGCN(in_feats, hid_feats, out_feats)
        self.BU = BUrumorGCN(in_feats, hid_feats, out_feats)
        self.fc = torch.nn.Linear(out_feats * 2, 2)
    def forward(self, data):
        x = torch.cat((self.TD(data), self.BU(data)), 1)
        return F.log_softmax(self.fc(x), dim=1)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=45)
    args = parser.parse_args()

    path = 'data/tagfn_processed'
    all_files = glob.glob(os.path.join(path, 'data_*.pt'))
    all_indices = [int(os.path.basename(f).split('_')[1].split('.')[0]) for f in all_files]
    random.seed(42)
    random.shuffle(all_indices)
    split_idx = int(len(all_indices) * 0.8)
    train_idx, test_idx = all_indices[:split_idx], all_indices[split_idx:]
    
    train_loader = DataLoader(TAGFNDataset(path, train_idx), batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(TAGFNDataset(path, test_idx), batch_size=args.batch_size)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(384, 128, 128).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    print(f"--- ĐANG TRAIN BI-GCN TRÊN {device} ---")
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        for data in tqdm(train_loader, desc=f"Epoch {epoch}"):
            data = data.to(device)
            optimizer.zero_grad()
            out = model(data)
            loss = F.nll_loss(out, data.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        epoch_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch} | Loss: {epoch_loss:.4f}")
        
        with open("loss_history_uit.txt", "a", encoding="utf-8") as f_loss:
            f_loss.write(f"Bi-GCN | Epoch {epoch} | Loss: {epoch_loss:.4f}\n")

    model.eval()
    all_preds, all_labels = [], []
    print("--- ĐANG TÍNH TOÁN ACCURACY & F1 ---")
    with torch.no_grad():
        for data in test_loader:
            data = data.to(device)
            out = model(data)
            preds = out.argmax(dim=1).cpu().numpy()
            labels = data.y.cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels)
            
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='macro')
    
    f_path = "ket_qua_gnn_uit.txt"
    with open(f_path, "a", encoding="utf-8") as f:
        f.write(f"[{datetime.datetime.now()}] Model: Bi-GCN | Acc: {acc:.4f} | F1: {f1:.4f} | Final Loss: {epoch_loss:.4f}\n")
    print(f"\n[XONG] Bi-GCN - Acc: {acc:.4f} - F1: {f1:.4f}")