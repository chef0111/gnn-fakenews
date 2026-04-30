import argparse
import os, glob, random, datetime
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_mean_pool, GATConv
from torch.nn import Linear
from torch_geometric.data import Dataset
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score

class TAGFNDataset(Dataset):
    def __init__(self, root, indices):
        super().__init__(root)
        self.root_dir = root
        self.processed_indices = [idx for idx in indices if os.path.exists(os.path.join(root, f'data_{idx}.pt'))]
        
    def len(self):
        return len(self.processed_indices)
        
    def get(self, idx):
        data_path = os.path.join(self.root_dir, f'data_{self.processed_indices[idx]}.pt')
        return torch.load(data_path, weights_only=False)

class Net(torch.nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = GATConv(384, 256)
        self.conv2 = GATConv(256, 256)
        self.fc1 = Linear(256, 128)
        self.fc2 = Linear(128, 2)
    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = F.selu(self.conv1(x, edge_index))
        x = F.selu(self.conv2(x, edge_index))
        x = global_mean_pool(x, batch)
        x = F.dropout(F.selu(self.fc1(x)), p=0.5, training=self.training)
        return F.log_softmax(self.fc2(x), dim=-1)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=50)
    args = parser.parse_args()

    path = 'data/tagfn_processed'
    all_files = glob.glob(os.path.join(path, 'data_*.pt'))
    all_indices = [int(os.path.basename(f).split('_')[1].split('.')[0]) for f in all_files]
    
    random.seed(42) 
    random.shuffle(all_indices)
    split_idx = int(len(all_indices) * 0.8)
    train_idx, test_idx = all_indices[:split_idx], all_indices[split_idx:]
    
    print(f"\n[INFO] GCNFN: Nạp {len(train_idx)} Train, {len(test_idx)} Test\n")
    
    train_loader = DataLoader(TAGFNDataset(path, train_idx), batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(TAGFNDataset(path, test_idx), batch_size=args.batch_size)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.01)

    print(f"--- BẮT ĐẦU TRAIN TRÊN: {device} ---")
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
            f_loss.write(f"GCNFN | Epoch {epoch} | Loss: {epoch_loss:.4f}\n")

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
    
    with open("ket_qua_gnn_uit.txt", "a", encoding="utf-8") as f:
        f.write(f"[{datetime.datetime.now()}] Model: GCNFN | Acc: {acc:.4f} | F1: {f1:.4f} | Final Loss: {epoch_loss:.4f}\n")
    
    print(f"\n[XONG] GCNFN - Acc: {acc:.4f} - F1: {f1:.4f}")