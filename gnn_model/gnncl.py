import os, argparse, glob, random, datetime
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool as gap, global_max_pool as gmp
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

class Net(torch.nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = GCNConv(384, 128)
        self.conv2 = GCNConv(128, 128)
        self.conv3 = GCNConv(128, 128)
        self.lin1 = torch.nn.Linear(256, 128)
        self.lin2 = torch.nn.Linear(128, 2)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        # Nối đặc trưng Max và Mean Pooling để học tốt hơn
        x = torch.cat([gmp(x, batch), gap(x, batch)], dim=1) 
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p=0.5, training=self.training)
        return F.log_softmax(self.lin2(x), dim=-1)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=30)
    args = parser.parse_args()

    path = 'data/tagfn_processed'
    all_files = glob.glob(os.path.join(path, 'data_*.pt'))
    all_indices = [int(os.path.basename(f).split('_')[1].split('.')[0]) for f in all_files]
    random.seed(42)
    random.shuffle(all_indices)
    split_idx = int(len(all_indices) * 0.8)
    train_idx, test_idx = all_indices[:split_idx], all_indices[split_idx:]
    print(f"\n[INFO] GNN-CL: Nạp {len(train_idx)} Train, {len(test_idx)} Test\n")

    train_loader = DataLoader(TAGFNDataset(path, train_idx), batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(TAGFNDataset(path, test_idx), batch_size=args.batch_size)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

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
            f_loss.write(f"GNN-CL | Epoch {epoch} | Loss: {epoch_loss:.4f}\n")
            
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
        f.write(f"[{datetime.datetime.now()}] Model: GNN-CL | Acc: {acc:.4f} | F1: {f1:.4f} | Final Loss: {epoch_loss:.4f}\n")
        
    print(f"\n[XONG] GNN-CL - Acc: {acc:.4f} - F1: {f1:.4f}")