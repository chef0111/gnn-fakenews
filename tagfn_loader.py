import os
import torch
from torch_geometric.data import Dataset

class TAGFNDataset(Dataset):
    def __init__(self, root, indices):
        super().__init__(root)
        self.root_dir = root
        # Đổi tên từ self.indices thành self.data_indices
        self.data_indices = [idx for idx in indices if os.path.exists(os.path.join(root, f'data_{idx}.pt'))]
        
    def len(self):
        return len(self.data_indices)
        
    def get(self, idx):
        # Sử dụng self.data_indices ở đây
        data_path = os.path.join(self.root_dir, f'data_{self.data_indices[idx]}.pt') 
        return torch.load(data_path)