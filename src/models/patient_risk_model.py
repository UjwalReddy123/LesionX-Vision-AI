"""Patient-level head; only invoke with genuine patient ground truth."""
from torch import nn

class PatientRiskModel(nn.Module):
    def __init__(self,input_dim:int,dropout:float=.2):
        super().__init__(); half=max(1,input_dim//2)
        self.head=nn.Sequential(nn.LayerNorm(input_dim),nn.Linear(input_dim,half),nn.GELU(),nn.Dropout(dropout),nn.Linear(half,1))
    def forward(self,patient_embedding): return self.head(patient_embedding).squeeze(-1)
