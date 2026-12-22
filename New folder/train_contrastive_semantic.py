import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoModel

class ContrastiveSemanticHead(nn.Module):
    """
    Vulnerability-aligned semantic head.
    Replaces CWE head. Trained with InfoNCE on (vulnerable, fixed) pairs.
    """
    def __init__(self, backbone_name="Salesforce/codet5p-220m", 
                 hidden_size=768, proj_dim=128, temperature=0.07):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone_name, 
                                                 trust_remote_code=True)
        self.proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, proj_dim),
        )
        self.tau = temperature

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids, attention_mask).last_hidden_state
        # masked mean pooling
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return F.normalize(self.proj(pooled), dim=-1)

    def info_nce(self, anchor, positive, negatives=None):
        """anchor=vulnerable, positive=fixed (or vice versa)."""
        pos_sim = (anchor * positive).sum(-1, keepdim=True) / self.tau
        if negatives is None:
            neg_sim = (anchor @ positive.T) / self.tau
            mask = torch.eye(len(anchor), device=anchor.device).bool()
            neg_sim = neg_sim.masked_fill(mask, -1e9)
            logits = torch.cat([pos_sim, neg_sim], dim=1)
        else:
            neg_sim = (anchor @ negatives.T) / self.tau
            logits = torch.cat([pos_sim, neg_sim], dim=1)
        labels = torch.zeros(len(anchor), dtype=torch.long, device=anchor.device)
        return F.cross_entropy(logits, labels)