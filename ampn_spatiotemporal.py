# ============================================================
# AMPN pred_next + SpatialMap + INTRA-LEAF message passing
# ============================================================

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Utils: L_div inter-leaf
# ============================================================
def interleaf_div_loss(att_leaves: list[torch.Tensor], eps: float = 1e-8) -> torch.Tensor:
    """
    Diversité inter-feuilles:
      L_div = mean_{m!=m'} corr(vec(A_m), vec(A_m'))
    Implémentation vectorisée GPU.

    att_leaves: list length M, each (B,N,N)
    return: scalar tensor
    """
    M = len(att_leaves)
    if M <= 1:
        return att_leaves[0].new_zeros(()) if M == 1 else torch.zeros(())

    # (M,B,N,N)
    A = torch.stack(att_leaves, dim=0)

    # Corr sur la moyenne batch (stable + moins cher)
    A = A.mean(dim=1)  # (M,N,N)

    # (M, K)
    Fm = A.flatten(1)

    # centre + normalise (Pearson ~ cosine sur vecteurs centrés)
    Fm = Fm - Fm.mean(dim=1, keepdim=True)
    Fm = Fm / (Fm.norm(dim=1, keepdim=True) + eps)

    # corr matrix (M,M)
    C = Fm @ Fm.t()

    # moyenne hors diagonale
    mask = ~torch.eye(M, dtype=torch.bool, device=C.device)
    return C[mask].mean()


# ============================================================
#  SPATIAL MAP : (B,N) -> (B,N,N) 
# ============================================================
class SpatialMap(nn.Module):
    def __init__(self, N: int):
        super().__init__()
        self.N = int(N)

    def forward(self, vec: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        x = vec.clamp(eps, 1.0 - eps)  # vec ~ [0,1]
        theta = torch.acos(x)          # (B,N)
        M = torch.cos(theta.unsqueeze(2) + theta.unsqueeze(1))  # (B,N,N)
        return M.to(vec.dtype)


# ============================================================
#  SPATIAL ENCODER : (B,N,N) -> (B,N,emb_dim)
# ============================================================
class SpatialEncoder(nn.Module):
    def __init__(self, N: int, emb_dim: int = 128):
        super().__init__()
        self.N = int(N)
        self.emb_dim = int(emb_dim)
        self.row_mlp = nn.Sequential(
            nn.Linear(self.N, 128),
            nn.ReLU(),
            nn.Linear(128, self.emb_dim),
        )

    def forward(self, spatial: torch.Tensor) -> torch.Tensor:
        B, N, N2 = spatial.shape
        assert N == self.N and N2 == self.N, f"Expected (B,{self.N},{self.N}), got {spatial.shape}"
        flat = spatial.reshape(B * N, N)
        emb = self.row_mlp(flat)
        return emb.reshape(B, N, self.emb_dim)


# ============================================================
#  TEMPORAL ENCODER (BiLSTM) : (B,T,N) -> (B,128)
# ============================================================
class TemporalEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden: int = 128):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden = int(hidden)
        self.lstm = nn.LSTM(
            input_size=self.input_dim,
            hidden_size=self.hidden,
            batch_first=True,
            bidirectional=True,
        )
        self.proj = nn.Linear(self.hidden * 2, 128)

    def forward(self, win: torch.Tensor) -> torch.Tensor:
        B, T, N = win.shape
        assert N == self.input_dim, f"Expected input_dim={self.input_dim}, got N={N}"
        _, (h_n, _) = self.lstm(win)              # (2,B,H)
        h = torch.cat([h_n[0], h_n[1]], dim=-1)   # (B,2H)
        return self.proj(h)                       # (B,128)


# ============================================================
#  AMPN CORE (attention multi-leaf + INTRA-LEAF message passing)
# ============================================================
class InitialEmbedding(nn.Module):
    def __init__(self, p: int, d: int, n_types: int, alpha: float = 0.5):
        super().__init__()
        self.alpha = float(alpha)
        self.type_embedding = nn.Embedding(int(n_types), int(d))
        self.encoder = nn.Sequential(
            nn.Linear(int(p), int(d)),
            nn.ReLU(),
            nn.Linear(int(d), int(d)),
        )

    def forward(self, X: torch.Tensor, node_types: torch.Tensor) -> torch.Tensor:
        B, N, p = X.shape
        device = X.device

        emb_type = self.type_embedding(node_types.to(device))  # (N,d)
        emb_type = emb_type.unsqueeze(0).expand(B, -1, -1)     # (B,N,d)

        X_flat = X.reshape(B * N, p)
        emb_cont = self.encoder(X_flat).reshape(B, N, -1)      # (B,N,d)

        out = self.alpha * emb_type + (1.0 - self.alpha) * emb_cont
        return torch.nan_to_num(out)


class MultiLeafAttention(nn.Module):
    def __init__(self, d: int, M: int, H: int, k: int):
        super().__init__()
        assert M == H
        self.M = int(M)
        self.k = int(k)
        self.Q = nn.ModuleList([nn.Linear(int(d), int(d)) for _ in range(H)])
        self.K = nn.ModuleList([nn.Linear(int(d), int(d)) for _ in range(H)])
        self.gamma = nn.Parameter(torch.zeros(H))

    def forward(self, H0: torch.Tensor, A_phys: torch.Tensor):
        B, N, d = H0.shape
        device = H0.device

        leaves = []
        for h in range(self.M):
            Qh = self.Q[h](H0)
            Kh = self.K[h](H0)
            score = torch.matmul(Qh, Kh.transpose(1, 2)) / (d ** 0.5)
            S = score + self.gamma[h] * A_phys

            A_raw = torch.sigmoid(S) + 1e-4 * torch.rand_like(S)
            k_eff = min(self.k, N)
            top_vals, top_idx = torch.topk(A_raw, k_eff, dim=-1)

            A = torch.zeros_like(A_raw).scatter(2, top_idx, top_vals)
            eye = torch.eye(N, device=device).unsqueeze(0)
            A = A * (1.0 - eye)
            leaves.append(A)

        return leaves


# ============================================================
#  INTRA-LEAF GNN: each leaf has his own message passing
# ============================================================
class IntraLeafGNN(nn.Module):
    """
    Pour chaque feuille m, on fait L couches :
      H <- ReLU( A_m @ W_m(H) ) + rho * H
    Pas de mix entre feuilles pendant le message passing.
    """
    def __init__(self, d: int, M: int, L: int, rho: float = 0.1):
        super().__init__()
        self.d = int(d)
        self.M = int(M)
        self.L = int(L)
        self.rho = float(rho)

        self.W = nn.ModuleList([
            nn.ModuleList([nn.Linear(self.d, self.d) for _ in range(self.M + 1)])
            for _ in range(self.L)
        ])

    def forward(self, H0: torch.Tensor, leaves: list[torch.Tensor]) -> list[torch.Tensor]:
        assert len(leaves) == self.M + 1
        Hs = [H0 for _ in range(self.M + 1)]

        for li in range(self.L):
            new_Hs = []
            for m in range(self.M + 1):
                A = leaves[m]             # (B,N,N)
                H = Hs[m]                 # (B,N,d)
                WH = self.W[li][m](H)     # (B,N,d)
                agg = torch.matmul(A, WH) # (B,N,d)
                H_next = F.relu(agg) + self.rho * H
                new_Hs.append(H_next)
            Hs = new_Hs

        return Hs


class AMPN_IntraLeaf(nn.Module):
    """
    AMPN version intra-feuille:
      - calcule feuilles attention
      - fait GNN séparé par feuille
      - agrège en fin: mean ou concat+mlp
    """
    def __init__(
        self,
        p: int,
        d: int,
        N: int,
        M: int,
        k: int,
        L: int,
        A_phys: torch.Tensor | None = None,
        agg_mode: str = "mean",  # "mean" or "concat"
    ):
        super().__init__()
        self.M = int(M)
        self.agg_mode = str(agg_mode)
        assert self.agg_mode in ("mean", "concat")

        self.embed = InitialEmbedding(p=p, d=d, n_types=N)
        self.att = MultiLeafAttention(d=d, M=M, H=M, k=k)

        if A_phys is not None:
            self.register_buffer("A_phys", A_phys, persistent=True)
        else:
            self.A_phys = None

        self.gnn = IntraLeafGNN(d=d, M=M, L=L, rho=0.1)

        if self.agg_mode == "concat":
            self.fuse = nn.Sequential(
                nn.Linear((self.M + 1) * d, d),
                nn.ReLU(),
                nn.Linear(d, d),
            )
        else:
            self.fuse = None

        self.decoder = nn.Sequential(
            nn.Linear(int(d), int(d)),
            nn.ReLU(),
            nn.Linear(int(d), int(p)),
        )

    def forward(self, X: torch.Tensor, node_types: torch.Tensor):
        B, N, p = X.shape
        H0 = self.embed(X, node_types)

        if self.A_phys is not None:
            A0 = self.A_phys.unsqueeze(0).expand(B, -1, -1)
        else:
            A0 = torch.zeros(B, N, N, device=X.device)

        att_leaves = self.att(H0, A0)
        leaves = [A0] + att_leaves  # (M+1)

        Hs = self.gnn(H0, leaves)   # list[(B,N,d)] length M+1

        if self.agg_mode == "mean":
            H_final = torch.stack(Hs, dim=0).mean(dim=0)  # (B,N,d)
        else:
            H_cat = torch.cat(Hs, dim=-1)                 # (B,N,(M+1)*d)
            H_final = self.fuse(H_cat)                    # (B,N,d)

        Y_hat = self.decoder(H_final)  # (B,N,p)
        return Y_hat, H_final, att_leaves


# ============================================================
#  GLOBAL pred_next : (B,T,N) -> xhat_next (B,N)
# ============================================================
class AMPN_Global(nn.Module):
    def __init__(
        self,
        N: int,
        T: int = 12,
        p: int = 256,
        d: int = 256,
        M: int = 10,
        k: int = 10,
        L: int = 2,
        spatial_from: str = "last",     # "last" or "mean"
        intra_leaf_agg: str = "mean",   # "mean" or "concat"
        lambda_div: float = 0.0,        # weight of L_div
    ):
        super().__init__()
        self.N = int(N)
        self.T = int(T)
        assert spatial_from in ("last", "mean")
        self.spatial_from = spatial_from
        self.lambda_div = float(lambda_div)

        self.temporal = TemporalEncoder(input_dim=self.N, hidden=128)
        self.spatial_map = SpatialMap(N=self.N)
        self.spatial_enc = SpatialEncoder(N=self.N, emb_dim=128)

        self.ampn = AMPN_IntraLeaf(
            p=p,
            d=d,
            N=self.N,
            M=M,
            k=k,
            L=L,
            agg_mode=intra_leaf_agg,
        )
        self.register_buffer("node_types", torch.arange(self.N, dtype=torch.long), persistent=True)

        self.head = nn.Sequential(
            nn.Linear(int(d), int(d)),
            nn.ReLU(),
            nn.Linear(int(d), 1),
        )

    def forward(self, win: torch.Tensor):
        B, T, N = win.shape
        assert (T == self.T) and (N == self.N), f"Expected (B,{self.T},{self.N}), got {win.shape}"
        device = win.device

        vec = win[:, -1, :] if self.spatial_from == "last" else win.mean(dim=1)  # (B,N)
        spatial = self.spatial_map(vec)                                          # (B,N,N)

        temp_emb = self.temporal(win)                 # (B,128)
        spat_emb = self.spatial_enc(spatial)          # (B,N,128)
        temp_exp = temp_emb.unsqueeze(1).expand(B, N, 128)

        X = torch.cat([temp_exp, spat_emb], dim=-1)   # (B,N,256)
        _, H_final, att_leaves = self.ampn(X, self.node_types.to(device))

        xhat_next = self.head(H_final).squeeze(-1)    # (B,N)
        return {"xhat_next": xhat_next, "att_leaves": att_leaves}

    def compute_loss(
        self,
        win: torch.Tensor,
        target_next: torch.Tensor,
        eps: float = 1e-6,
        lambda_div: float | None = None,  # si None => self.lambda_div
    ):
        out = self.forward(win)
        xhat_next = out["xhat_next"]
        att_leaves = out["att_leaves"]  # list length M, (B,N,N)

        # 1) prediction
        e = xhat_next - target_next
        mae = torch.abs(e).mean()
        rmse = torch.sqrt(e * e + eps).mean()
        loss_pred = 0.7 * mae + 0.3 * rmse

        # 2) diversity intra-leaf
        lam = self.lambda_div if lambda_div is None else float(lambda_div)
        if lam > 0.0:
            loss_div = interleaf_div_loss(att_leaves)
        else:
            loss_div = torch.zeros((), device=win.device)

        loss_total = loss_pred + lam * loss_div

        return {
            "L_total": loss_total,
            "L_pred": loss_pred,
            "L_div": loss_div,
            "mae": mae,
            "rmse": rmse,
            "xhat_next": xhat_next,
            "att_leaves": att_leaves,
        }
