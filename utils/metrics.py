import numpy as np
import torch


def RSE(pred, true):
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))


def CORR(pred, true):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    return (u / d).mean(-1)


def MAE(pred, true):
    return np.mean(np.abs(pred - true))


def MSE(pred, true):
    return np.mean((pred - true) ** 2)


def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true):
    return np.mean(np.abs(100 * (pred - true) / (true +1e-8)))


def MSPE(pred, true):
    return np.mean(np.square((pred - true) / (true + 1e-8)))

def SMAPE(pred, true):
    return np.mean(200 * np.abs(pred - true) / (np.abs(pred) + np.abs(true) + 1e-8))
    # return np.mean(200 * np.abs(pred - true) / (pred + true + 1e-8))

def ND(pred, true):
    return np.mean(np.abs(true - pred)) / np.mean(np.abs(true))

def metric(pred, true):
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)

    return mae, mse, rmse, mape, mspe


def cka_similarity(x, y, kernel="linear", eps=1e-8, mode="channel_mean"):
    # print(x.shape)
    bs, nc, dim = x.shape
    assert x.shape == y.shape
    Xc = x - x.mean(dim=0, keepdim=True)
    Yc = y - y.mean(dim=0, keepdim=True)

    
    if mode == "concat":
        Xf = Xc.reshape(bs, nc*dim)
        Yf = Yc.reshape(bs, nc*dim)
        K = Xf @ Xf.T
        L = Yf @ Yf.T

        H = torch.eye(bs, device=x.device) - torch.ones(bs, bs, device=x.device) / bs
        Kc = H @ K @ H
        Lc = H @ L @ H

        hsic = (Kc * Lc).sum()

        denom = torch.sqrt((Kc * Kc).sum() * (Lc * Lc).sum()) + eps
        return float((hsic / denom).cpu().detach().numpy())
    
    K = torch.einsum("cbe,ced->cbd", Xc.permute(1, 0, 2), Xc.permute(1, 2, 0))
    L = torch.einsum("cbe,ced->cbd", Yc.permute(1, 0, 2), Yc.permute(1, 2, 0))
    
    H = torch.eye(bs, device=x.device) - torch.ones(bs, bs, device=x.device) / bs
    H = H.unsqueeze(0)
    # print(H.shape, K.shape, L.shape)
    Kc = torch.matmul(torch.matmul(H, K), H)
    Lc = torch.matmul(torch.matmul(H, L), H)

    hsic = (Kc * Lc).sum(dim=(1, 2))
    norm_x = torch.sqrt((Kc * Kc).sum(dim=(1, 2)))
    norm_y = torch.sqrt((Lc * Lc).sum(dim=(1, 2)))

    cka_vals = hsic / (norm_x * norm_y + eps)

    if mode == "per_channel":
        return list(cka_vals.cpu().detach().numpy())
    
    elif mode == "channel_mean":
        return float(cka_vals.mean().cpu().detach().numpy())
    
    else:
        raise NotImplementedError
