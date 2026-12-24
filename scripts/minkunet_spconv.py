"""Standalone MinkUNet34-w32 (spconv) for SemanticKITTI, loading torch-pointcloud safetensors.

Architecture reverse-engineered from mmdet3d (dev-1.1 era) + checkpoint shapes:
  stem: 2x SubM(4->32, k3) + BN + ReLU
  enc stages: down(SparseConv3d k2 s2, ch preserved) + basic blocks (proj on first if ch changes)
    enc0: 32@v2 (2 blocks, no proj) | enc1: 64@v4 (3 blocks, proj 32->64)
    enc2: 128@v8 (4 blocks, proj 64->128) | enc3: 256@v16 (6 blocks, proj 128->256)
  decoder (exec order 3->0): up(SparseInverseConv3d k2)+BN+ReLU, cat lateral, blocks
    dec3: up 256->256, cat lat3(128) -> 384 -> blocks 384->256 | dec2: up 256->128, cat 64 -> 192 -> 128
    dec1: up 128->96, cat 32 -> 128 -> 96  | dec0: up 96->96, cat 32 -> 128 -> 96
  head: Linear(96->19)

Voxelization (mmdet3d 'minkunet' preprocessor): coords=round(xyz/0.05), shift to min=0,
  dedupe to one representative point per voxel, features=[x,y,z,intensity] raw.
"""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import spconv.pytorch as spconv
from spconv.pytorch import SparseConvTensor, SparseSequential, SubMConv3d, SparseConv3d, SparseInverseConv3d

SEMKITTI19 = [
    "car", "bicycle", "motorcycle", "truck", "other-vehicle", "person",
    "bicyclist", "motorcyclist", "road", "parking", "sidewalk", "other-ground",
    "building", "fence", "vegetation", "trunk", "terrain", "pole", "traffic-sign",
]

VOXEL_SIZE = 0.05


class BNW(nn.Module):
    """BatchNorm1d wrapper: child named 'module' to match checkpoint keys; accepts sparse or plain tensor."""

    def __init__(self, c):
        super().__init__()
        self.module = nn.BatchNorm1d(c)

    def forward(self, x):
        if hasattr(x, "features"):
            return x.replace_feature(self.module(x.features))
        return self.module(x)


class SReLU(nn.Module):
    def forward(self, x):
        if hasattr(x, "features"):
            return x.replace_feature(F.relu(x.features, inplace=True))
        return F.relu(x, inplace=True)


def convmodule(cin, cout, k, conv_type="SubMConv3d", key=None, stride=1, padding=0, act=True):
    if conv_type == "SubMConv3d":
        conv = SubMConv3d(cin, cout, k, stride=stride, padding=padding, bias=False, indice_key=key)
    elif conv_type == "SparseConv3d":
        conv = SparseConv3d(cin, cout, k, stride=stride, padding=padding, bias=False, indice_key=key)
    elif conv_type == "SparseInverseConv3d":
        conv = SparseInverseConv3d(cin, cout, k, bias=False, indice_key=key)
    else:
        raise ValueError(conv_type)
    layers = [conv, BNW(cout)]
    if act:
        layers.append(SReLU())
    return SparseSequential(*layers)


class Block(nn.Module):
    def __init__(self, cin, cout, key=None):
        super().__init__()
        self.conv1 = SubMConv3d(cin, cout, 3, padding=1, bias=False, indice_key=key)
        self.norm1 = BNW(cout)
        self.conv2 = SubMConv3d(cout, cout, 3, padding=1, bias=False, indice_key=key)
        self.norm2 = BNW(cout)
        self.relu = SReLU()
        if cin != cout:
            self.proj = SparseSequential(
                SubMConv3d(cin, cout, 1, bias=False, indice_key=key), BNW(cout))

    def forward(self, x):
        identity = x.features
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.norm2(out)
        if hasattr(self, "proj"):
            identity = self.proj(x).features
        out = out.replace_feature(out.features + identity)
        return self.relu(out)


class Encoder(nn.Module):
    def __init__(self, in_ch=4, base=32, enc_ch=(32, 64, 128, 256), enc_blocks=(2, 3, 4, 6)):
        super().__init__()
        self.conv_input = SparseSequential(
            convmodule(in_ch, base, 3, key="stem0"),
            convmodule(base, base, 3, key="stem1"),
        )
        chans = [base] + list(enc_ch)
        self.down = nn.ModuleList()
        self.enc = nn.ModuleList()
        for i, nb in enumerate(enc_blocks):
            self.down.append(convmodule(chans[i], chans[i], 2, "SparseConv3d",
                                        key=f"down{i}", stride=2, act=True))
            stage = nn.ModuleDict()
            for j in range(nb):
                if j == 0 and chans[i] != chans[i + 1]:
                    stage[f"block{j}"] = Block(chans[i], chans[i + 1], key=f"subm{i}")
                else:
                    stage[f"block{j}"] = Block(chans[i + 1], chans[i + 1], key=f"subm{i}")
            self.enc.append(stage)

    def forward(self, x):
        x = self.conv_input(x)
        lats = [x]
        for i in range(len(self.enc)):
            x = self.down[i](x)
            for j in range(len(self.enc[i])):
                x = self.enc[i][f"block{j}"](x)
            lats.append(x)
        return x, lats


class Decoder(nn.Module):
    """Checkpoint index order: up/dec N=0 is the FINAL (stride 2->1) stage; exec order 3->0."""

    def __init__(self, dec_ch=(96, 96, 128, 256), lat_ch=(32, 32, 64, 128), dec_blocks=(2, 2, 2, 2)):
        super().__init__()
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in range(4):
            up_in = dec_ch[i + 1] if i < 3 else 256
            self.up.append(convmodule(up_in, dec_ch[i], 2, "SparseInverseConv3d",
                                      key=f"down{i}", act=True))
            in_cat = dec_ch[i] + lat_ch[i]
            stage = nn.ModuleDict()
            for j in range(dec_blocks[i]):
                if j == 0:
                    stage[f"block{j}"] = Block(in_cat, dec_ch[i], key=f"dsubm{i}")
                else:
                    stage[f"block{j}"] = Block(dec_ch[i], dec_ch[i], key=f"dsubm{i}")
            self.dec.append(stage)

    def forward(self, x, lats):
        for i in (3, 2, 1, 0):
            x = self.up[i](x)
            x = x.replace_feature(torch.cat((x.features, lats[i].features), dim=1))
            for j in range(len(self.dec[i])):
                x = self.dec[i][f"block{j}"](x)
        return x


class MinkUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder(dec_ch=(96, 96, 128, 256), lat_ch=(32, 32, 64, 128))
        self.head = nn.Linear(96, 19)

    def forward(self, x: SparseConvTensor):
        x, lats = self.encoder(x)
        x = self.decoder(x, lats)
        return self.head(x.features)


def build_model(weight_path="/tmp/opencode/minkunet34_w32_spconv.safetensors", device="cuda"):
    model = MinkUNet()
    import struct, json
    with open(weight_path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        data = f.read()
    hdr.pop("__metadata__", None)
    sd = {}
    for k, v in hdr.items():
        dt = v["dtype"]
        np_dt = {"F32": np.float32, "F16": np.float16, "I64": np.int64}[dt]
        off0, off1 = v["data_offsets"]
        itemsize = np.dtype(np_dt).itemsize
        sd[k] = torch.from_numpy(np.frombuffer(data, dtype=np_dt, count=(off1 - off0) // itemsize,
                                               offset=off0).reshape(v["shape"]).copy())
    missing, unexpected = model.load_state_dict(sd, strict=True), None
    model = model.to(device).eval()
    return model


def voxelize(points: np.ndarray, voxel_size=VOXEL_SIZE):
    """points (N,4) [x,y,z,intensity] -> (voxel_feats, coors(N,3 int32), point2voxel(N,))."""
    xyz = points[:, :3]
    coors = np.round(xyz / voxel_size).astype(np.int64)
    coors -= coors.min(0, keepdims=True)
    # ravel hash for unique (first-occurrence representative index + inverse map)
    xmax = coors.max(0) + 1
    h = (coors[:, 0] * xmax[1] + coors[:, 1]) * xmax[2] + coors[:, 2]
    _, inds, inv = np.unique(h, return_index=True, return_inverse=True)
    voxel_feats = points[inds].astype(np.float32)
    return voxel_feats, coors[inds].astype(np.int32), inv.astype(np.int64)


def infer_frame(model, points: np.ndarray, device="cuda"):
    """points (N,4) raw velodyne scan -> (labels(N,), prob(N,)) at point level."""
    feats, coors, inv = voxelize(points)
    coors_t = torch.from_numpy(coors).int()
    coors_t = torch.cat([torch.zeros(len(coors_t), 1, dtype=torch.int32, device=device), coors_t.to(device)], 1)
    spatial_shape = torch.from_numpy(coors.max(0) + 1).int().to(device)
    x = SparseConvTensor(torch.from_numpy(feats).to(device), coors_t, spatial_shape, 1)
    with torch.no_grad():
        logits = model(x)
    labels_v = logits.argmax(1)
    labels = labels_v[torch.from_numpy(inv).to(device)]
    prob_v = torch.softmax(logits, dim=1).max(1)[0]
    prob = prob_v[torch.from_numpy(inv).to(device)]
    return labels.cpu().numpy(), prob.cpu().numpy()


if __name__ == "__main__":
    import sys
    device = "cuda:0"
    model = build_model(device=device)
    n_missing = sum(1 for k, _ in model.named_parameters() if k not in "x")
    print("model built, weights loaded (strict)")
    bin_path = sys.argv[1] if len(sys.argv) > 1 else \
        "/mnt/disk_sdb/zxy/datasets/kitti_odom/kitti_odom_velodyne/dataset/sequences/00/velodyne/000000.bin"
    pts = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)
    print(f"points: {pts.shape}, intensity range [{pts[:,3].min():.3f},{pts[:,3].max():.3f}]")
    labels, prob = infer_frame(model, pts, device)
    print(f"infer ok. label dist:")
    for c in range(19):
        n = int((labels == c).sum())
        if n:
            print(f"  {c:2d} {SEMKITTI19[c]:14s} {n:7d}  ({100*n/len(labels):.1f}%)  medprob={np.median(prob[labels==c]):.2f}")
