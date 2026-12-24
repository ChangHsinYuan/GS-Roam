"""多视角分割 -> 逐高斯类别投票 -> 写回带语义着色的 PLY.

用法 (street-gaussian env):
  python scripts/seg_vote.py --ply outputs/gtmap/waymo031.ply \
      --views /tmp/opencode/seg031 --out outputs/gtmap/waymo031seg.ply \
      --device cuda:0
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
import cv2
from plyfile import PlyData, PlyElement

DINO_CFG = "/mnt/disk_sdb/zxy/GS-Roam/third_party/StreetGaussians/checkpoints/dino/GroundingDINO_SwinB.cfg.py"
DINO_CKPT = "/mnt/disk_sdb/zxy/GS-Roam/third_party/StreetGaussians/checkpoints/dino/groundingdino_swinb_cogcoor.pth"
SAM_CKPT = "/mnt/disk_sdb/zxy/GS-Roam/third_party/StreetGaussians/checkpoints/sam_vit_h_4b8939.pth"

PROMPT = ("car. truck. bus. van. pedestrian. person. rider. bicycle. "
          "motorcycle. building. house. wall. facade. window. fence. "
          "pole. traffic sign. traffic light. road. sidewalk. curb. "
          "lane marking. vegetation. tree. trash bin. bench. garage.")

PALETTE = np.array([
    [230, 60, 60],    # car        红
    [255, 140, 40],   # truck      橙
    [255, 220, 60],   # bus        黄
    [255, 180, 200],  # van        粉
    [200, 60, 200],   # pedestrian 紫
    [200, 60, 200],   # person
    [200, 60, 200],   # rider
    [120, 120, 255],  # bicycle    蓝紫
    [120, 120, 255],  # motorcycle
    [70, 70, 230],    # building   蓝
    [70, 70, 230],    # house
    [160, 160, 160],  # fence      灰
    [140, 90, 40],    # pole       棕
    [255, 90, 40],    # traffic sign  橙红
    [255, 200, 40],   # traffic light
    [60, 200, 130],   # road       浅绿
    [40, 230, 230],   # sidewalk   青
    [40, 170, 60],    # vegetation 绿
    [40, 170, 60],    # tree
    [180, 160, 255],  # sky        淡紫
], dtype=np.float32)


def load_dino(device):
    from groundingdino.util.inference import load_model
    return load_model(DINO_CFG, DINO_CKPT, device=device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--views", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--box-thr", type=float, default=0.30)
    ap.add_argument("--text-thr", type=float, default=0.25)
    ap.add_argument("--blend", type=float, default=0.55)
    ap.add_argument("--depth-k", type=float, default=0.02)
    ap.add_argument("--depth-b", type=float, default=0.3)
    ap.add_argument("--v2", action="store_true",
                    help="精度增强: 逐掩码深度门控+近距加权+路面先验+邻域除斑")
    a = ap.parse_args()

    views = Path(a.views)
    meta = np.load(views / "meta.npz")
    c2ws, K = meta["c2ws"], meta["K"]
    fx, fy, cx, cy = K
    W, H = int(meta["W"]), int(meta["H"])
    Kmat = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])

    ply = PlyData.read(a.ply)
    v = ply["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    dc = np.stack([v[f"f_dc_{i}"] for i in range(3)], 1).astype(np.float64)
    N = len(xyz)
    print(f"ply: {N} gaussians", flush=True)

    # SH DC -> sRGB 近似 (0.5 + C0*SH_C0)
    base = np.clip(0.5 + dc * 0.282095, 0, 1)
    base_rgb = (base * 255).astype(np.float32)

    from groundingdino.util.inference import predict, load_image
    from segment_anything import build_sam, SamPredictor
    import torchvision.ops as box_ops

    device = a.device
    dino = load_dino(device)
    sam = build_sam(checkpoint=SAM_CKPT)
    sam = sam.to(device)
    predictor = SamPredictor(sam)

    votes = np.zeros((N, len(PALETTE)), dtype=np.float32)
    tau_k, tau_b = a.depth_k, a.depth_b

    n_views = len(c2ws)
    for i in range(n_views):
        img_bgr = cv2.imread(str(views / f"img_{i:04d}.png"))
        img_rgb = img_bgr[:, :, ::-1]
        dep = np.load(views / f"dep_{i:04d}.npy")
        image_source, image_tensor = load_image(str(views / f"img_{i:04d}.png"))

        boxes, logits, phrases = predict(
            model=dino, image=image_tensor, caption=PROMPT,
            box_threshold=a.box_thr, text_threshold=a.text_thr)
        H_img, W_img = img_rgb.shape[:2]
        inst = np.zeros((H_img, W_img), dtype=np.int32)  # 0=无; v2=实例id, v1=类id+1
        inst_stats = []  # v2: (cls_id, 深度中位, 门限, 票权)

        if boxes.shape[0]:
            b = boxes.numpy()  # (M,4) cx,cy,w,h 归一化
            xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                             b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1) \
                * np.array([W_img, H_img, W_img, H_img], dtype=np.float32)
            order = np.argsort(-logits.numpy())  # 分数降序, 低分先涂高分覆盖
            predictor.set_image(img_rgb)
            for j in order[::-1]:
                cls_name = phrases[j].strip().rstrip(".")
                cls_name = ALIAS.get(cls_name, cls_name)
                cls_id = next(
                    (k for k, p in enumerate(PALETTE_NP)
                     if p == cls_name or cls_name.startswith(p)), None)
                if cls_id is None:
                    continue
                m, _, _ = predictor.predict(
                    box=xyxy[j], multimask_output=False)
                mm = m[0] > 0
                if a.v2:
                    # 按类分治门控: 大面类走全局软门控(等权),
                    # 紧凑物体类走掩码中位数门控(近距加权, 专治外溢)
                    if cls_id in SURF:
                        inst[mm] = len(inst_stats) + 1
                        inst_stats.append((cls_id, 0.0, 0.0, 1.0, 0))
                        continue
                    px = dep[mm]
                    px = px[px > 0]
                    if px.size < 12:
                        continue  # 空掩码/纯天空壳
                    med = float(np.median(px))
                    mad = float(np.median(np.abs(px - med))) * 1.4826
                    inst[mm] = len(inst_stats) + 1
                    inst_stats.append((cls_id, med, max(3.0 * mad, 0.4),
                                       1.0 + 2.0 * math.exp(-med / 20.0), 1))
                else:
                    inst[mm] = cls_id + 1

        # 高斯投影投票
        w2c = np.linalg.inv(c2ws[i])
        pc = xyz @ w2c[:3, :3].T + w2c[:3, 3]
        z = pc[:, 2]
        valid = z > 0.1
        u = np.round(pc[:, 0] * fx / np.maximum(z, 1e-6) + cx).astype(int)
        vv = np.round(pc[:, 1] * fy / np.maximum(z, 1e-6) + cy).astype(int)
        inb = valid & (u >= 0) & (u < W) & (vv >= 0) & (vv < H)
        gidx_all = np.where(inb)[0]
        ui, vi, zi = u[inb], vv[inb], z[inb]
        dpx = dep[vi, ui]
        ok = (dpx > 0) & (np.abs(zi - dpx) < tau_k * np.maximum(dpx, 1) + tau_b)
        if a.v2:
            # 两级门控: 像素级软门控已粗筛(ok), 此处按类施加精细门控
            gi = inst[vi[ok], ui[ok]]
            ga, za, da = gidx_all[ok], zi[ok], dpx[ok]
            for k, (cid, med, gate, wgt, mode) in enumerate(inst_stats, 1):
                sel = gi == k
                if not sel.any():
                    continue
                if mode == 0:  # 大面: 全局软门控(像素级, v1 同款)
                    good = np.abs(za - da) < tau_k * np.maximum(da, 1) + tau_b
                else:  # 物体: 掩码中位数 ±3MAD
                    good = np.abs(za - med) < gate
                np.add.at(votes, (ga[sel & good], cid), wgt)
        else:
            cls = inst[vi[ok], ui[ok]] - 1
            hit = cls >= 0
            idx = gidx_all[ok][hit]
            np.add.at(votes, (idx, cls[hit]), 1.0)
        if i % 10 == 0:
            known = (votes.sum(1) > 0).mean()
            print(f"[{i+1}/{n_views}] 已标注比例 {known:.1%}", flush=True)

    cls_id = votes.argmax(1)
    conf = votes.max(1)
    labeled = (votes.sum(1) > 0)
    print(f"投票标注: {labeled.mean():.1%}", flush=True)

    # [v2] 路面平面先验: 贴地且投过路面票的"建筑/植被/围栏"纠正回路面
    # (DINO 常把图像底部路面误判成建筑/围栏, 用全局几何收尾)
    share = None  # 路面票占比, 存入 npz 便于后续调先验阈值
    if a.v2:
        RW = [PALETTE_NP.index("road"), PALETTE_NP.index("sidewalk")]
        rmask = labeled & np.isin(cls_id, RW)
        if rmask.sum() > 1000:
            P = xyz[rmask].astype(np.float64)
            c0 = P.mean(0)
            for _ in range(2):
                _, _, vt = np.linalg.svd(P - c0, full_matrices=False)
                n = vt[2]
                e = (P - c0) @ n
                keep = np.abs(e - np.median(e)) < 1.0
                P, c0 = P[keep], P[keep].mean(0)
            med_e = float(np.median((xyz[rmask] - c0) @ n))
            share = votes[:, RW].sum(1) / np.maximum(votes.sum(1), 1e-9)
            susp = labeled & np.isin(
                cls_id, [PALETTE_NP.index(c) for c in
                         ("building", "house", "vegetation", "tree", "fence")])
            fix = susp & (np.abs((xyz - c0) @ n - med_e) < 0.45) & (share > 0.12)
            if fix.any():
                cls_id[fix] = RW[0]
                print(f"[v2] 路面先验纠正 {int(fix.sum())} 个贴地误标点", flush=True)

    # kNN 邻域传播: 未标注点采纳近邻多数类(天空除外, 它是贴相机壳会污染)
    from scipy.spatial import cKDTree
    SKY = PALETTE_NP.index("sky")
    good = labeled & (cls_id != SKY)
    xyz32 = xyz.astype(np.float32)
    for rnd in range(3):
        todo = ~labeled | (cls_id == SKY)
        if not todo.any() or not good.any():
            break
        tree = cKDTree(xyz32[good])
        d, idx = tree.query(xyz32[todo], k=8, distance_upper_bound=3.0)
        ok = np.isfinite(d[:, 0])
        tidx = np.where(todo)[0]
        gidx = np.where(good)[0]
        for j in np.where(ok)[0]:
            nb = idx[j][np.isfinite(d[j])]
            cand = cls_id[gidx[nb]]
            cand = cand[cand != SKY]
            if len(cand):
                cls_id[tidx[j]] = np.bincount(cand).argmax()
                labeled[tidx[j]] = True
        good = labeled & (cls_id != SKY)
        print(f"  传播轮{rnd+1}: 标注 {labeled.mean():.1%}", flush=True)

    # [v2] 邻域除斑: 物体类的孤点/外溢残渣(近邻同类占比<25%) -> 采纳邻域
    # 多数类(需>=60%一致)或除标; 细长结构(pole/fence)不参与, 会被误杀
    if a.v2:
        OBJ = [PALETTE_NP.index(c) for c in (
            "car", "truck", "bus", "van", "pedestrian", "person", "rider",
            "bicycle", "motorcycle", "traffic sign", "traffic light")]
        obj_pts = np.where(labeled & np.isin(cls_id, OBJ))[0]
        if len(obj_pts):
            tree = cKDTree(xyz32)
            d, idx = tree.query(xyz32[obj_pts], k=17, distance_upper_bound=1.2)
            nb = idx[:, 1:]  # 去掉自身
            vnb = np.isfinite(d[:, 1:]) & labeled[np.where(nb < N, nb, 0)]
            nb_c = cls_id[np.where(vnb, nb, 0)]
            same = (nb_c == cls_id[obj_pts][:, None]) & vnb
            frac = same.sum(1) / np.maximum(vnb.sum(1), 1)
            n_adopt = n_drop = 0
            for j in np.where(frac < 0.25)[0]:
                cand = nb_c[j][vnb[j]]
                if len(cand):
                    cnt = np.bincount(cand, minlength=len(PALETTE))
                    top = cnt.argmax()
                    if cnt[top] >= 0.6 * len(cand):
                        cls_id[obj_pts[j]] = top
                        n_adopt += 1
                        continue
                labeled[obj_pts[j]] = False
                n_drop += 1
            print(f"[v2] 邻域除斑: 检查 {len(obj_pts)}, 采纳 {n_adopt}, 除标 {n_drop}",
                  flush=True)

    print(f"最终标注: {labeled.mean():.1%}  类别分布:", flush=True)
    for k in range(len(PALETTE)):
        c = (cls_id == k) & labeled
        if c.sum() > 0:
            print(f"  {PALETTE_NP[k]:14s} {c.sum():7d} ({c.mean():.1%})", flush=True)

    out = base_rgb.copy()
    for k in range(len(PALETTE)):
        if k == SKY:
            continue  # 天空壳保留原色, 不涂紫
        sel = (cls_id == k) & labeled
        if sel.any():
            out[sel] = (a.blend * PALETTE[k] + (1 - a.blend) * out[sel])

    dc_out = (out / 255.0 - 0.5) / 0.282095
    v_out = v.copy()
    v_out["f_dc_0"] = dc_out[:, 0].astype(np.float32)
    v_out["f_dc_1"] = dc_out[:, 1].astype(np.float32)
    v_out["f_dc_2"] = dc_out[:, 2].astype(np.float32)
    ply_out = PlyData([PlyElement.describe(v_out, "vertex")])
    ply_out.write(a.out)
    if share is not None:
        np.savez(a.out.replace(".ply", "_seg.npz"), cls=cls_id, conf=conf,
                 labeled=labeled, road_share=share.astype(np.float32))
    else:
        np.savez(a.out.replace(".ply", "_seg.npz"), cls=cls_id, conf=conf,
                 labeled=labeled)
    print(f"SEGVOTE_OK -> {a.out}")


PALETTE_NP = ["car", "truck", "bus", "van", "pedestrian", "person", "rider",
              "bicycle", "motorcycle", "building", "house", "fence", "pole",
              "traffic sign", "traffic light", "road", "sidewalk",
              "vegetation", "tree", "sky"]

# 大纵深面类: 掩码深度天然弥散, 中位数门控会失真 -> 用全局软门控+等权
SURF_CLASSES = {"building", "house", "fence", "road", "sidewalk",
                "vegetation", "tree"}
SURF = {PALETTE_NP.index(c) for c in SURF_CLASSES}

ALIAS = {"wall": "building", "facade": "building", "window": "building",
         "garage": "building", "curb": "sidewalk", "lane marking": "road",
         "trash bin": "pole", "bench": "pole"}


if __name__ == "__main__":
    main()
