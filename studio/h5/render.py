"""Track pictures for the package (the installed loader's TrackPictures: <bundle>_ui/loading.png on the loading screen, track_image.png
on track select; Rockingham_Heat5's are 1920 x 934 and 1600 x 776). Rendered from the BUILT art (build/h5/vis), so they show the
track as it is in the game files: a small software renderer (painter's order far -> near, 2x supersampled), each triangle coloured by
its texture at the triangle's UV centre (x the material colour; cut-out texels skipped), sun + sky shading, distance haze, sky gradient.
Views: loading = above and behind the start / finish line looking down the track; track_image = from the outside of the lap point a
third of the way round, looking along the track. The loading picture gets the same white fade on its left edge as Rockingham's.
"""
import io
import json
import math
import os
import pickle

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .common import dds_read, left_of, srgb_to_lin, lin_to_srgb, tangents

SUN = np.array([0.45, 0.8, 0.35])
SUN /= np.linalg.norm(SUN)
SKY_TOP, SKY_LOW = np.array([86, 132, 196]), np.array([196, 212, 228])


def _tex_small(vis, stem, size=96):
    p = os.path.join(vis, "tex", stem + ".DDS")
    w, h, mips, fmt, data = dds_read(p)
    if fmt == 4:
        a = np.frombuffer(data[:w * h * 4], np.uint8).reshape(h, w, 4)
        im = Image.fromarray(a, "RGBA")
    else:
        im = Image.open(p)
        im.load()
        im = im.convert("RGBA")
    im = im.resize((min(size, im.width), min(size, im.height)), Image.BOX)
    return np.asarray(im, np.float32) / 255


def _candidates(gp):
    """Camera candidates for the two pictures: (loading list, track_image list) of (eye, target). Loading: above and behind the S/F
    line looking down the track, both sides, a few heights; track_image: from the outside of points round the lap."""
    R = np.asarray(gp["route"], np.float64)           # every 4 m from S/F
    n = len(R)
    T = tangents(R)
    L = left_of(T)
    C = np.asarray(gp["center"], np.float64)
    hw = np.linalg.norm((C[0::2] - C[1::2])[:, [0, 2]], axis=1) / 2
    W = float(np.median(hw)) if len(hw) else 6.0

    def view(i, back, up, out, ahead, side):
        i %= n
        p, t, l = R[i], T[i], L[i]
        eye = p - t * back + l * side * (W + out) + np.array([0, up, 0])
        tgt = R[(i + ahead) % n] + np.array([0, 1.0, 0])
        return eye, tgt
    k = max(8, int(round(150 / 4)))
    loading = [view(-k // 2 + dk, back, up, out, k, side) for side in (1.0, -1.0) for up in (16, 26) for back, out, dk in
               ((30, 6, 0), (10, 3, k // 2))]
    track = [view(int(n * f_), 0, up, 25, k, side) for f_ in (1 / 3, 0.5, 2 / 3, 0.2, 0.8) for side in (1.0, -1.0) for up in (22, 35)]
    return loading, track


def _score(stats):
    """Most visible track surface, little foreground filled by something close to the camera."""
    return stats["road"] - 2.5 * stats["near"]


def pick_view(meshes, mats, vis, cands, W, H):
    best, best_s = cands[0], -1e9
    for e, t in cands:
        _, st = render(meshes, mats, vis, e, t, W // 6, H // 6, ss=1, stats=True)
        sc = _score(st)
        if sc > best_s:
            best, best_s = (e, t), sc
    return best


def render(meshes, mats, vis, eye, tgt, W, H, fov=50.0, ss=2, stats=False):
    """-> (image, n triangles) or, with stats, (None, {road: share of the picture showing the road, near: share covered by things
    within 25 m of the camera})"""
    eye, tgt = np.asarray(eye, np.float64), np.asarray(tgt, np.float64)
    f = tgt - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 1, 0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    Wp, Hp = W * ss, H * ss
    fy = (Hp / 2) / math.tan(math.radians(fov) / 2)
    far = 2500.0
    cols, polys, depth = [], [], []
    texcache = {}
    budget = [4_000_000]
    st_road, st_near = [0.0], [0.0]

    def project(Q):                                   # camera-space points (..., 3) -> screen x, y
        zq = np.maximum(Q[..., 2], 1e-3)
        return Wp / 2 + fy * Q[..., 0] / zq, Hp / 2 - fy * Q[..., 1] / zq

    for m in meshes:
        mm = mats.get(m["mat"])
        if not mm or mm.get("kind") in ("blend", "decal"):
            continue
        P = m["pos"].astype(np.float64)
        T = m["tri"]
        q = P - eye
        C = np.stack([q @ r, q @ u, q @ f], -1)[T]          # (n, 3 corners, xyz) in camera space
        UV = m["uv"].astype(np.float64)[T]
        keep = (C[..., 2].min(1) > 1.0) & (C[..., 2].max(1) < far)
        if not keep.any():
            continue
        C, UV = C[keep], UV[keep]
        X, Y = project(C)
        keep = (X.max(1) > 0) & (X.min(1) < Wp) & (Y.max(1) > 0) & (Y.min(1) < Hp)
        C, UV = C[keep], UV[keep]
        if not len(C):
            continue
        Pw = (C[..., 0:1] * r + C[..., 1:2] * u + C[..., 2:3] * f)        # back to world-relative, for normals
        nrm = np.cross(Pw[:, 1] - Pw[:, 0], Pw[:, 2] - Pw[:, 0])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
        # subdivide what covers a lot of the picture (3D midpoints, re-projected: perspective-correct), so the texture shows
        for _ in range(6):
            X, Y = project(C)
            area = np.abs((X[:, 1] - X[:, 0]) * (Y[:, 2] - Y[:, 0]) - (X[:, 2] - X[:, 0]) * (Y[:, 1] - Y[:, 0])) / 2
            big = area > 220.0
            if not big.any() or budget[0] < len(C) * 3:
                break
            a, b, c = C[big, 0], C[big, 1], C[big, 2]
            ua, ub, uc = UV[big, 0], UV[big, 1], UV[big, 2]
            ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
            uab, ubc, uca = (ua + ub) / 2, (ub + uc) / 2, (uc + ua) / 2
            C4 = np.concatenate([np.stack(t, 1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
            U4 = np.concatenate([np.stack(t, 1) for t in ((ua, uab, uca), (uab, ub, ubc), (uca, ubc, uc), (uab, ubc, uca))])
            N4 = np.tile(nrm[big], (4, 1))
            C, UV, nrm = np.concatenate([C[~big], C4]), np.concatenate([UV[~big], U4]), np.concatenate([nrm[~big], N4])
        budget[0] -= len(C)
        X, Y = project(C)
        area = np.abs((X[:, 1] - X[:, 0]) * (Y[:, 2] - Y[:, 0]) - (X[:, 2] - X[:, 0]) * (Y[:, 1] - Y[:, 0]))
        ok_ = (area > 0.15) & (C[..., 2].min(1) > 1.0)
        C, UV, nrm, X, Y = C[ok_], UV[ok_], nrm[ok_], X[ok_], Y[ok_]
        if not len(C):
            continue
        stem = mm["main"]
        if stem not in texcache:
            try:
                texcache[stem] = _tex_small(vis, stem, 256)
            except Exception:
                texcache[stem] = np.full((4, 4, 4), 0.5, np.float32)
        tex = texcache[stem]
        th, tw_ = tex.shape[:2]
        uv = UV.mean(1)
        st = mm.get("main_st") or [1, 1, 0, 0]
        ui = (np.mod(uv[:, 0] * st[0] + st[2], 1.0) * tw_).astype(int).clip(0, tw_ - 1)
        vi = (np.mod(uv[:, 1] * st[1] + st[3], 1.0) * th).astype(int).clip(0, th - 1)
        c = tex[vi, ui]
        if mm.get("kind", "").startswith("cutout"):
            ok = c[:, 3] > 0.5
            C, nrm, X, Y, c = C[ok], nrm[ok], X[ok], Y[ok], c[ok]
            if not len(C):
                continue
            nrm = np.where((nrm @ SUN)[:, None] < 0, -nrm, nrm)
        col = srgb_to_lin(c[:, :3]) * np.asarray(mm.get("color", [1, 1, 1])[:3], np.float64)
        lam = np.clip(nrm @ SUN, 0, 1)
        sky = 0.5 + 0.5 * np.clip(nrm[:, 1], -1, 1)
        lit = col * (1.35 * lam[:, None] + 0.45 * sky[:, None])
        zc = C[..., 2].mean(1)
        fog = 1 - np.exp(-zc / 1400.0)
        lit = lit * (1 - fog[:, None]) + srgb_to_lin(SKY_LOW / 255.0) * fog[:, None]
        rgb = (np.clip(lin_to_srgb(np.clip(lit, 0, 1)), 0, 1) * 255).astype(np.uint8)
        if stats:
            ar = np.abs((X[:, 1] - X[:, 0]) * (Y[:, 2] - Y[:, 0]) - (X[:, 2] - X[:, 0]) * (Y[:, 1] - Y[:, 0])) / 2 / (Wp * Hp)
            zc_ = C[..., 2].mean(1)
            st_road[0] += float(ar[zc_ < 600].sum()) if mm.get("road") else 0.0
            st_near[0] += float(ar[zc_ < 25.0].sum())
        polys.extend(zip(X, Y))
        cols.append(rgb)
        # painter's order on the far end: NR2003's huge flat ground triangles (up to 1.6 km2) must go behind what stands on them
        depth.append(0.25 * zc + 0.75 * C[..., 2].max(1))
    if stats:
        return None, dict(road=min(st_road[0], 1.0), near=min(st_near[0], 1.0))
    img = Image.new("RGB", (Wp, Hp))
    g = np.linspace(0, 1, Hp)[:, None]
    sky = (SKY_TOP * (1 - g) + SKY_LOW * g).astype(np.uint8)
    img.paste(Image.fromarray(np.repeat(sky[:, None, :], Wp, 1)))
    if depth:
        cols = np.concatenate(cols)
        depth = np.concatenate(depth)
        dr = ImageDraw.Draw(img)
        for j in np.argsort(-depth):
            xs, ys = polys[j]
            dr.polygon([(xs[0], ys[0]), (xs[1], ys[1]), (xs[2], ys[2])], fill=tuple(int(v) for v in cols[j]))
    img = img.resize((W, H), Image.LANCZOS).filter(ImageFilter.UnsharpMask(radius=1.2, percent=60, threshold=2))
    return img, len(depth) if isinstance(depth, np.ndarray) else 0


def fade_left(img, share=0.17):
    W, H = img.size
    a = np.asarray(img, np.float32)
    x = np.arange(W) / (W * share)
    w = np.clip(1 - x, 0, 1) ** 1.4
    a = a * (1 - w[None, :, None]) + 255 * w[None, :, None]
    return Image.fromarray(a.astype(np.uint8))


def build(out_dir, ui_dir, log=print):
    vis = os.path.join(out_dir, "vis")
    meshes = pickle.load(open(os.path.join(vis, "meshes.pkl"), "rb"))
    mats = json.load(open(os.path.join(vis, "materials.json")))["materials"]
    gp = json.load(open(os.path.join(out_dir, "gameplay.json")))
    cl, ct = _candidates(gp)
    e1, t1 = pick_view(meshes, mats, vis, cl, 1920, 934)
    e2, t2 = pick_view(meshes, mats, vis, ct, 1600, 776)
    img, n = render(meshes, mats, vis, e1, t1, 1920, 934)
    fade_left(img).save(os.path.join(ui_dir, "loading.png"), optimize=True)
    img2, n2 = render(meshes, mats, vis, e2, t2, 1600, 776)
    img2.save(os.path.join(ui_dir, "track_image.png"), optimize=True)
    log(f"  pictures: loading.png 1920 x 934 ({n} triangles), track_image.png 1600 x 776 ({n2} triangles)")
