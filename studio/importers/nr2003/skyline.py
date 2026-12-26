"""The sky painted on an NR2003 track's backdrop.

Most tracks' horizon pictures are strips of trees and hills with nothing above them. Some (Bathurst, Dover 1990, Rouen, Dundrod, Zandvoort:
s_horizona.mip .. l, horiz0.mip .. 11) are whole photographs, clouds and all, on panels up to kilometres high. NR2003 shows no other sky behind
them. Heat 5 does: the panels stood in it as a box with a straight upper edge, in daylight at night too. The sky part becomes see-through here."""
import numpy as np


def _median(a, k):
    p = np.pad(a, k, mode="edge")
    return np.median(np.stack([p[i:i + len(a)] for i in range(2 * k + 1)]), 0)


def skyline(rgba):
    """-> the row of each column where the land starts (everything above it is sky), or None when this is no such photograph: no land at
    its lower edge, or less than a tenth of it sky."""
    a = np.asarray(rgba)
    if a.shape[0] < 16 or a.shape[1] < 16 or (a[..., 3] < 250).mean() > .02:
        return None
    r, g, b = (a[..., i].astype(np.float32) for i in range(3))
    lum = .3 * r + .59 * g + .11 * b
    top = np.maximum(r, g)
    H, W = lum.shape
    land = (b < top - 24) | ((b < top - 6) & (lum < 125)) | ((lum < 92) & (b < 1.12 * top + 2))   # green / brown, or dark without being blue
    land |= lum < .88 * np.percentile(lum[:H * 35 // 100], 5)                           # or darker than the darkest sky (blue hills: WMMP)
    gap = max(9, H // 28)
    if land[:max(4, H // 10)].mean() > .2:                                              # trees up to the upper edge
        return None
    if land[-max(3, H // 40):].mean() < .6:                                             # the sea (Porto): one straight edge
        row = lum.mean(1)
        k = 4
        d = np.array([row[y - k:y].mean() - row[y:y + k].mean() for y in range(k, H - k)])
        if d.max() < 25:
            return None
        cut = np.full(W, int(d.argmax()) + k, np.float32)
    else:
        cut, run, done = np.full(W, H, np.float32), np.zeros(W, int), np.zeros(W, bool)
        for y in range(H - 1, -1, -1):                                                  # up from the lower edge to the first real sky
            on = land[y] & ~done
            cut[on] = y
            run = np.where(land[y], 0, run + 1)
            done |= run >= gap
        cut = np.minimum(_median(cut, max(6, W // 42)), _median(cut, 1))
        for x in range(W):                                                              # crumbs of bright cloud on the treetops
            y = int(cut[x])
            while y < H - 1 and not land[y, x] and lum[y, x] > 150:
                y += 1
            cut[x] = y if y - cut[x] <= 2 * gap else cut[x]
    return None if cut.mean() < H * .1 or cut.mean() > H - 2 else cut.astype(int)


def cut_sky(rgba):
    """-> the picture with its sky see-through, or None when it has none"""
    cut = skyline(rgba)
    if cut is None:
        return None
    out = np.array(rgba, copy=True)
    out[..., 3] = np.where(np.arange(out.shape[0])[:, None] < cut[None], 0, 255)
    return out
