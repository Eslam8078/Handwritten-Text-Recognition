import io
import numpy as np
from PIL import Image


def imdecode_gray(buf):
    img = Image.open(io.BytesIO(bytes(buf)))
    if img.mode in ('RGBA', 'LA', 'P'):
        img = img.convert('RGBA')
        bg = Image.new('RGBA', img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    return np.array(img.convert('L'), dtype=np.uint8)


def warp_scale_translate(src, M, dsize, dst):
    """Bilinear affine warp (scale+translate only) into dst, leaving pixels outside the source untouched."""
    W, H = dsize
    fx, tx, fy, ty = float(M[0, 0]), float(M[0, 2]), float(M[1, 1]), float(M[1, 2])
    sh, sw = src.shape
    xs = (np.arange(W) - tx) / fx
    ys = (np.arange(H) - ty) / fy
    s = src.astype(np.float32)
    x0 = np.floor(xs).astype(int); y0 = np.floor(ys).astype(int)
    ax = (xs - x0).astype(np.float32); ay = (ys - y0).astype(np.float32)
    x1 = np.clip(x0 + 1, 0, sw - 1); y1 = np.clip(y0 + 1, 0, sh - 1)
    x0c = np.clip(x0, 0, sw - 1); y0c = np.clip(y0, 0, sh - 1)
    top = s[y0c][:, x0c] * (1 - ax) + s[y0c][:, x1] * ax
    bot = s[y1][:, x0c] * (1 - ax) + s[y1][:, x1] * ax
    out = top * (1 - ay)[:, None] + bot * ay[:, None]
    mx = (xs >= 0) & (xs <= sw - 1)
    my = (ys >= 0) & (ys <= sh - 1)
    mask = my[:, None] & mx[None, :]
    res = np.array(dst, dtype=np.float64)
    res[mask] = out[mask]
    return res
