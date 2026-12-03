"""
Shared helpers for the presentation animations (Annette, 2026-12-02). Not paper figures.

Slide style: 16:9 (13.33 x 7.5 in), large text, same colours as the paper figures (fig_style.py:
NWIS grey, restored + NWIS gold, restored blue; water-type colours from water_palette.py).
Output: animated GIFs in manuscript/presentation/.

GifWriter collects matplotlib frames and writes one GIF with a single shared palette (no colour
flicker between frames) and a duration per frame (holds on key frames).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code/02_inventory'))
import fig_style as S  # noqa: E402

OUT = ROOT / 'manuscript/presentation'
OUT.mkdir(parents=True, exist_ok=True)

W_IN, H_IN, DPI = 13.333, 7.5, 120            # 1600 x 900 px
BODY, TITLE, BIG = 16, 20, 30                 # slide font sizes (pt)
NWIS, BOTH, RESTORED, NWIS_DARK = S.NWIS, S.BOTH, S.RESTORED, S.NWIS_DARK


def apply():
    S.apply()                                  # Arial, line widths, no legend frames
    plt.rcParams.update({
        'font.size': BODY, 'axes.titlesize': TITLE, 'axes.labelsize': BODY, 'xtick.labelsize': BODY,
        'ytick.labelsize': BODY, 'legend.fontsize': BODY, 'legend.title_fontsize': BODY,
        'axes.titleweight': 'bold', 'axes.linewidth': 1.3,
    })


def new_figure():
    return plt.figure(figsize=(W_IN, H_IN), dpi=DPI)


class GifWriter:
    def __init__(self, fig):
        self.fig, self.frames, self.ms = fig, [], []

    def add(self, ms):
        self.fig.canvas.draw()
        img = Image.frombuffer('RGBA', self.fig.canvas.get_width_height(), self.fig.canvas.buffer_rgba())
        self.frames.append(img.convert('RGB'))
        self.ms.append(int(ms))

    def save(self, name):
        # one palette for all frames, taken from the last (fullest) frame + the first
        ref = Image.new('RGB', (self.frames[0].width, self.frames[0].height * 2))
        ref.paste(self.frames[0], (0, 0))
        ref.paste(self.frames[-1], (0, self.frames[0].height))
        pal = ref.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
        # pure white must stay white (median cut can average it with antialiasing pixels), and
        # Pillow's quantize(palette=...) maps white to (252,252,252): map colours ourselves instead
        p = np.array(pal.getpalette()[:255 * 3], dtype=float).reshape(-1, 3)
        p[np.argmax(p.sum(axis=1))] = 255
        q = []
        for f in self.frames:
            a = np.asarray(f).reshape(-1, 3)
            uniq, inv = np.unique(a, axis=0, return_inverse=True)
            near = np.argmin(((uniq[:, None, :].astype(float) - p[None]) ** 2).sum(axis=2), axis=1)
            im = Image.fromarray(near[inv.ravel()].astype(np.uint8).reshape(f.height, f.width), 'P')
            im.putpalette(p.astype(np.uint8).ravel().tolist())
            q.append(im)
        path = OUT / f'{name}.gif'
        q[0].save(path, save_all=True, append_images=q[1:], duration=self.ms, loop=0, optimize=True)
        self.frames[-1].save(OUT / f'{name}_last_frame.png')
        if getattr(self, 'mp4', False):
            self.save_mp4(name)
        print(f'saved {path} ({len(q)} frames, {sum(self.ms) / 1000:.1f} s, '
              f'{path.stat().st_size / 1e6:.1f} MB)')
        return path

    def save_mp4(self, name, fps=30):
        """MP4 (H.264) from the full-colour frames; each frame repeated to match its duration.
        Needs the imageio-ffmpeg package (bundled ffmpeg; installed 2026-12-02)."""
        import imageio_ffmpeg
        path = OUT / f'{name}.mp4'
        w, h = self.frames[0].size
        wr = imageio_ffmpeg.write_frames(str(path), (w, h), fps=fps, codec='libx264', pix_fmt_out='yuv420p',
                                         quality=8, macro_block_size=8)
        wr.send(None)
        for f, ms in zip(self.frames, self.ms):
            b = np.ascontiguousarray(np.asarray(f)).tobytes()
            for _ in range(max(1, round(ms * fps / 1000))):
                wr.send(b)
        wr.close()
        print(f'saved {path} ({path.stat().st_size / 1e6:.1f} MB)')
        return path
