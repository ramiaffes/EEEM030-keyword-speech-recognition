"""Draw four development-training log-mel spectrograms at the same scale."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def font(size):
    for filename in ('/System/Library/Fonts/Supplemental/Arial.ttf',
                     '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
                     'DejaVuSans.ttf'):
        try:
            return ImageFont.truetype(filename, size)
        except OSError:
            pass
    return ImageFont.load_default()


def plot_examples(rows, features, target):
    speaker = min(r['speaker_id'] for r in rows if r['split'] == 'train')
    words = ('heed', 'had', 'hood', 'heard')
    examples = [next(r for r in rows if r['speaker_id'] == speaker and r['word'] == w)
                for w in words]
    peak = max(features[r['filename']].max() for r in examples)
    max_frames = max(r['frames'] for r in examples)
    palette = np.array([[17, 15, 42], [61, 36, 99], [128, 50, 111], [197, 72, 84],
                        [242, 131, 65], [251, 206, 105], [253, 246, 181]])

    def colours(levels):
        steps = np.linspace(-60, 0, len(palette))
        return np.stack([np.interp(levels, steps, palette[:, c]) for c in range(3)],
                        axis=-1).astype('uint8')

    page = Image.new('RGB', (1280, 870), 'white')
    draw = ImageDraw.Draw(page)
    ink = '#172d3e'
    draw.text((58, 25), 'How four spoken words distribute energy over time',
              font=font(36), fill=ink)
    draw.text((60, 81), f'Training speaker {speaker}  |  80 mel bands  |  25 ms window, 10 ms hop',
              font=font(23), fill=ink)
    width, height = 490, 188
    for i, row in enumerate(examples):
        left, top = 100 + (i % 2)*620, 180 + (i // 2)*307
        data = features[row['filename']]
        draw.text((left, top-49), row['word'] + '   /   ' + row['filename'],
                  font=font(22), fill=ink)
        draw.rectangle((left, top, left+width, top+height), fill='#e9edf0')
        active_width = max(1, round(width*len(data)/max_frames))
        rgb = Image.fromarray(colours(data.T[::-1]-peak)).resize(
            (active_width, height), Image.Resampling.NEAREST)
        page.paste(rgb, (left, top))
        for band in (0, 40, 79):
            y = top + height-1 - round((height-1)*band/79)
            draw.text((left-9, y), str(band), anchor='rm', font=font(16), fill=ink)
        draw.text((left-14, top-14), 'Bin', anchor='rm', font=font(15), fill=ink)
        for t in np.arange(0, max_frames*0.01 - 1e-7, 0.2):
            x = left + round(width*t/(max_frames*0.01))
            draw.line((x, top+height, x, top+height+4), fill=ink)
            draw.text((x, top+height+8), f'{t:.1f}', anchor='mt', font=font(16), fill=ink)
        draw.text((left+width/2, top+height+35), 'Frame start time (s)', anchor='mt',
                  font=font(17), fill=ink)
    bar = Image.fromarray(colours(np.linspace(-60, 0, 400)[None, :])).resize((400, 18))
    page.paste(bar, (65, 779))
    draw.text((65, 802), '−60 dB', font=font(17), fill=ink)
    draw.text((465, 802), '0 dB', anchor='rt', font=font(17), fill=ink)
    draw.text((499, 776), 'Power relative to the highest bin in these four examples.',
              font=font(19), fill=ink)
    draw.text((499, 807), 'Light grey marks time after the final frame.',
              font=font(18), fill=ink)
    page.save(Path(target))
