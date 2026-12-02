"""Cut each reviewed flower photo out of its background for the bouquet illustration.

    python -m src.flower_cutouts            # writes web/images/cutouts/<slug>.webp

Uses rembg with the BiRefNet-lite model (MIT licensed), then cleans the mask: every pixel becomes
fully opaque or fully clear, and only the main flower regions are kept. The cut-outs are edited
versions of the Commons photos, so credits.csv marks them as modified under the same license.
"""

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from scipy import ndimage

from src.flower_images import CREDITS_PATH, IMAGES_DIR

CUTOUT_DIR = IMAGES_DIR / "cutouts"
REJECTS_PATH = IMAGES_DIR.parent.parent / "data" / "raw" / "manual" / "cutout_rejects.csv"
MODEL = "birefnet-general-lite"


def clean_mask(cutout, threshold=140, min_share=0.15):
    """Drop faint ghost regions and specks, fill holes, and soften the edge by about one pixel."""
    mask = np.array(cutout.getchannel("A")) > threshold
    labels, count = ndimage.label(mask)
    if count:
        sizes = ndimage.sum(mask, labels, range(1, count + 1))
        mask = np.isin(labels, [i + 1 for i, size in enumerate(sizes) if size >= min_share * sizes.max()])
    mask = ndimage.binary_fill_holes(mask)
    cutout.putalpha(Image.fromarray((mask * 255).astype("uint8")).filter(ImageFilter.GaussianBlur(1.2)))
    box = cutout.getbbox()
    return cutout.crop(box) if box else cutout


def main():
    from rembg import new_session, remove

    session = new_session(MODEL)
    CUTOUT_DIR.mkdir(parents=True, exist_ok=True)
    credits = pd.read_csv(CREDITS_PATH, keep_default_na=False)
    rejected = set(pd.read_csv(REJECTS_PATH)["slug"])
    for row in credits.itertuples():
        path = CUTOUT_DIR / f"{row.slug}.webp"
        if path.exists() or row.slug in rejected:
            continue
        cutout = clean_mask(remove(Image.open(IMAGES_DIR / row.file).convert("RGB"), session=session))
        cutout.thumbnail((420, 420))
        cutout.save(path, "WEBP", quality=82)
        print(row.slug, flush=True)
    # Cut-outs rejected on review (insects, fragments) are removed; those flowers keep their card photo.
    for slug in rejected:
        (CUTOUT_DIR / f"{slug}.webp").unlink(missing_ok=True)
    print(f"{len(list(CUTOUT_DIR.glob('*.webp')))} cut-outs in {CUTOUT_DIR}")


if __name__ == "__main__":
    main()
