"""Audit the EXP192 Task 1 candidate bank and reproduce Source Han Sans renders."""
import argparse
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths
from siclink.exp99_t1_cal.audit import hi_res

RARE = "叿妅屾吢坔吅圸忎岄沝奀沯旵呇圼炏圭弜吙夼砳孖圲汖昍杳㺭斦旲旻牪杲玨杄屸灴夶坓砇杕"
FONT_URL = "https://raw.githubusercontent.com/adobe-fonts/source-han-sans/2.005R/OTF/SimplifiedChinese/SourceHanSansSC-Regular.otf"
LIST_URL = "https://raw.githubusercontent.com/jaywcjlove/table-of-general-standard-chinese-characters/main/data/characters.txt"


def render(code, font):
    char = chr(code)
    x, y, right, bottom = font.getbbox(char)
    tile = Image.new("L", (right - x, bottom - y))
    ImageDraw.Draw(tile).text((-x, -y), char, font=font, fill=255)
    tile = tile.crop(tile.getbbox())
    canvas = Image.new("L", (2000, 2000))
    canvas.paste(tile, ((2000 - tile.width) // 2, (2000 - tile.height) // 2))
    return np.asarray(canvas.resize((500, 500), Image.Resampling.LANCZOS)
                     .resize((64, 64), Image.Resampling.LANCZOS))


def render_chunk(codes, path):
    font = ImageFont.truetype(str(path), 1600)
    return np.stack([render(code, font) for code in codes])


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    assert ALLOW_KAGGLE_SUBMIT is False
    paths = load_paths()
    cache = paths.root / ".cache_tmp/bowen_calibrated"
    out = paths.runs / "bowen_calibrated"
    out.mkdir(parents=True, exist_ok=True)
    font, chars = cache / "SourceHanSansSC-Regular.otf", cache / "characters.txt"
    ordered = chars.read_text().splitlines()[:3048]
    assert len(set(ordered)) == 3048 and ordered[-1] == "剿" and chars.read_text().splitlines()[3048] == "静"
    with np.load(paths.runs / "exp56_render_transfer/mapping.npz") as mapping:
        codes = mapping["code"]
    with np.load(paths.official / "train/pictures.npz") as pictures:
        truth = pictures["images"]
    assert len(set(codes.tolist())) == len(truth) == 2748
    # Smoke-test font output with one glyph independently of the official bank.
    smoke = render_chunk([ord("一")], font)
    assert smoke.shape == (1, 64, 64) and smoke.max() == 255
    aliases = {"㬵": "胶", "塞": "塞"}
    recovered = list(map(chr, codes))
    canonical = [aliases.get(char, char) for char in recovered]
    train = set(canonical)
    assert len(train) == 2748 and train <= set(ordered)
    standard = set(ordered) - train
    supplied = standard | set(RARE)
    assert len(standard) == 300 and len(set(RARE)) == 40 and len(supplied) == 340
    lock = paths.root / "submissions/exp79_task1_raster/LOCK.json"
    shipped = json.loads(lock.read_text())["candidate_characters"]
    assert len(set(shipped)) == 340
    exp192 = paths.root / "submissions/exp192_t2_window_tta"
    pinned_sha = "3ff0dd10fa446aea86c8013c5f34e0181dc2342cea14d8cc20a8a6144e824083"
    assert sha(exp192 / "kaggle_submission.zip") == pinned_sha
    # Verify that EXP192's actual Task 1 PNGs can be decoded against the locked bank.
    by_image = {img.tobytes(): char for img, char in zip(hi_res(list(map(ord, shipped))), shipped)}
    assert len(by_image) == 340
    observed = []
    with ZipFile(exp192 / "submission.zip") as package:
        for name in package.namelist():
            if name.startswith("task1/test_task1_") and name.endswith(".png"):
                image = Image.open(io.BytesIO(package.read(name))).convert("L")
                observed.append(by_image.get(image.tobytes()))
    assert len(observed) == 2720
    with ThreadPoolExecutor(args.workers) as pool:
        rendered = np.concatenate(list(pool.map(
            lambda part: render_chunk(part, font), np.array_split(list(map(ord, canonical)), args.workers))))
    alias_checks = {}
    raw_matches = (rendered == truth).all((1, 2))
    for old, new in aliases.items():
        idx = recovered.index(old)
        raw = render_chunk([ord(old)], font)[0]
        alias_checks[old] = dict(canonical=new, raw_pixel_exact=bool(np.array_equal(raw, truth[idx])),
                                 canonical_pixel_exact=bool(raw_matches[idx]))
    crisp = ((rendered >= 128) * 255).astype(np.uint8)
    bin_gt = ((truth >= 128) * 255).astype(np.uint8)
    same = (crisp == bin_gt).all((1, 2))
    exact = np.full(len(truth), 100, dtype=np.float32)
    if not same.all():
        from siclink.metrics import eval_ocf_uint8
        exact[~same] = eval_ocf_uint8(crisp[~same], truth[~same])
    report = dict(ALLOW_KAGGLE_SUBMIT=False, exp192_kaggle_zip_sha256=pinned_sha,
                  candidates=dict(shipped=len(shipped), disclosed=len(supplied),
                      overlap=len(set(shipped) & supplied), common_standard=len(set(shipped) & standard),
                      common_rare=len(set(shipped) & set(RARE)), shipped_only=sorted(set(shipped) - supplied),
                      disclosed_only=sorted(supplied - set(shipped)), exp192_pngs_matched=sum(x is not None for x in observed),
                      exp192_used_unique=len(set(observed) - {None}),
                      exp192_rows_with_shipped_only=sum(x is not None and x not in supplied for x in observed)),
                  render=dict(glyphs=len(codes), alias_checks=alias_checks, raw_pixel_exact=int((rendered == truth).all((1, 2)).sum()),
                      thresholded_pixel_exact=int(same.sum()), exact_ocf=float(exact.mean()),
                      font_sha256=sha(font), character_list_sha256=sha(chars),
                      font_url=FONT_URL, font_license="SIL OFL 1.1", character_list_url=LIST_URL,
                      character_list_license="MIT", freetype=features.version("freetype2")))
    path = out / "task1_audit.json"
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    partial.replace(path)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
