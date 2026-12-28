"""EXP262: brings the notebook and dataset texts up to the new Task 4 method. Works on COPIES in the folder given (default: a dry run in /tmp/siclink262/texts); `go` writes into kaggle_kernels/siclink-four-tasks.
usage: texts.py images starts1 starts2 score1 score2 same [go]     images: size of the practice set in words, score1/2: test scores, same: number of drawings that are exactly a training character"""
import shutil
import sys
from pathlib import Path
K = Path(__file__).resolve().parents[2] / 'kaggle_kernels/siclink-four-tasks'
images, s1, s2, a1, a2, same = sys.argv[1:7]
D = K if 'go' in sys.argv else Path('/tmp/siclink262/texts')
D.mkdir(exist_ok=True)


def edit(name, pairs):
    s = (K / name).read_text()
    for a, b in pairs:
        assert s.count(a) == 1, (name, s.count(a), a[:80])
        s = s.replace(a, b)
    (D / name).write_text(s)
    print(name, len(pairs), 'changes')


edit('four_tasks.py', [
    ("# 2. **Practice images.** About 340,000 images: the training characters, other characters of an open-licence font, characters recombined from parts, and loose strokes. For every new shape, each practice image gets a probability:\n",
     f"# 2. **Practice images.** About {images} images: the training characters, other characters of an open-licence font, characters recombined from parts, loose strokes, and 24 further sorts of signs (Japanese kana, Korean syllables, Yi, Tangut, radicals, simple parts put together in new ways, and others).\n#    For every new shape, each practice image gets a probability:\n"),
    ("# 3. **First drawing.** A network trained mostly on simulated responses turns the evidence into a first image.\n# 4. **Adjustment.** The pixels are changed step by step (120 steps) until the *expected* score over the likely practice images is as high as possible. For mouse 2 we do this from three starting images and keep the drawing with the best expected score.\n",
     "# 3. **Evidence from the other direction.** A regression and small matching networks learn to go from the *measured response* to the picture. Every practice image gets extra points if they agree with it, with a correction so that ordinary-looking characters are not preferred.\n"
     "# 4. **First drawing.** A network trained mostly on simulated responses turns the evidence into a first image.\n"
     f"# 5. **Adjustment.** The pixels are changed step by step (300 steps) until the *expected* score over the likely practice images is as high as possible. The practice images are turned, moved and bent onto the drawing in the way the official scorer does it. We do this from {s1} starting images and keep the drawing with the best expected score.\n"),
    ("in 17 of 600 as a training character", f"in {same} of 600 as a training character"),
    ("(do the shapes look like characters? how large is the unexplained part?), but fitted no setting to them.",
     "(do the shapes look like characters? how large is the unexplained part?), but fitted no setting to them.\n# One diagnosis led to a change: some shapes looked unlike anything in our first practice set. We then added the 24 further sorts of signs with weights fixed beforehand, and did not tune them to the test recordings."),
    ("# | Task 4: searching for new images around the best practice images | No gain, the response model cannot tell them apart |\n",
     "# | Task 4: searching for new images around the best practice images | No gain in two attempts. Many odd images explain a response equally well |\n"),
    ("| Rendering the unseen characters of Task 1 and most practice images of Task 4 |\n",
     "| Rendering the unseen characters of Task 1 and most practice images of Task 4 |\n"
     "# | [Noto fonts](https://github.com/google/fonts) (Sans Yi, Miao, Vai, Lisu, Linear A, Linear B, Cuneiform and others, Nushu, Serif Tangut, Serif Khitan Small Script) | The Noto project authors | SIL Open Font License 1.1 | Practice images of Task 4 from other scripts |\n"
     "# | [NomNaTong 5.20](https://github.com/nomfoundation/font) | Vietnamese Nôm Preservation Foundation | MIT | Practice images of Task 4: Chữ Nôm characters |\n"),
])
edit('README.md', [
    ("about 38 (mouse 1) and 30.5 (mouse 2).", f"about {a1} (mouse 1) and {a2} (mouse 2)."),
    ("17 of the 600 ended up as exactly a training character", f"{same} of the 600 ended up as exactly a training character"),
    ("(SIL OFL 1.1; Task 1 characters and practice images of Task 4), ", "(SIL OFL 1.1; Task 1 characters and practice images of Task 4), [Noto fonts](https://github.com/google/fonts) (SIL OFL 1.1) and [NomNaTong](https://github.com/nomfoundation/font) (MIT) for practice images of Task 4 from other scripts, "),
])
