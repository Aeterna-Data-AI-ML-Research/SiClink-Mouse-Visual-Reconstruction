"""text changes of the private notebook for the file of December 27; {..} are filled in once the drawings are final. usage: nbtext.py total added known_total train t1 [write=1]"""
import sys
p = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/kaggle_kernels/siclink-private-entry/four_tasks.py'
s = open(p).read(); total, added, kn, tr, t1 = sys.argv[1:6]
def r(a, b):
    global s; assert s.count(a) == 1, (a[:70], s.count(a)); s = s.replace(a, b)
r("About 1,110,000 images: the training", f"About {total} images: the training")
r("simple parts put together in new ways, and others).\n", f"simple parts put together in new ways, and others). New in this version are {added} pictures of further kinds: characters with strokes left out, added or replaced, first and last strokes of characters, characters mixed from two (the stroke kinds in large numbers, 477,000 pictures), framed parts, new pairs of parts, 60,000 glyphs of GlyphWiki, and shapes built by 149 simple drawing programs.\n")
r("in 24 of 600 as a character we know (16 training characters and 8 of the 340 characters of Task 1)", f"in {kn} of 600 as a character we know ({tr} training characters and {t1} of the 340 characters of Task 1)")
r("We did not try to recover the presentation order of session 6.\n", "We did not try to recover the presentation order of session 6.\n# The further kinds of this version were chosen without the test recordings: we left out whole kinds of invented shapes, simulated their responses, and kept an addition only if it improved the drawings of kinds it had not seen. A last test used real responses: the 343 check characters, with every near relative taken out of the practice images (a harder test than the one below). There the new practice images raised the score from 27.1 to 30.3 for mouse 1 and from 19.2 to 21.1 for mouse 2.\n")
r("This version adds the rhythm of the short stretches (Task 3) and rare characters among the practice images (Task 4).", "This version adds clues about the state of the brain, learned from the training trials, and rescored networks (Task 3), and many more kinds of practice images (Task 4).")
r("| **94.7** | **72.0** | **83.3** |\n", "| 94.7 | 72.0 | 83.3 |\n# | + all networks score once more, with the unknown neighbours filled in from this last round | **95.0** | **72.2** | **83.6** |\n")
r("That is 93.8% (mouse 1) and 67.1% (mouse 2)", "That is 94.0% (mouse 1) and 67.6% (mouse 2)")
r("| Task 4: 210,000 glyphs of GlyphWiki as further practice images | No gain on top of the rare Unicode characters. Not used |", "| Task 4: 210,000 glyphs of GlyphWiki at full weight | Worse for real characters, better for unusual shapes. 60,000 of them are part of this version |")
r("| [Table of common characters, Level 1]", "| [GlyphWiki](https://glyphwiki.org/), data file of December 26, 2026 | The GlyphWiki contributors | Free use, copying and distribution, with or without changes | Practice images of Task 4: glyphs, and stroke skeletons for the invented shapes |\n# | [Table of common characters, Level 1]")
if 'write=1' in sys.argv: open(p, 'w').write(s); print('written')
else: print('all passages found, nothing written')
