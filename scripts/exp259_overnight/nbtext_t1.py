"""EXP259: notebook text for the new Task 1 and Task 2 answers (kaggle_kernels/siclink-task3-fusion/order_v2.py). Run once; every replacement must match exactly one place. Task 3 numbers follow in nbtext_t3.py."""
from pathlib import Path
p = Path(__file__).resolve().parents[2] / 'kaggle_kernels/siclink-task3-fusion/order_v2.py'
s = p.read_text()


def sub(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:80])
    s = s.replace(a, b)


def span(a, z, b):
    """replace from the start of a up to the start of z"""
    global s
    assert s.count(a) == 1 and s.count(z) == 1, (s.count(a), s.count(z), a[:60])
    i, k = s.index(a), s.index(z)
    assert i < k
    s = s[:i] + b + s[k:]


sub("| Task 1 (2,720 images) | Ours: the 340 unseen characters, found from the recordings | Every group of 20 trials gets its character |",
    "| Task 1 (2,720 images) | Ours: the order, and the 340 unseen characters found from the recordings | Every group of 20 trials gets its character |")
span("# **Search.** Our two image decoders predict", "# %%\nimages = {}", """# **Which groups belong together: the order.** Task 1 is a separate block of 6,800 trials, 20 for each character, in one random order. That order is also the same in all eight recordings.
# So the groups of different recordings can be joined without looking at any picture: a group sits at the same 20 places of the block in every recording.
# With three recordings left out completely, the order still named 94 of 94 clear groups of mouse 1 correctly. For mouse 2, whose names always come from an order built without the recording in question, it was 191 of 194.
#
# **Which character a group shows: the pictures.** With all eight recordings joined, a character has 80 trials per mouse. Three models predict the response to any picture, also to characters nobody has shown before:
# our two image decoders, and a Gaussian-process regression from picture features to responses. The steps:
# 1. a first search assigns groups to characters one to one, refits how strongly each neuron follows the prediction (a group is always scored by a fit that has not seen it), and picks the 40 rare characters;
# 2. the order joins the groups of all recordings;
# 3. all 340 groups are named again at once, from all three models together. This corrected one early mistake that had survived every step before.
#
# **Controls.** All 300 known characters are ranked first among the 1,714 candidates by fits that have not seen them. When we hid 30 of them at a time among the rare candidates, all 300 were found again.
# Mouse 1 alone leads to the same 40 rare characters.
#
# No list of the 40 characters and no answer from anyone else goes into the search. As an outside check *after* the answers were final, we compared them with the public v10 images:
# the 40 characters are the same, and so are 99.6% of the 2,720 images.

""")
sub("# The Task 2 session follows the same five orders, with four trials per unlabelled character.\n",
    "# The Task 2 session follows the same five orders, with four trials per unlabelled character. The Task 1 trials are a block of their own at one end of the session (section 2).\n")
span("# **Task 1.** An earlier attempt with older decoders", "# **Task 3 on hidden trials**", """# **Task 1.** An earlier attempt with older decoders found 6 of the 40 unknown characters. Better decoders and averaging the sessions of a mouse gave 38. The shared order and the third model gave all 40 with a clear lead,
# except for one pair of nearly identical characters.
#
""")
sub("# With a shuffled order the method gains nothing.\n", """# With a shuffled order the method gains nothing. In this version a network that predicts the spikes of a trial from its neighbours (see Task 3) decides the uncertain groups of mouse 2:
# in the rehearsal 829 uncertain groups went from 84% to 98% right.
""")
span("# | Looking for a shared presentation order in Task 1 |", "#\n# **Limits**", "")
span("# * One or two of the 40 extra Task 1 characters", "# * The heavy steps are precomputed", "")
p.write_text(s)
print('saved', len(s.splitlines()), 'lines')
