"""Notebook text for the entry of December 30 (package out9 = the entry of December 27 with one change: mouse 1's newer practice images at four times the weight, EXP267).
Starts from the notebook source of commit cde7c2a (the state the bundle9 folder was built with; code identical to today's, checked with git diff) and changes three text passages; every passage must be found exactly once.
Writes four_tasks.py, kernel-metadata.json and build_notebook.py into the scratch folder k9 and builds the notebook there. The pair-pool text of December 29 (nbtext10.py) stays in kaggle_kernels/siclink-private-entry.
usage: nbtext11.py"""
import shutil
import subprocess
import sys
R = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6'; K = R + '/kaggle_kernels/siclink-private-entry/'; O = '/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad/k9/'
shutil.rmtree(O, ignore_errors=True); __import__('os').makedirs(O)
s = subprocess.run(['git', '-C', R, 'show', 'cde7c2a:kaggle_kernels/siclink-private-entry/four_tasks.py'], capture_output=True, text=True, check=True).stdout
now = open(K + 'four_tasks.py').read()
code = lambda t: [ln for ln in t.split('\n') if not ln.startswith('#')]
assert code(s) == code(now), 'the code lines differ from the present notebook source'


def r(a, b):
    global s
    assert s.count(a) == 1, (a[:70], s.count(a)); s = s.replace(a, b)


r('for mouse 1 more weight did not pass our rule.',
  'for mouse 1 more weight did not pass our rule on December 27 (kinds left out: -0.35 +- 0.40), although the check characters gained. **New in this version (December 30): mouse 1 gets four times the weight for the newer kinds too.** '
  'A second test on the 343 check characters gave +2.0 +- 0.5 against weight 1, and eight or sixteen times no more. This is the only change against the entry of December 27 (115.04): Tasks 1 to 3 and the drawings of mouse 2 are identical, '
  'so the leaderboard measures this one choice. Our local tests have misjudged a Task 4 change of this size once (December 29), so we give no estimate for it.')
r('This version adds clues about the state of the brain, learned from the training trials, and rescored networks (Task 3), and many more kinds of practice images (Task 4).',
  '115.04 on December 27 with clues about the state of the brain, learned from the training trials, rescored networks (Task 3) and many more kinds of practice images (Task 4). '
  '114.94 on December 29 with pairs of font parts added for Task 4, whose stock was learned from the unlabelled Task 4 recordings; that addition lost 0.10 and is not part of this version. '
  'This version is the one of December 27 with one change for Task 4 (mouse 1, see section 5).')
r('This permission names Tasks 1 to 3. So for Task 4 we use **no order** and train on **training trials only**.',
  'This permission named Tasks 1 to 3 at first; since December 28 the hosts\' [FAQ](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/discussion/773616) allows the same for Task 4. '
  'This version does not use it: for Task 4 we use **no order** and train on **training trials only**.')
assert '23 shapes' not in s and '23 real' not in s
open(O + 'four_tasks.py', 'w').write(s)
for f in ('kernel-metadata.json', 'build_notebook.py'): shutil.copy(K + f, O + f)
subprocess.run([sys.executable, O + 'build_notebook.py'], check=True)
print('written', O)
