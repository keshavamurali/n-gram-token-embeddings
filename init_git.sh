#!/bin/bash
# Initialise a local git repository for this project and make the first commit.
#
#   bash init_git.sh
#
# Attaching a remote later:
#   git remote add origin <url>
#   git push -u origin main
#
# What is committed: source, experiments, tests, both write-ups, and the recorded
# results.  What is not: the corpus and tokenizer cache under data/ (31 MB, and
# regenerated bit-identically by experiments/x0_build_data.py), plus __pycache__.

set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -d .git ]]; then
  echo "A git repository already exists here. Nothing was changed."
  echo "Current status:"
  git status --short
  exit 0
fi

git init -q
git branch -M main 2>/dev/null || true

# Set author only if the machine has no global identity configured, so an existing
# global config is never overridden.
git config user.name  >/dev/null 2>&1 || git config user.name  "Keshava Murali"
git config user.email >/dev/null 2>&1 || git config user.email "keshava@smartsentry.ai"

git add -A
git commit -q -F - <<'MSG'
Character n-gram features for tied embeddings

Replaces the byte-position codec of arXiv:2605.29459 with hashed character
n-grams, and ties the output head to the same projection matrix.

Result: at an identical 794,625 input+output parameters, validation loss
3.056 vs 3.247 nats -- 0.191 better. The published codec leaves 76% of its
own feature slots permanently unused (rank 943 of a 4,096 budget); hashed
n-grams fill all of them (rank 3,246).

Contents
  ngfeat/       feature maps (byte-position and n-gram), tied head, model
  experiments/  x0 build data, x1..x6 the measurements and the report
  tests/        22 correctness tests
  verify.py     recompute the central claims and check them against
                results/expected.json
  results/      recorded outputs, including expected.json
  README.md     working reference
  WALKTHROUGH.md  one sentence traced end to end
  report.html   full write-up with figures

Reproducing: pip install -r requirements.txt, then
python experiments/x0_build_data.py (rebuilds data/ bit-identically),
then x1..x6. See README "Reproducing".

Negative results are kept deliberately: matrix rank predicted uniform
hashing would beat frequency-split allocation and training showed the
opposite; distinct n-gram count grows linearly with vocabulary, not
sublinearly as first assumed.
MSG

echo "Initialised and committed on branch $(git rev-parse --abbrev-ref HEAD)."
echo
git --no-pager log --stat --oneline -1 | tail -n 5
echo
echo "$(git ls-files | wc -l | tr -d ' ') files tracked. Ignored (regenerable):"
git status --short --ignored | grep '^!!' | sed 's/^!! /  /' || true
echo
echo "Next:  git remote add origin <url> && git push -u origin main"
