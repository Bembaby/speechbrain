set -euxo pipefail
git worktree add --detach ../source ea85f5b694270442dada03cb5cc03ab551ef0290
cd ../source
git diff --check c672b6607d195b1fd2bf6e66c4b1eb281798bc02 HEAD
python -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev]' 'transformers==4.55.4'
python -m pytest -q tests/unittests/test_g2p.py
pre-commit run -a > /tmp/precommit.log 2>&1 || { tail -70 /tmp/precommit.log; exit 1; }
tail -20 /tmp/precommit.log
