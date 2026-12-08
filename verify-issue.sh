set -euxo pipefail
git worktree add --detach ../source c672b6607d195b1fd2bf6e66c4b1eb281798bc02
cd ../source
python -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . 'transformers==4.55.4' pytest
python - <<'PY'
from pathlib import Path
from types import SimpleNamespace
from transformers import BertTokenizerFast
import torch
from speechbrain.integrations.huggingface.wordemb.transformer import TransformerWordEmbeddings
from speechbrain.integrations.huggingface.wordemb.util import expand_to_chars
class Model(torch.nn.Module):
    device=torch.device('cpu')
    def forward(self, input_ids, **kw):
        return SimpleNamespace(hidden_states=(input_ids.float().unsqueeze(-1).repeat(1,1,2),))
vocab = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', 'red', ',', 'play', '##ing', 'next']
p=Path('/tmp/vocab.txt')
p.write_text('\n'.join(vocab)+'\n')
emb=TransformerWordEmbeddings(Model(),BertTokenizerFast(vocab_file=str(p)),layers=[0])
for txt,chars,wrong in [('red, next',[1,1,1,0,1,1,1,1],6),('playing next',[1]*7+[0]+[1]*4,8),('red next',[1,1,1,0,1,1,1,1],9)]:
    tokens=emb.embeddings(txt)
    after=expand_to_chars(tokens[None],torch.tensor([chars]),torch.ones(1),0)[0,-1].tolist()
    print(txt,tokens[:,0].tolist(),after,'expected next token',9)
    assert after==[wrong,wrong]
batch=emb.batch_embeddings(['red, next','playing next','red'])
print('Batch token IDs at word position 1:',batch[:,1,0].tolist())
assert batch[:2,1,0].tolist()==[6,8]
PY
