from .guard import *
from q7.download import get
import urllib.request as u
uri='https://huggingface.co/techwithsergiu/Qwen3.5-text-9B-bnb-4bit/resolve/220c703421073067939e7ad5cd733b5a85e07118/'
if __name__=='__main__':
    guard()
    for name in ['config.json','generation_config.json','tokenizer_config.json','tokenizer.json','merges.txt','vocab.json','chat_template.jinja']:
        p=owned(BASE/name)
        if not p.exists():p.write_bytes(u.urlopen(uri+name,timeout=60).read())
    get(uri+'model.safetensors',BASE/'model.safetensors',7640179842,MODEL_HASH)
