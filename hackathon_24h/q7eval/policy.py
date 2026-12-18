from q7.guard import *
from danseo.collect import fetch,clean,re,sha,dt
import json
P=ROOT/'data/D03_policy'
if __name__=='__main__':
    verify()
    owned(P).mkdir()
    for uri in (ROOT/'config/D03_policy.txt').read_text().splitlines():
        try:
            s=fetch(uri)
            if 'open_type_01.png' not in s:continue
            head,body=s.split('<div class="view_cont">',1)
            body=body.split('<!-- S: file Down')[0].split('<!-- S: kogl')[0]
            lines=[clean(x) for x in re.findall(r'<p(?: [^>]*)?>(.*?)</p>',body,re.S) if len(clean(x))>30]
            date=re.search(r'article:published_time" content="([^"]+)',head)[1]
            text='\n'.join(lines)
            if len(text)<200:continue
            meta=dict(credit='대한민국 정책브리핑',uri=uri,published=date,retrieved=dt.datetime.now().astimezone().isoformat(),text=text,body_hash=sha(text.encode()),rights='공공누리 제1유형 텍스트')
            owned(P/(uri.split('=')[-1]+'.json')).write_text(json.dumps(meta,ensure_ascii=False),'utf8')
        except Exception as e:print(type(e).__name__)
    print(len(list(P.glob('*.json'))))
