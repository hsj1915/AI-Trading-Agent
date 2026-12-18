"""Republic of Korea, Korea Policy Briefing, KOGL Type 1 text. Separate from D01."""
from danseo.collect import *
BASE=ROOT/'data/D02_policy'
def articles():
    for key in ['148974851','148976269','148976919']:
        uri='https://www.korea.kr/news/policyNewsView.do?newsId='+key
        s=fetch(uri)
        if 'open_type_01.png' not in s:continue
        head,tail=s.split('<div class="view_cont">',1) if '<div class="view_cont">' in s else s.split('id="viewContPrint"',1)
        body=tail.split('<!-- S: file Down')[0].split('<!-- S: kogl')[0]
        paras=[clean(x) for x in re.findall('<p>(.*?)</p>',body,re.S) if len(clean(x))>35]
        if not paras:continue
        date=re.search(r'article:published_time" content="([^"]+)',head)[1]
        text='\n'.join(paras)
        row=dict(source_uri=uri,source_id=key,provider='대한민국 정책브리핑',rights='공공누리 제1유형 텍스트',published_at=date,
                 retrieved_at=dt.datetime.now().astimezone().isoformat(),received_at=None,quality='retrospective review only',
                 content_hash=sha(text.encode()),version=sha(s.encode()),body=text)
        print(key,date,len(text),text[:32])
        yield row
if __name__=='__main__':
    guard()
    owned(BASE).mkdir()
    for row in articles():
        owned(BASE/(row['source_id']+'.json'),BASE).write_text(json.dumps(row,ensure_ascii=False,indent=2),'utf8')
