"""Plot the same policies on the continuous path and on rolling nine-session windows."""
from actions import paths,confirm,load
from ownership import ROOT,owned
from collect import read

def render(name):
    src,_=paths(name)
    confirm(load(src/'checksums.json'))
    rows=read(src/'full_equity.csv')
    result=load(src/'full.json')['results']
    items=[('staged5','국면 AI · 5개','#b23148'),('Q','업종 주도주','#234e8b'),
           ('direct5','직접 선택 · 5개','#14776e'),('A08b','기존 AI','#766b60')]
    a=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1110 441" role="img">',
       '<title>누적 순수익률 경로와 9일 수익률 중앙값 비교</title>',
       '<rect width="1110" height="441" fill="#f6f8fb" rx="12"/>',
       '<g font-family="Malgun Gothic, Apple SD Gothic Neo, sans-serif">']
    def text(x,y,s,sz=15,c='#2c4058',w=500,anchor='start'):
        a.append(f'<text x="{x}" y="{y}" font-size="{sz}" fill="{c}" font-weight="{w}" text-anchor="{anchor}">{s}</text>')
    def line(x,y,u,v,c='#d8e0ea',w=1):
        a.append(f'<path d="M{x},{y}L{u},{v}" stroke="{c}" stroke-width="{w}"/>')
    text(29,41,'누적 순수익률',22,w=700)
    text(626,41,'2026.04.01 – 12.17',14,anchor='end')
    text(689,41,'누적 수익과 9거래일 성과',21,w=700)
    text(690,91,'정책',14)
    text(917,91,'누적',14,anchor='end')
    text(1076,91,'9일 중앙값',14,anchor='end')
    for y in range(-5,21,5):
        line(66,297-11*y,627,297-11*y,'#97a7ba' if not y else '#d8e0ea')
        text(54,302-11*y,str(y)+'%',13,anchor='end')
    line(657,68,657,366)
    for j,(k,label,c) in enumerate(items):
        y=135+59*j
        line(690,y-29,1076,y-29)
        line(690,y-5,710,y-5,c,4)
        text(720,y,label,15,c,700)
        r=result[k]
        text(917,y,f"{r['account']['net']:+.2f}%",16,c,700,'end')
        text(1076,y,f"{r['9']['median']:+.2f}%",16,c,700,'end')
    for k,label,c in reversed(items):
        data=[r for r in rows if r['policy']==k]
        values=[0.]+[float(r['equity'])/1e5-100 for r in data]
        pts=' '.join(f'{66+561*i/(len(values)-1):.1f},{297-11*v:.2f}' for i,v in enumerate(values))
        width=3.2 if k=='staged5' else 2
        a.append(f'<polyline points="{pts}" stroke="{c}" stroke-width="{width}" fill="none" stroke-linejoin="round"/>')
    for i,r in enumerate(data):
        if i==0 or data[i-1]['day'][4:6]!=r['day'][4:6]:
            text(round(66+561*(i+1)/len(data)),376,str(int(r['day'][4:6]))+'월',13,anchor='middle')
    text(30,419,'왼쪽은 177거래일 연속 계좌의 일별 평가액 기준입니다. 오른쪽의 9일 중앙값은 시작일마다 원금을 초기화한 169개 구간에서 계산했습니다.',14)
    a.append('</g></svg>')
    return '\n'.join(a)

if __name__=='__main__':
    svg=render('A09')
    p=owned(ROOT/'docs/A09.svg')
    if not p.exists():
        with p.open('x',encoding='utf8') as f:f.write(svg)
    elif p.read_text(encoding='utf8')!=svg:raise FileExistsError(p)
