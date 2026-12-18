"""Recreate the local README chart from verified, fee-adjusted account values."""
from actions import paths,load,confirm
from collect import read
from ownership import ROOT,owned
import math

def chart():
    p,_=paths("A08b")
    confirm(load(p/'checksums.json'))
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 480" role="img">',
         '<title>A08b · 거래 비용 차감 후 누적 수익률. 각 기간은 같은 원금에서 새로 시작.</title>',
         '<rect width="1120" height="480" rx="14" fill="#f7f9fc"/>',
         '<g font-family="Malgun Gothic, Apple SD Gothic Neo, sans-serif">']
    def label(x,y,s,size=15,color='#354862',anchor='start',w=500):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" text-anchor="{anchor}" font-weight="{w}">{s}</text>')
    def line(x,y,u,v,col,sw=1):
        svg.append(f'<path d="M{x},{y} L{u},{v}" stroke="{col}" stroke-width="{sw}"/>')
    label(34,40,'비용 차감 후 누적 수익률',23,'#132945',w=700)
    colors={'Q_always':'#275ea2','GAP_always':'#94826e','24':'#bd3450','minute':'#008078'}
    names=['주도주 Q','갭 상승 GAP','AI 24개','AI + 분봉']
    for j,col in enumerate(colors.values()):
        x=480+150*j
        line(x,34,x+22,34,col,4)
        label(x+30,39,names[j])
    for tag,x,w,title in [('full',78,539,'전체 177거래일'),('recent',731,294,'최근 34거래일')]:
        data=read(p/(tag+'_equity.csv'))
        series={k:[a for a in data if a['policy']==k] for k in colors}
        vals={k:[0.]+[100*(float(r['nav'])/1e7-1) for r in rows] for k,rows in series.items() if rows}
        allv=sum(vals.values(),[])
        low=5*math.floor(min(allv)/5)
        high=5*math.ceil(max(allv)/5)
        label(x,90,title,18,'#132945',w=700)
        label(x+w,90,'2026년',14,anchor='end')
        def y(v):return round(369-250*(v-low)/(high-low),2)
        for v in range(low,high+1,5):
            line(x,y(v),x+w,y(v),'#9aaabe' if v==0 else '#dae2ec')
            label(x-10,y(v)+5,str(v)+'%',13,anchor='end')
        end=sorted((y(z[-1]),k) for k,z in vals.items())
        last=96
        for ey,k in end:
            z=vals[k]
            yy=max(ey,last+19)
            last=yy
            points=' '.join(f'{x+w*i/(len(z)-1):.2f},{y(v)}' for i,v in enumerate(z))
            svg.append(f'<polyline points="{points}" fill="none" stroke="{colors[k]}" stroke-width="2.7" stroke-linejoin="round"/>')
            line(x+w,ey,x+w+10,yy,colors[k])
            label(x+w+13,yy+5,f'{z[-1]:+.2f}%',14,colors[k],w=700)
        d=series['24']
        for j in (0,len(d)//2,len(d)-1):
            t=d[j]['day']
            label(round(x+w*(j+1)/len(d)),406,t[4:6]+'.'+t[6:],14,anchor='middle')
    label(34,454,'각 구간은 원금 1,000만 원으로 다시 시작합니다. 곡선은 일별 평가액 기준이며 장중 고저를 반영한 낙폭은 표에서 확인할 수 있습니다.',15)
    svg.append('</g></svg>')
    return '\n'.join(svg)

if __name__=='__main__':
    p=owned(ROOT/'docs/A08.svg')
    result=chart()
    if p.exists():
        if p.read_text(encoding='utf8')!=result:raise FileExistsError(p)
    else:
        with p.open('x',encoding='utf8') as f:f.write(result)
