from ownership import check
import sqlite3
from src.kiwoom_mock import Outbox,review,order_packet
from src.simulation import simulate,START
from src.risk import size
class Demo:
    days=['S1','S2']
    daily={'000001':{'S1':(10000,10100,500000)}}
    def bar(self,i,c,h):
        return {(0,12):(10000,10100,1000000),(1,11):(10300,10300,1000000)}.get((i,h),(0,0,0))
def main():
    check()
    db=sqlite3.connect(':memory:')
    c='000001'
    facts={'r':.012,'rv':1.2,'breadth':.7,'wins':15,'tail':-.02}
    decision=review([c],lambda code:facts,lambda view:dict(id='c0',action='KEEP',evidence='wins',counter='tail'))
    limit,q=size(START,10000)
    approved=Outbox(db).enqueue('S1',decision,[c],10000,q,limit,START)
    assert approved
    ledger=[]
    r=simulate(Demo(),{0:c},{0:{c:dict(p=10000)}},0,1,log=ledger)
    db.execute('CREATE TABLE fills (side,qty,px,cash)')
    db.executemany('INSERT INTO fills VALUES (:side,:qty,:px,:cash)',ledger)
    print('SYNTHETIC / fake LLM / NO NETWORK',decision)
    print('Preview:',approved,order_packet(c,q))
    print(db.execute('SELECT * FROM fills').fetchall(),r)
if __name__=='__main__':main()
