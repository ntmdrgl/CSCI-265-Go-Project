"""Explain the real first MCTS iteration saved in ../mcts_selfplay.svg.
Values are taken from the SVG's displayed network statistics (rounded).
Run: python mcts/slideshow/make_mcts_iteration1.py
"""
import argparse
from html import escape
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from make_mcts_purpose import extract
HERE=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skip-png',action='store_true')
    args=parser.parse_args()
    source=HERE.parent/'mcts_selfplay.svg'
    policies,provenance=extract(source)
    root=ET.parse(source).getroot()
    panels={}
    for g in root:
        texts=[n.text or '' for n in g if n.tag.endswith('text')]
        if 'Move 1 / Initialization' in texts: panels['init']=g
        if 'Move 1 / Iteration 1' in texts: panels['iter']=g
    def value_at(panel,x,prefix):
        return float(next(n.text[len(prefix):] for n in panel if n.tag.endswith('text') and n.attrib.get('x')==x and (n.text or '').startswith(prefix)))
    initial=value_at(panels['init'],'250.0','W ')
    leaf=value_at(panels['iter'],'50.0','W ')
    selected=max(policies[1],key=policies[1].get)
    label=lambda a: 'Pass' if a==81 else 'ABCDEFGHJ'[a%9]+str(a//9+1)
    selected_label=next(n.text for n in panels['iter'] if n.tag.endswith('text') and n.attrib.get('x')=='35' and n.attrib.get('y')=='372').split()[-1].upper()
    assert label(selected)==selected_label
    def score(a,after):
        visits=int(after and a==selected)
        q=leaf if visits else 0
        np=2 if after else 1
        return ((1-q)/2 if visits else .5)+(math.log((np+19653)/19652)+1.25)*math.sqrt(np)*policies[1][a]/(visits+1)
    orange,mint,ink='#FF9800','#A1E8D9','#222222'
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="3840" height="1632" viewBox="0 0 2000 850" font-family="Open Sans,Arial,sans-serif">','<rect width="2000" height="850" fill="white"/>']
    def text(x,y,s,size=24,anchor='start',weight='normal',color=ink):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{color}">{escape(str(s))}</text>')
    def line(x,y,x2,y2,color=ink,width=3):
        parts.append(f'<path d="M{x} {y}L{x2} {y2}" stroke="{color}" stroke-width="{width}" fill="none"/>')
    actions=sorted(policies[1],key=policies[1].get,reverse=True)[:3]
    move_label=lambda a: 'B '+label(a).lower()
    text(1000,49,'Iteration 1: tree backup → updated PUCT',35,'middle','600')
    text(1000,106,'PUCT(a) = V(a) + U(a) = V(a) + c(Nₚ) × P(a) × √Nₚ / (Nₐ + 1)',29,'middle','600')
    # Small board, selected search position.
    text(180,221,move_label(selected),27,'middle','600')
    parts.append('<rect x="30" y="250" width="300" height="300" rx="6" fill="#E7C995"/>')
    for i in range(9):
        v=60+i*30
        line(60,280+i*30,300,280+i*30,'#846B45',1)
        line(v,280,v,520,'#846B45',1)
        text(v,271,'ABCDEFGHJ'[i],13,'middle')
        text(46,285+i*30,9-i,13,'middle')
    cx=60+(selected%9)*30;cy=520-(selected//9)*30
    parts.append(f'<circle cx="{cx}" cy="{cy}" r="13" fill="{ink}"/><circle cx="{cx}" cy="{cy}" r="6" fill="none" stroke="{orange}" stroke-width="3"/>')
    text(180,588,'Search position',21,'middle')
    text(180,624,f'White value: {leaf:+.3f}',22,'middle','600')
    # Match the self-play tree: visited circles and grouped unvisited squares.
    unvisited_scores=[score(a,True) for a in policies[1] if a!=selected]
    root_range=f'{min(unvisited_scores):.3f}–{max(unvisited_scores):.3f}'
    reply_range=next(n.text for n in panels['iter'] if n.tag.endswith('text') and n.attrib.get('x')=='50.0' and '..' in (n.text or '')).replace('..','–')
    parts.append('<g transform="translate(300,0)">')
    teal='#007D79'
    line(755,310,610,417,teal,5)
    line(755,310,960,417,'#C5CBD3',2)
    parts.append(f'<circle cx="755" cy="255" r="92" fill="white" stroke="{teal}" stroke-width="4"/>')
    text(755,151,'Root / Black',25,'middle','600')
    text(755,241,'N  1 → 2',25,'middle')
    text(755,287,f'Q  {initial:+.3f} → {(initial-leaf)/2:+.3f}',19,'middle')
    parts.append(f'<circle cx="610" cy="495" r="96" fill="white" stroke="{orange}" stroke-width="4"/>')
    text(610,386,move_label(selected),28,'middle','600')
    text(610,480,'N  0 → 1',25,'middle')
    text(610,526,f'Q  0 → {leaf:+.3f}',23,'middle')
    parts.append('<rect x="860" y="415" width="200" height="180" fill="white" stroke="#98A2B3" stroke-width="3" stroke-dasharray="5 5"/>')
    text(960,392,'81 unvisited moves',22,'middle')
    text(960,450,'+81',28,'middle','600')
    text(960,489,'N  0 → 0',22,'middle')
    text(960,526,'Q  0 → 0',22,'middle')
    text(960,568,'PUCT '+root_range,19,'middle')
    text(460,330,f'Backup: +{-leaf:.3f}',23,'middle',color='#A96100')
    line(610,593,610,644,orange,3)
    parts.append(f'<rect x="510" y="644" width="200" height="140" fill="white" stroke="{orange}" stroke-width="3" stroke-dasharray="5 5"/>')
    text(610,632,'New replies',21,'middle')
    text(610,675,'+82',27,'middle','600')
    text(610,711,'N  0',22,'middle')
    text(610,743,'Q  0',22,'middle')
    text(610,774,'PUCT '+reply_range,18,'middle')
    parts.append('</g>')
    text(1630,461,'Before → After',25,'middle','600')
    text(1630,510,'N = visits',24,'middle')
    text(1630,555,'Q = average value',24,'middle')
    line(50,796,1950,796,'#DDDDDD',2)
    text(1000,831,'Orange = new node / replies   •   Teal = selected path   •   Dashed squares = grouped unvisited moves',21,'middle')
    parts.append('</svg>')
    svg=HERE/'mcts_iteration1.svg';svg.write_text(''.join(parts),encoding='utf-8')
    (HERE/'mcts_iteration1_data.json').write_text(json.dumps({'source':str(source),'provenance':provenance,'selected':selected_label,'initial_root_value':initial,'leaf_value':leaf,'root_after':{'N':2,'W':initial-leaf,'Q':(initial-leaf)/2},'puct':{label(a):{'before':score(a,False),'after':score(a,True)} for a in actions},'square_puct_ranges':{'root_unvisited':root_range,'new_replies':reply_range},'precision':'Network values and reply PUCT range extracted from rounded SVG statistics'},indent=2),encoding='utf-8')
    if not args.skip_png:
        png = HERE / "mcts_iteration1.png"
        png.unlink(missing_ok=True)
        edge=Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')
        with tempfile.TemporaryDirectory(prefix="mcts-figure-", ignore_cleanup_errors=True) as profile:
            subprocess.run([str(edge),'--headless','--disable-gpu','--no-first-run','--hide-scrollbars',f'--user-data-dir={profile}','--window-size=3840,1632','--force-device-scale-factor=1',f'--screenshot={HERE / "mcts_iteration1.png"}',svg.as_uri()],check=True,timeout=60)
            for _ in range(100):
                if png.exists() and png.stat().st_size > 0:
                    break
                time.sleep(.1)
            else:
                raise RuntimeError("Edge did not create the PNG")
    print(svg)

if __name__=='__main__':
    main()
