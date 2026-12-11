"""Explain action selection using real move-1 search visits after 256 simulations.
Run: python mcts/slideshow/make_mcst_action.py
"""
import argparse
from html import escape
import json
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
    played=next(g for g in root if any(n.tag.endswith('text') and n.text=='Move 1: played' for n in g))
    caption=next(n.text for n in played if n.tag.endswith('text') and (n.text or '').startswith('Selected:'))
    assert '256 iterations' in caption
    chosen=caption.split('|')[0].removeprefix('Selected:').strip()
    name=lambda a: 'B pass' if a==81 else 'B '+'abcdefghj'[a%9]+str(a//9+1)
    chosen_action=next(a for a in policies[2] if name(a).lower()==chosen.lower())
    ranked=sorted(policies[2],key=policies[2].get,reverse=True)
    counts={a:round(p*256) for a,p in policies[2].items()}
    assert sum(counts.values())==256
    orange,mint,ink='#FF9800','#A1E8D9','#222222'
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="3840" height="1632" viewBox="0 0 2000 850" font-family="Open Sans,Arial,sans-serif">','<rect width="2000" height="850" fill="white"/>']
    def text(x,y,s,size=25,anchor='start',weight='normal'):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{ink}">{escape(str(s))}</text>')
    text(1000,65,'More visits → higher chance of being played',38,'middle','600')
    text(1000,119,'Move 1 · after 256 simulations · temperature 1',26,'middle')
    left,top,bottom,width=100,220,590,1100
    text(left,190,'Chance of selecting the action',25)
    for tick in (0,.1,.2,.3,.4):
        y=bottom-tick/.4*(bottom-top)
        parts.append(f'<path d="M{left} {y}h{width}" stroke="#DDDDDD" stroke-width="2"/>')
        text(left-15,y+8,f'{tick:.0%}',22,'end')
    for action in range(82):
        probability=counts.get(action,0)/256
        height=probability/.4*(bottom-top)
        x=left+action*width/82
        color=orange if action==chosen_action else mint
        parts.append(f'<rect x="{x+1}" y="{bottom-height}" width="{width/82-2}" height="{height}" fill="{color}" stroke="#555555" stroke-width="0.4"><title>{escape(name(action))}: {counts.get(action,0)} visits, {probability:.2%}</title></rect>')
        if action in (0,chosen_action,ranked[0],ranked[1],81):
            text(x+width/164,628,name(action),20,'middle','600' if action==chosen_action else 'normal')
        if action in (chosen_action,ranked[0],ranked[1]):
            text(x+width/164,bottom-height-16,f'{probability:.2%}',21,'middle','600')
    parts.append(f'<path d="M{left} {top}V{bottom}h{width}" stroke="{ink}" stroke-width="2" fill="none"/>')
    text(650,678,'Actions · bar height comes from each node’s share of visits',24,'middle')
    parts.append(f'<rect x="230" y="711" width="850" height="72" rx="5" fill="{orange}"/>')
    text(655,757,f'Sampled: {name(chosen_action)} · {counts[chosen_action]} visits · {policies[2][chosen_action]:.2%} chance',29,'middle','600')
    text(1600,244,'Moves 1–30: T = 1',33,'middle','600')
    text(1600,299,'Sample by visit probability',28,'middle')
    text(1600,345,'More exploration',25,'middle')
    text(1600,447,'Move 31 onward: T = 0',33,'middle','600')
    text(1600,502,'Pick the most-visited action',28,'middle')
    text(1600,548,'More exploitation',25,'middle')
    text(1600,648,f'With T = 0: choose {name(ranked[0])}',27,'middle','600')
    text(1600,693,f'{counts[ranked[0]]} visits · highest visit count',24,'middle')
    text(1600,758,'Ties are broken randomly',23,'middle')
    parts.append('</svg>')
    svg=HERE/'mcst_action.svg';svg.write_text(''.join(parts),encoding='utf-8')
    (HERE/'mcst_action_data.json').write_text(json.dumps({'source':str(source),'provenance':provenance,'simulations':256,'visits':counts,'sampled_action':name(chosen_action),'zero_temperature_action':name(ranked[0]),'temperature_schedule':'T=1 for moves 1-30; T=0 from move 31'},indent=2),encoding='utf-8')
    if not args.skip_png:
        png = HERE / "mcst_action.png"
        png.unlink(missing_ok=True)
        edge=Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')
        with tempfile.TemporaryDirectory(prefix="mcts-figure-", ignore_cleanup_errors=True) as profile:
            subprocess.run([str(edge),'--headless','--disable-gpu','--no-first-run','--hide-scrollbars',f'--user-data-dir={profile}','--window-size=3840,1632','--force-device-scale-factor=1',f'--screenshot={HERE / "mcst_action.png"}',svg.as_uri()],check=True,timeout=60)
            for _ in range(100):
                if png.exists() and png.stat().st_size > 0:
                    break
                time.sleep(.1)
            else:
                raise RuntimeError("Edge did not create the PNG")
    print(svg)

if __name__=='__main__':
    main()
