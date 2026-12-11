"""Replay and render the real move-1 MuZero search, including every tree node.
Run with the project environment: python mcts/slideshow/make_move1_animation.py
Writes the complete trace, GIF, heat map, and zoomable complete-tree SVG.
"""
import json
import math
from pathlib import Path
import random
import sys
from html import escape
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
import torch
from PIL import Image, ImageDraw, ImageFont
from evaluate import load_checkpoint
from mcts.mcts_selfplay import resolve_checkpoint
from muzero.game import load_go_game
from train import search
from make_mcts_purpose import extract


def main():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    checkpoint=resolve_checkpoint()
    networks,metadata=load_checkpoint(checkpoint,device)
    state=load_go_game(metadata['training_komi']).new_initial_state()
    nodes=[]; ids={}; frames=[]
    def register(node,parent=-1,action=-1,birth=0):
        if id(node) not in ids:
            ids[id(node)]=len(nodes)
            nodes.append(dict(parent=parent,action=action,birth=birth,depth=0 if parent<0 else nodes[parent]['depth']+1))
        index=ids[id(node)]
        for a,c in node.children.items():
            register(c,index,a,birth)
        return index
    def capture(iteration,root,path):
        register(root,birth=iteration)
        position=state.clone(); invalid=False
        selected=[ids[id(n)] for n in path]
        for n in selected[1:]:
            a=nodes[n]['action']
            if position.is_terminal() or a not in position.legal_actions():
                invalid=True;break
            position.apply_action(a)
        cells=list(position.observation_tensor(0))
        frames.append(dict(iteration=iteration,path=selected,black=[a for a in range(81) if cells[a]],white=[a for a in range(81) if cells[81+a]],invalid=invalid))
    def initialized(i,root,value,priors):capture(0,root,[root])
    def iteration(i,number,root,path,value):capture(number,root,path)
    action,policy=search(networks,[state],256,device,random.Random(0),explore=True,on_initialization=initialized,on_iteration=iteration)
    saved,_=extract(HERE.parent/'mcts_selfplay.svg')
    assert all(round(float(policy[a])*256)==round(saved[2].get(a,0)*256) for a in range(82)), 'Replayed policy differs from saved self-play; refusing to substitute another game'
    trace=dict(checkpoint=str(checkpoint),seed=0,device=device,simulations=256,nodes=nodes,frames=frames,policy=policy.tolist(),action=action)
    (HERE/'move1_search_trace.json').write_text(json.dumps(trace),encoding='utf-8')
    print(f'Reproduced saved move 1 exactly: {len(nodes)} nodes; selected action {action}',flush=True)
    render(trace)


def render(trace):
    nodes=trace['nodes'];frames=trace['frames'];policy=trace['policy']
    # Stable full-tree layout. Every allocated node, including unvisited nodes,
    # has its own edge and point. SVG preserves detail for zooming.
    children=[[] for _ in nodes]
    for i,n in enumerate(nodes):
        if n['parent']>=0:children[n['parent']].append(i)
    leaf=0;xs=[0.]*len(nodes)
    def layout(i):
        nonlocal leaf
        if children[i]:
            for j in children[i]:layout(j)
            xs[i]=(xs[children[i][0]]+xs[children[i][-1]])/2
        else:xs[i]=leaf;leaf+=1
    layout(0)
    depth=max(n['depth'] for n in nodes)
    W,H=2560,1440
    coords=[(650+x/max(1,leaf-1)*1840,210+n['depth']/max(1,depth)*1080) for x,n in zip(xs,nodes)]
    def font(size,bold=False):
        return ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf' if bold else 'C:/Windows/Fonts/arial.ttf',size)
    def label(a):return 'pass' if a==81 else 'ABCDEFGHJ'[a%9]+str(a//9+1)
    def board(draw,frame):
        draw.rounded_rectangle((45,235,565,755),radius=12,fill='#E7C995')
        for i in range(9):
            v=85+i*55
            draw.line((85,275+i*55,525,275+i*55),fill='#846B45',width=2)
            draw.line((v,275,v,715),fill='#846B45',width=2)
            draw.text((v-8,246),'ABCDEFGHJ'[i],font=font(18),fill='#222222')
            draw.text((57,265+i*55),str(9-i),font=font(18),fill='#222222')
        for color,stones in [('#17212E',frame['black']),('white',frame['white'])]:
            for a in stones:
                x=85+a%9*55;y=715-a//9*55
                draw.ellipse((x-22,y-22,x+22,y+22),fill=color,outline='#344054',width=2)
        if frame['path'][1:] and not frame['invalid']:
            a=nodes[frame['path'][-1]]['action']
            if a<81:
                x=85+a%9*55;y=715-a//9*55
                draw.ellipse((x-10,y-10,x+10,y+10),outline='#FF9800',width=4)
    images=[];visited=set()
    for f in frames:
        im=Image.new('RGB',(W,H),'white');d=ImageDraw.Draw(im)
        d.text((55,45),f"Move 1  |  MCTS iteration {f['iteration']} / 256",font=font(48,True),fill='#222222')
        d.text((55,127),'Selected search position',font=font(28),fill='#222222')
        d.text((670,127),'Complete MCTS tree',font=font(28),fill='#222222')
        selected=set(f['path']);visited.update(selected)
        for i,n in enumerate(nodes):
            if n['birth']>f['iteration']:continue
            if n['parent']>=0:
                d.line((*coords[n['parent']],*coords[i]),fill='#E0E4E8',width=1)
        for i,n in enumerate(nodes):
            if n['birth']>f['iteration']:continue
            x,y=coords[i]
            r=4 if i in visited else 1
            d.ellipse((x-r,y-r,x+r,y+r),fill='#007D79' if i in visited else '#BCC4CC')
        for i in f['path'][1:]:d.line((*coords[nodes[i]['parent']],*coords[i]),fill='#FF9800',width=5)
        for i in selected:
            x,y=coords[i];d.ellipse((x-7,y-7,x+7,y+7),fill='#FF9800')
        board(d,f)
        path=' → '.join(('B ' if k%2==0 else 'W ')+label(nodes[i]['action']) for k,i in enumerate(f['path'][1:]))
        d.text((55,810),'Selected path',font=font(30,True),fill='#222222')
        # Wrap long search paths without clipping.
        words=path.split(' → ');lines=[];line=''
        for word in words:
            if len(line+word)>27:lines.append(line);line=word
            else:line+=(' → ' if line else '')+word
        if line:lines.append(line)
        for j,line in enumerate(lines):d.text((55,860+j*40),line,font=font(26),fill='#222222')
        if f['invalid']:d.text((55,1170),'Board shows legal prefix only',font=font(24),fill='#A96100')
        d.text((55,1350),'Orange: current path    Teal: previously selected    Gray: unvisited',font=font(27),fill='#444444')
        images.append(im.convert('P',palette=Image.Palette.ADAPTIVE,colors=96))
        if f['iteration']%64==0:print('Rendered iteration',f['iteration'],flush=True)
    images[0].save(HERE/'mcts_move1_search.gif',save_all=True,append_images=images[1:],duration=[700]+[100]*255+[1800],loop=0,optimize=False,disposal=2)
    images[-1].convert('RGB').save(HERE/'mcts_move1_search_final.png')
    # Complete tree SVG at a zoomable resolution; all nodes retain their IDs.
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="12000" height="6500" viewBox="600 100 2000 1300">','<rect x="600" y="100" width="2000" height="1300" fill="white"/>']
    for i,n in enumerate(nodes):
        x,y=coords[i]
        if n['parent']>=0:
            px,py=coords[n['parent']];svg.append(f'<path d="M{px} {py}L{x} {y}" stroke="#D0D5DD" stroke-width=".2"/>')
    for i,n in enumerate(nodes):
        x,y=coords[i];color='#007D79' if i in visited else '#BCC4CC'
        svg.append(f'<circle cx="{x}" cy="{y}" r="{1.8 if i in visited else .15}" fill="{color}"><title>Node {i}: {label(n["action"]) if i else "Root"}; created iteration {n["birth"]}</title></circle>')
    svg.append('</svg>');(HERE/'mcts_move1_complete_tree.svg').write_text(''.join(svg),encoding='utf-8')
    heatmap(policy,label,font,trace['action'])


def heatmap(policy,label,font,selected_action=None):
    from PIL import Image,ImageDraw
    size=1600;im=Image.new('RGB',(size,2600),'white');d=ImageDraw.Draw(im)
    d.text((90,55),'Move 1 · MCTS policy',font=font(64,True),fill='#222222')
    d.text((90,145),'After 256 simulations · probability = visit share',font=font(34),fill='#444444')
    peak=max(policy[:81]);left,top,cell=170,280,135
    for a in range(81):
        p=policy[a];t=math.log1p(255*p)/math.log1p(255*peak)
        low=(246,250,249);high=(0,125,121)
        color=tuple(round(lo+(hi-lo)*t) for lo,hi in zip(low,high))
        x=left+a%9*cell;y=top+(8-a//9)*cell
        d.rectangle((x,y,x+cell,y+cell),fill=color,outline='white',width=3)
        d.text((x+cell/2,y+cell/2),f'{p:.1%}' if p else '0',anchor='mm',font=font(27,p==peak),fill='white' if t>.5 else '#333333')
    for i in range(9):
        d.text((left+i*cell+cell/2,top-38),'ABCDEFGHJ'[i],anchor='mm',font=font(30),fill='#222222')
        d.text((left-38,top+i*cell+cell/2),str(9-i),anchor='mm',font=font(30),fill='#222222')
    d.text((90,1540),f'Pass: {policy[81]:.2%}   |   Darker = higher probability (log color scale)',font=font(29),fill='#333333')
    if selected_action is None:
        selected_action=json.loads((HERE/'move1_search_trace.json').read_text())['action']
    # Apply the actual sampled action, not the final simulation's imagined path.
    actual=load_go_game().new_initial_state()
    actual.apply_action(selected_action)
    cells=list(actual.observation_tensor(0))
    d.line((90,1620,1510,1620),fill='#DDDDDD',width=2)
    d.text((800,1690),'Real game: Black '+label(selected_action),anchor='mm',font=font(46,True),fill='#222222')
    d.rounded_rectangle((405,1770,1195,2560),radius=14,fill='#E7C995')
    start_x,start_y,spacing=460,1825,85
    for i in range(9):
        x=start_x+i*spacing;y=start_y+i*spacing
        d.line((start_x,y,start_x+8*spacing,y),fill='#846B45',width=2)
        d.line((x,start_y,x,start_y+8*spacing),fill='#846B45',width=2)
        d.text((x,start_y-30),'ABCDEFGHJ'[i],anchor='mm',font=font(25),fill='#222222')
        d.text((start_x-30,y),str(9-i),anchor='mm',font=font(25),fill='#222222')
    for a in range(81):
        if cells[a] or cells[81+a]:
            x=start_x+a%9*spacing;y=start_y+(8-a//9)*spacing
            d.ellipse((x-33,y-33,x+33,y+33),fill='#17212E' if cells[a] else 'white',outline='#344054',width=2)
            if a==selected_action:
                d.ellipse((x-13,y-13,x+13,y+13),outline='#FF9800',width=5)
    im.save(HERE/'mcts_move1_policy_heatmap.png')

if __name__=='__main__':main()
