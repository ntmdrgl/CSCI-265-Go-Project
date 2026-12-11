"""Render mcts_play.gif from the saved real self-play trace.
Run: python mcts/slideshow/make_mcts_play.py --render-only
The trace preserves all 74 actual checkpoint-selected moves and estimates.
"""
import argparse
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
HERE=Path(__file__).resolve().parent


def render(trace):
    def font(size,bold=False):
        return ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf' if bold else 'C:/Windows/Fonts/arial.ttf',size)
    images=[]
    for index,move in enumerate(trace['moves']):
        image=Image.new('RGB',(1920,1080),'white');d=ImageDraw.Draw(image)
        d.text((55,38),'MuZero self-play',font=font(46,True),fill='#222222')
        d.text((55,103),f"Move {index+1}: {move['label']}  |  256 simulations",font=font(30),fill='#444444')
        d.rounded_rectangle((45,190,815,960),radius=12,fill='#E7C995')
        x0,y0,step=100,245,82
        for j in range(9):
            x=x0+j*step;y=y0+j*step
            d.line((x0,y,x0+8*step,y),fill='#846B45',width=2)
            d.line((x,y0,x,y0+8*step),fill='#846B45',width=2)
            d.text((x,y0-45),'ABCDEFGHJ'[j],anchor='mm',font=font(22),fill='#222222')
            d.text((x0-45,y),str(9-j),anchor='mm',font=font(22),fill='#222222')
        for color,stones in [('#17212E',move['black']),('white',move['white'])]:
            for a in stones:
                x=x0+a%9*step;y=y0+(8-a//9)*step
                d.ellipse((x-32,y-32,x+32,y+32),fill=color,outline='#344054',width=2)
        a=move['action']
        if a<81:
            x=x0+a%9*step;y=y0+(8-a//9)*step
            d.ellipse((x-13,y-13,x+13,y+13),outline='#FF9800',width=5)
        d.text((945,200),'Estimated outcome',font=font(40,True),fill='#222222')
        d.text((945,256),'Values before the move shown',font=font(26),fill='#555555')
        y=510;left,right=990,1810
        d.text((left,y-100),'White',font=font(34,True),fill='#222222')
        d.text((right,y-100),'Black',anchor='ra',font=font(34,True),fill='#222222')
        for x in range(left,right+1):
            shade=round(245-215*(x-left)/(right-left))
            d.line((x,y-19,x,y+19),fill=(shade,shade,shade))
        d.rounded_rectangle((left,y-19,right,y+19),radius=4,outline='#777777',width=2)
        for val,lab in [(-1,'−1'),(0,'0'),(1,'+1')]:
            x=left+(val+1)/2*(right-left)
            d.line((x,y-27,x,y+27),fill='#777777',width=2)
            d.text((x,y+68),lab,anchor='mm',font=font(26),fill='#444444')
        for key,color,offset in [('prediction_black','#FF9800',-40),('root_black','#007D79',40)]:
            x=left+(move[key]+1)/2*(right-left)
            d.line((x,y+offset,x,y),fill=color,width=5)
            d.ellipse((x-13,y+offset-13,x+13,y+offset+13),fill=color)
        d.text((980,655),f"Network {move['prediction_black']:+.3f}",font=font(32,True),fill='#C77700')
        d.text((1430,655),f"MCTS {move['root_black']:+.3f}",font=font(32,True),fill='#007D79')
        d.text((1400,758),'← favors White       neutral       favors Black →',anchor='mm',font=font(25),fill='#444444')
        d.text((945,925),'Both markers use the same Black-perspective scale.',font=font(25),fill='#444444')
        d.text((945,979),'Model estimates, not calibrated win probabilities',font=font(24),fill='#555555')
        if trace['terminal'] and index==len(trace['moves'])-1:
            returns=trace['returns'];winner='Black wins' if returns[0]>0 else 'White wins' if returns[0]<0 else 'Draw'
            d.text((55,1005),'Game over: '+winner,font=font(31,True),fill='#222222')
        images.append(image.convert('P',palette=Image.Palette.ADAPTIVE,colors=112))
    images[0].save(HERE/'mcts_play.gif',save_all=True,append_images=images[1:],duration=[450]*(len(images)-1)+[2200],loop=0,optimize=False,disposal=2)
    images[-1].convert('RGB').save(HERE/'mcts_play_final.png')
    print('Rendered',len(images),'moves with one combined White-to-Black bar')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render-only',action='store_true')
    parser.parse_args()
    render(json.loads((HERE/'mcts_play_trace.json').read_text(encoding='utf-8')))

if __name__=='__main__':main()
