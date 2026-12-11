"""Create a portrait companion image to place beside mcts_play.gif."""
from html import escape
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
HERE=Path(__file__).resolve().parent

def main():
    width,height=800,1440
    image=Image.new('RGB',(width,height),'white')
    draw=ImageDraw.Draw(image)
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="Arial,sans-serif">',f'<rect width="{width}" height="{height}" fill="white"/>']
    def text(y,value,size=41,bold=False,color='#222222'):
        font=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf' if bold else 'C:/Windows/Fonts/arial.ttf',size)
        draw.text((65,y),value,font=font,fill=color,anchor='ls')
        svg.append(f'<text x="65" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}">{escape(value)}</text>')
    def rule(y,color):
        draw.line((65,y,735,y),fill=color,width=9)
        svg.append(f'<path d="M65 {y}H735" stroke="{color}" stroke-width="9"/>')
    text(145,'Reading the',56,True)
    text(215,'value bars',56,True)
    rule(345,'#007D79')
    text(425,'MCTS outcome',46,True,'#007D79')
    text(485,'value',46,True,'#007D79')
    text(580,'The root node’s')
    text(637,'expected outcome')
    text(694,'at each move,')
    text(751,'after search.')
    rule(900,'#FF9800')
    text(980,'Network value',46,True,'#C77700')
    text(1080,'The prediction')
    text(1137,'network’s estimate')
    text(1194,'before search.')
    image.save(HERE/'mcts_play_legend.png')
    svg.append('</svg>')
    (HERE/'mcts_play_legend.svg').write_text(''.join(svg),encoding='utf-8')

if __name__=='__main__':main()
