"""Create a formula-first PUCT explanation in the supplied slide palette.
Run: python mcts/slideshow/make_mcts_puct.py
Outputs a vector SVG and a 3840 x 1632 PNG; no model inference is needed.
"""
import argparse
from html import escape
import json
from pathlib import Path
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-png", action="store_true")
    args = parser.parse_args()
    ink, orange, mint = "#222222", "#FF9800", "#A1E8D9"
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="3840" height="1632" viewBox="0 0 2000 850" font-family="Open Sans,Arial,sans-serif">', '<rect width="2000" height="850" fill="white"/>']
    def text(x,y,s,size=25,anchor="start",color=ink,weight="normal"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}" font-weight="{weight}">{escape(str(s))}</text>')
    text(1000,58,"PUCT balances estimated value and exploration",35,"middle",weight="600")
    text(100,234,"PUCT(a) =",65,weight="600")
    text(710,234,"V(a)",79,"middle",weight="600")
    text(970,234,"+",72,"middle")
    text(1460,185,"c(Nₚ) · P(a) · √Nₚ",58,"middle",weight="600")
    parts.append(f'<path d="M1120 214H1810" stroke="{ink}" stroke-width="3"/>')
    text(1460,281,"Nₐ + 1",58,"middle",weight="600")
    text(710,338,"Exploitation",29,"middle",weight="600")
    text(1460,338,"Exploration bonus",29,"middle",weight="600")
    # Three concise explanations: value, parent visits, candidate visits.
    for left,right,color in ((90,670,orange),(710,1290,mint),(1330,1910,mint)):
        parts.append(f'<path d="M{left} 405H{right}" stroke="{color}" stroke-width="9"/>')
    text(380,464,"Exploitation: V(a)",33,"middle",weight="600")
    text(380,523,"Better for us → V ↑",31,"middle",weight="600")
    text(380,574,"Worse for us → V ↓",31,"middle",weight="600")
    text(380,625,"Q is the opponent’s value",24,"middle")
    text(380,667,"Q ↓ → V ↑     Q ↑ → V ↓",27,"middle")
    text(1000,464,"Parent visits: Nₚ",33,"middle",weight="600")
    text(1000,523,"Nₚ ↑ → bonus ↑",35,"middle",weight="600")
    text(1000,574,"Any child searched → Nₚ + 1",25,"middle")
    text(1000,625,"More reason to try alternatives",24,"middle")
    text(1000,667,"Uses the immediate parent",24,"middle")
    text(1620,464,"Move visits: Nₐ",33,"middle",weight="600")
    text(1620,523,"Nₐ ↑ → bonus ↓",35,"middle",weight="600")
    text(1620,574,"This child searched → Nₐ + 1",25,"middle")
    text(1620,625,"Less reason to repeat this move",24,"middle")
    text(1620,667,"P(a) stays fixed during search",24,"middle")
    parts.append('<path d="M90 709H1910" stroke="#DDDDDD" stroke-width="2"/>')
    text(1000,751,"V(a) = (1 − Q(a))/2; unvisited V = 0.5.   P(a) = policy prior.   c(Nₚ) = ln((Nₚ + 19653)/19652) + 1.25",22,"middle")
    text(1000,796,"Initially: Nₚ = 1, Nₐ = 0.   Visit effects hold other inputs fixed; total PUCT depends on both terms.",23,"middle")
    parts.append('</svg>')
    svg=HERE / "mcts_puct.svg"
    svg.write_text("".join(parts),encoding="utf-8")
    (HERE / "mcts_puct_data.json").write_text(json.dumps({
        "figure": "effect of parent and child visit counts on PUCT", "effects": {"Np": "holding other inputs fixed, increasing parent visits raises the exploration bonus", "Na": "holding other inputs fixed, increasing child visits reduces the exploration bonus", "scope": "Np always refers to the immediate parent", "exploitation": "Child Q is the opponent value: Q decreases raise V; Q increases lower V"}, "initial_values": {"Np": 1, "Na": 0, "Q": 0, "V": 0.5, "c": 1.2501017651713477}, "simplified_formula": "PUCT(a) approximately 0.5 + 1.25 * P(a)", "source": "train.py: search_score",
        "formula": "PUCT(a) = V(a) + c(Np) * P(a) * sqrt(Np) / (Na+1)",
        "V": "(1-Q(a))/2 for visited children; 0.5 for unvisited children",
        "c": "ln((Np+19653)/19652)+1.25",
        "layout": "format.pptx slide 1: full-width figure below title"
    }, indent=2),encoding="utf-8")
    if not args.skip_png:
        png = HERE / "mcts_puct.png"
        png.unlink(missing_ok=True)
        edge=Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')
        with tempfile.TemporaryDirectory(prefix="mcts-figure-", ignore_cleanup_errors=True) as profile:
            subprocess.run([str(edge),'--headless','--disable-gpu','--no-first-run','--hide-scrollbars',f'--user-data-dir={profile}','--window-size=3840,1632','--force-device-scale-factor=1',f'--screenshot={HERE / "mcts_puct.png"}',svg.as_uri()],check=True,timeout=60)
            for _ in range(100):
                if png.exists() and png.stat().st_size > 0:
                    break
                time.sleep(.1)
            else:
                raise RuntimeError("Edge did not create the PNG")
    print(svg)

if __name__ == "__main__":
    main()
