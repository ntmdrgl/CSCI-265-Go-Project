"""Build the Dirichlet-noise figure from real saved mcts_selfplay policies.
Run: python mcts/slideshow/make_mcts_noise.py
Uses move 1 of ../mcts_selfplay.svg; preserves all 82 action probabilities.
No neural inference is rerun. PNG export uses installed Microsoft Edge.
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

HERE = Path(__file__).resolve().parent


def extract(source):
    root = ET.parse(source).getroot()
    texts = " ".join(root.itertext())
    if "Move 1 / Initialization" not in texts:
        raise ValueError("Source must include move 1")
    for group in root.iter():
        if any(c.tag.endswith("text") and (c.text or "").startswith("Prediction network policy") for c in group):
            chunks = []
            for child in group:
                if child.tag.endswith("text") and (child.text or "").startswith(("Prediction network policy", "Policy after root noise", "After MCTS")):
                    chunks.append({})
                if "data-probability" in child.attrib:
                    chunks[-1][int(child.attrib["data-action"])] = float(child.attrib["data-probability"])
            if len(chunks) != 3:
                raise ValueError("Expected the three real policy histograms")
            return chunks, texts.split("How to read")[0]
    raise ValueError("No policy data found")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE.parent / "mcts_selfplay.svg")
    parser.add_argument("--skip-png", action="store_true")
    args = parser.parse_args()
    policies, provenance = extract(args.source)
    data = {"source": str(args.source.resolve()), "provenance": provenance,
            "move": 1, "network": policies[0], "after_noise": policies[1], "mcts": policies[2], "noise_fraction": 0.25, "dirichlet_alpha": 0.13,
            "layout": "format.pptx slide 1, full-width figure below title",
            "scale": "logarithmic, identical axes; zero probabilities have no bar; all 82 actions including pass"}
    (HERE / "mcts_noise_data.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    ink, orange, mint = "#222222", "#FF9800", "#A1E8D9"
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="3840" height="1632" viewBox="0 0 2000 850" font-family="Open Sans,Arial,sans-serif">', '<rect width="2000" height="850" fill="white"/>']
    def text(x,y,s,size=25,anchor="start",color=ink,weight="normal"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}" font-weight="{weight}">{escape(str(s))}</text>')
    maximum=max(max(policies[0].values()),max(policies[1].values()))
    upper=1.0
    positive=[p for policy in (policies[0],policies[1]) for p in policy.values() if p>0]
    lower=10**(math.floor(math.log10(min(positive)))-1)
    def fraction(prob):
        return (math.log10(prob)-math.log10(lower))/(math.log10(upper)-math.log10(lower))
    for x, policy, heading, color in [(100,policies[0],"Prediction network policy",orange),(1270,policies[1],"Policy after Dirichlet noise",mint)]:
        text(x+310,100,heading,34,"middle",weight="600")
        left,top,bottom,w=x,165,570,620
        for exponent in range(round(math.log10(lower)),1):
            prob=10**exponent; y=bottom-(bottom-top)*fraction(prob)
            parts.append(f'<path d="M{left} {y}h{w}" stroke="#E2E2E2" stroke-width="2"/>')
            text(left-14,y+8,f"{prob*100:.4g}%",22,"end")
        for action in range(82):
            prob=policy.get(action,0)
            if prob<=0:
                continue
            bh=(bottom-top)*fraction(prob)
            name="Pass" if action==81 else "ABCDEFGHJ"[action%9]+str(action//9+1)
            parts.append(f'<rect x="{left+action*w/82+1}" y="{bottom-bh}" width="{w/82-1.5}" height="{bh}" fill="{color}" stroke="{ink}" stroke-width="0.25"><title>{name}: {prob:.6%}</title></rect>')
        parts.append(f'<path d="M{left} {top}V{bottom}h{w}" stroke="{ink}" stroke-width="2" fill="none"/>')
        for a,label in [(0,"A1"),(20,"C3"),(40,"E5"),(60,"G7"),(81,"Pass")]:
            text(left+(a+.5)*w/82,610,label,21,"middle")
        text(left+w/2,655,"Legal moves",24,"middle")
        text(left+5,top-20,"Probability (log scale)",22)
    for x1,x2 in [(760,855),(1145,1195)]:
        parts.append(f'<path d="M{x1} 365H{x2-13}" stroke="{ink}" stroke-width="5"/><path d="M{x2-20} 353L{x2} 365L{x2-20} 377" fill="none" stroke="{ink}" stroke-width="5"/>')
    parts.append(f'<rect x="865" y="290" width="270" height="150" rx="8" fill="{orange}"/>')
    text(1000,351,"Dirichlet",34,"middle",weight="600")
    text(1000,398,"noise",34,"middle",weight="600")
    text(1000,493,"25% noise",26,"middle")
    text(1000,531,"α = 0.13",26,"middle")
    text(1000,734,"P′(a) = 0.75 P(a) + 0.25 η(a)",37,"middle",weight="600")
    text(1000,791,"η ∼ Dirichlet(0.13, …, 0.13)    •    P = network policy; P′ = root prior used by MCTS",23,"middle")
    parts.append('</svg>')
    svg=HERE / "mcts_noise.svg"
    svg.write_text("".join(parts),encoding="utf-8")
    if not args.skip_png:
        png = HERE / "mcts_noise.png"
        png.unlink(missing_ok=True)
        edge=Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')
        with tempfile.TemporaryDirectory(prefix="mcts-figure-", ignore_cleanup_errors=True) as profile:
            subprocess.run([str(edge),'--headless','--disable-gpu','--no-first-run','--hide-scrollbars',f'--user-data-dir={profile}','--window-size=3840,1632','--force-device-scale-factor=1',f'--screenshot={HERE / "mcts_noise.png"}',svg.as_uri()],check=True,timeout=60)
            for _ in range(100):
                if png.exists() and png.stat().st_size > 0:
                    break
                time.sleep(.1)
            else:
                raise RuntimeError("Edge did not create the PNG")
    print(svg)

if __name__ == "__main__":
    main()
