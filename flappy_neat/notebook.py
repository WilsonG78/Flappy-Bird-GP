"""Notebook helpers for measured histories and self-contained game replays."""
import html
import json
from IPython.display import HTML
from .game import episode, Rules


def game_view(genome, seed=100, rules=Rules()):
    result = episode(genome.policy(), seed, rules, record=True)
    frames = result.pop('frames')
    # Keep every simulation step: slider and single-step inspect exact collisions.
    data = json.dumps(dict(frames=frames, gap=rules.gap, width=rules.width, radius=rules.radius))
    page = '''<!doctype html><meta charset="utf-8"><style>
body{margin:0;background:#101b2e;color:#e5efff;font:15px system-ui;padding:16px;border-radius:12px}
canvas{width:100%;background:#e8f3fa;border-radius:8px}button,select{padding:7px;background:#243955;color:white;border:0;border-radius:6px;cursor:pointer}input{width:55%}.bar{display:flex;gap:12px;align-items:center;margin:10px 0}
</style><div class="bar"><b>Flappy Bird / SEED</b><span id="stats"></span></div>
<canvas width="900" height="420"></canvas>
<div class="bar"><button id="play">▶ Odtwórz</button><button id="step">+1 krok</button><input id="seek" type="range" min="0" value="0"><select id="speed"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option></select></div>
<script>
const data=DATA, frames=data.frames, canvas=document.querySelector('canvas'),ctx=canvas.getContext('2d');
const seek=document.querySelector('#seek'), play=document.querySelector('#play');let i=0,playing=false,last=0,credit=0;
seek.max=frames.length-1;
function draw(){const f=frames[i];ctx.clearRect(0,0,900,420);ctx.fillStyle='#238268';
for(const [x,c] of f.pipes){ctx.fillRect(x*900,0,data.width*900,(c-data.gap/2)*420);ctx.fillRect(x*900,(c+data.gap/2)*420,data.width*900,(1-c-data.gap/2)*420)}
ctx.fillStyle=f.dead?'#e35353':'#ffb83d';ctx.beginPath();ctx.ellipse(180,f.y*420,data.radius*900,data.radius*420,0,0,Math.PI*2);ctx.fill();seek.value=i;
document.querySelector('#stats').textContent=`krok ${f.step+1}/${frames.length} • punkty ${f.score} • skok ${f.action?'TAK':'nie'}${f.dead?' • KOLIZJA':''}`;}
play.onclick=()=>{if(i===frames.length-1)i=0;playing=!playing;play.textContent=playing?'Ⅱ Pauza':'▶ Odtwórz';draw()};
seek.oninput=()=>{i=+seek.value;draw()};document.querySelector('#step').onclick=()=>{playing=false;play.textContent='▶ Odtwórz';i=Math.min(i+1,frames.length-1);draw()};
function tick(t){if(playing){credit+=Math.min(t-last,100)*.05*+document.querySelector('#speed').value;while(credit>=1){credit--;if(i<frames.length-1)i++;else{playing=false;play.textContent='▶ Odtwórz';break}}draw()}else credit=0;last=t;requestAnimationFrame(tick)}draw();requestAnimationFrame(tick);
</script>'''.replace('DATA', data).replace('SEED', str(seed))
    return HTML('<iframe style="width:100%;height:560px;border:0" srcdoc="' + html.escape(page, quote=True) + '"></iframe>')
