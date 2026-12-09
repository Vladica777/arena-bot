"""Headless validation through rendered pixels, never through simulator state."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
from .lab import LocalGame, PALETTE
from .vision import VisionConfig
from .controller import Controller


def run(steps=300,seeds=(1,2,3)):
    report=[]
    for kind in ('flow','maze'):
        for seed in seeds:
            if kind=='maze':
                from .maze import MazeGame
                game=MazeGame(seed=seed)
                palette={**PALETTE,'enemy':[222,70,90]}
            else:
                game=LocalGame('flow',seed=seed)
                palette=PALETTE.copy()
            cfg=VisionConfig(cols=game.cols,rows=game.rows,wrap=kind=='flow')
            if kind=='maze':
                cfg.palette=palette
            ctrl=Controller(cfg,kind=kind)
            stop='step limit'
            started=time.monotonic()
            commands=[]
            for i in range(steps):
                frame=game.frame()
                decision=ctrl.process(frame,now=100+i*.15)
                if decision.stop:
                    stop=decision.reason
                    break
                if decision.plan is None:
                    stop='no command for changed board'
                    break
                commands.append(decision.plan.direction.value)
                if not game.step(decision.plan.direction):
                    stop='collision'
                    break
            row={'kind':kind,'seed':seed,'steps':game.steps,'collected':game.score,'alive':game.alive,
                 'stop':stop,'seconds':round(time.monotonic()-started,3),'commands':len(commands)}
            report.append(row)
            print(json.dumps(row),flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps',type=int,default=300)
    parser.add_argument('--output',default='artifacts/validation.json')
    args=parser.parse_args()
    result=run(args.steps)
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2)+'\n')
    # A safe stop before an enemy's reachable cell is expected Maze behavior.
    passed=all(x['alive'] and x['steps']>=min(20,args.steps) and x['collected']>0
               and x['stop']!='collision' for x in result)
    return 0 if passed else 1

if __name__=='__main__':
    raise SystemExit(main())
