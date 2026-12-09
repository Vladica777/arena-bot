"""Self-contained native-keyboard/CV validation in an isolated localhost browser.

Never opens IQOS or targets Chrome. Its own test server and window close on exit.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

from PySide6.QtCore import QTimer,QUrl,QThread,Signal
from PySide6.QtWidgets import QApplication,QMainWindow,QLabel
from PySide6.QtWebEngineWidgets import QWebEngineView

from .native import DesktopIO
from .controller import Controller
from .vision import VisionConfig
from .browser_check import locate_board
from .dispatch import should_send,cadence_ok,defer_command
from .server import make_server,MAZE_HTML_PATH
from .smoke_result import evaluate,evaluate_restart


class SmokeThread(QThread):
    report=Signal(object)

    def __init__(self,*,game,delay,seconds,metrics_store,continuous=False,round_ticks=0,ocr_reader=None):
        super().__init__()
        self.game,self.delay,self.seconds=game,delay,seconds
        self.metrics_store=metrics_store
        self.continuous=continuous
        self.round_ticks=round_ticks
        self.ocr_reader=ocr_reader

    def run(self):
        import AppKit
        bundle=AppKit.NSRunningApplication.currentApplication().bundleIdentifier() or 'org.python.python'
        io=DesktopIO(target_bundle=bundle,target_pid=os.getpid())
        result={'target_bundle':bundle,'target_pid':os.getpid(),'game':self.game,'inputs':0,
                'observations':0,'configured_input_delay_ms':self.delay,'reason':'time limit',
                'continuous':self.continuous,'events':[],'resumptions':0,'inputs_after_resume':0,
                'restart_clicks':0,'begin_clicks':0,'inputs_after_restart':0}
        try:
            io.focus_target()
            for _ in range(20):
                if io.frontmost():break
                time.sleep(.025)
            if not io.frontmost():
                result['reason']='Isolated test app did not become foreground'
                return
            d=io.displays()[0]
            roi=locate_board(io.capture((int(d.x),int(d.y),int(d.width),int(d.height))))
            result['roi']=roi
            def factory():
                return Controller(VisionConfig(wrap=True),kind=self.game,
                           input_delay_ms=self.delay if self.delay or self.game=='maze' else None,
                           transient_grace_ms=90 if self.delay else 0,
                           max_missed_steps=2 if self.delay else 1,motion_tracking=self.game=='maze')
            if self.continuous:
                from .runtime import ContinuousController
                bot=ContinuousController(factory)
            else:
                bot=factory()
            restarter=None
            if self.round_ticks:
                from .restart import RestartAutomation
                restarter=RestartAutomation(reader=self.ocr_reader)
            deadline=time.monotonic()+self.seconds
            previous_recovery=False
            last_tap=None               # (monotonic, direction) of the last successful tap (Maze throttle parity)
            while time.monotonic()<deadline:
                if self.isInterruptionRequested():
                    result['reason']='test interrupted';break
                if not io.frontmost() or io.emergency_pressed():
                    result['reason']='test focus lost or Escape';break
                decision=bot.process(io.capture(roi))
                restart_update=None
                if restarter:
                    restart_update=restarter.tick(io,bot,roi,cancelled=self.isInterruptionRequested)
                    result['restart_clicks']=restarter.gate.click_counts['restart']
                    result['begin_clicks']=restarter.gate.click_counts['start']
                result['last_decision']=decision.reason
                recovering=getattr(bot,'recovering',False)
                if previous_recovery and not recovering:
                    result['resumptions']+=1
                if (decision.plan is not None or decision.stop or recovering!=previous_recovery) and len(result['events'])<80:
                    result['events'].append(dict(time_s=round(time.monotonic()-(deadline-self.seconds),3),
                        player=bot.state.snake[0] if bot.state is not None else None,
                        reason=decision.reason,direction=decision.plan.direction if decision.plan else None))
                previous_recovery=recovering
                result['observations']+=1
                if decision.stop:
                    result['reason']=decision.reason;break
                if should_send(bot,decision) and not (restart_update and restart_update.block_inputs):
                    if self.game=='maze' and not cadence_ok(last_tap,decision.plan.direction,time.monotonic()):
                        defer_command(bot,decision.plan.direction,time.monotonic())
                        result['deferred_inputs']=result.get('deferred_inputs',0)+1
                        time.sleep(.015)
                        continue
                    if not io.tap(decision.plan.direction):
                        result['reason']='native focus guard stopped input';break
                    last_tap=(time.monotonic(),decision.plan.direction)
                    result['inputs']+=1
                    if result['resumptions']:
                        result['inputs_after_resume']+=1
                    if result['restart_clicks']:
                        result['inputs_after_restart']+=1
                    bot.command_sent(decision.plan.direction)
                time.sleep(.015)
            if bot.timing:
                result['learned_delay_ms']=round(bot.timing.delay_ms,1)
                result['learned_tick_ms']=round(bot.timing.tick_ms,1) if bot.timing.tick_ms else None
                result['learned_cell_lag']=bot.timing.horizon
            result['recoveries']=getattr(bot,'recoveries',0)
            # Only validation reads telemetry, after the screenshot control loop.
            # Allow the final browser POST to arrive before checking exact key count.
            for _ in range(25):
                snapshot=self.metrics_store.snapshot()
                if (snapshot.get('latest') or {}).get('keys')==result['inputs']:
                    break
                time.sleep(.01)
            result['fixture_metrics']=snapshot
        except Exception as exc:
            result['reason']=f'{type(exc).__name__}: {exc}'
        finally:
            try:
                io.release_all()
            except Exception as exc:
                result['reason']+=f'; release failed: {exc}'
            self.report.emit(result)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game',choices=('flow','maze'),default='flow')
    parser.add_argument('--delay-ms',type=int,default=0)
    parser.add_argument('--seconds',type=int,default=18)
    parser.add_argument('--ghosts',type=int,default=0,help='Maze fixture enemy count; default isolates input timing')
    parser.add_argument('--continuous',action='store_true',help='Use the production pause/recovery wrapper')
    parser.add_argument('--occlude-ms',type=int,default=0,help='Cover the local fixture after 5 s to test CV recovery (requires --continuous)')
    parser.add_argument('--round-ticks',type=int,default=0,help='Force short local rounds to test OCR/native-mouse restarts (requires --continuous)')
    parser.add_argument('--restart-intro',action='store_true',help='Test a separate intro Start button after Restart')
    parser.add_argument('--min-steps',type=int,default=50)
    parser.add_argument('--min-score',type=int,default=1)
    parser.add_argument('--report',type=Path)
    args=parser.parse_args(argv)
    if not 0<=args.delay_ms<=800 or not 1<=args.seconds<=120 or not 0<=args.ghosts<=3:
        parser.error('delay must be 0–800 ms, duration 1–120 s, ghosts 0–3')
    if args.min_steps<1 or args.min_score<0:
        parser.error('minimum steps must be positive; minimum score cannot be negative')
    if not 0<=args.occlude_ms<=2000 or (args.occlude_ms and (not args.continuous or args.seconds<10)):
        parser.error('occlusion must be 0–2000 ms and requires --continuous with at least 10 seconds')
    if args.round_ticks and (not args.continuous or not 5<=args.round_ticks<=1000):
        parser.error('round-ticks must be 5–1000 and requires --continuous')
    if args.restart_intro and not args.round_ticks:
        parser.error('restart-intro requires round-ticks')
    if args.game=='maze' and not MAZE_HTML_PATH.exists():
        parser.error('Maze fixture is missing')
    report=args.report or Path(f'artifacts/native-smoke-{args.game}-{args.delay_ms}ms.json')
    ocr_reader=None
    if args.round_ticks:
        import numpy as np
        from .restart_vision import MacTextReader
        print('Preparing on-device OCR before starting local test rounds',flush=True)
        ocr_reader=MacTextReader()
        ocr_reader.read(np.zeros((64,128,3),dtype=np.uint8))
    server=make_server(port=0,quiet=True)
    server_thread=threading.Thread(target=server.serve_forever,daemon=True)
    server_thread.start()
    port=server.server_address[1]
    app=QApplication([sys.argv[0]])
    window=QMainWindow();window.setWindowTitle('Arena local native-input test')
    view=QWebEngineView();window.setCentralWidget(view);window.setGeometry(24,40,720,820)
    cover=QLabel('Testing temporary loss of board',view)
    cover.setStyleSheet('background:#38414d;color:white;padding:40px;font-size:20px;')
    cover.hide()
    thread=None
    outcome=None
    started=False

    def finish(result):
        nonlocal outcome
        if outcome is not None:
            return
        check=evaluate_restart if args.round_ticks else evaluate
        result.update(check(result,game=args.game,min_steps=args.min_steps,
                            **({'require_start':args.restart_intro} if args.round_ticks else {'min_score':args.min_score})))
        if args.occlude_ms:
            result['occlusion_ms']=args.occlude_ms
            if result.get('resumptions',0)<1 or result.get('inputs_after_resume',0)<1:
                result['failures'].append('did not resume native inputs after board occlusion')
                result['passed']=False
        outcome=result
        report.parent.mkdir(parents=True,exist_ok=True)
        report.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result),flush=True)
        QTimer.singleShot(100,app.quit)

    def run_test(ok):
        nonlocal started
        if started:
            return
        started=True
        if not ok:
            finish({'game':args.game,'inputs':0,'reason':'local fixture did not load'})
            return
        view.page().runJavaScript("document.getElementById('start').click()")
        def start():
            nonlocal thread
            thread=SmokeThread(game=args.game,delay=args.delay_ms,seconds=args.seconds,metrics_store=server.store,
                               continuous=args.continuous,round_ticks=args.round_ticks,ocr_reader=ocr_reader)
            thread.report.connect(finish)
            thread.start()
            if args.occlude_ms:
                def occlude():
                    cover.setGeometry(view.rect());cover.show();cover.raise_()
                    QTimer.singleShot(args.occlude_ms,cover.hide)
                QTimer.singleShot(5000,occlude)
        QTimer.singleShot(350,start)

    def cancel():
        if thread and thread.isRunning():
            thread.requestInterruption()
            thread.wait(3000)

    view.loadFinished.connect(run_test)
    path='/maze' if args.game=='maze' else '/'
    from urllib.parse import urlencode
    query=urlencode({'mode':'flow','input_delay_ms':args.delay_ms,'ghosts':args.ghosts,
                     'round_ticks':args.round_ticks,'restart_intro':int(args.restart_intro),
                     'intro_title':f'Explorează IQOS {"Maze" if args.game=="maze" else "Flow"}'})
    view.setUrl(QUrl(f'http://127.0.0.1:{port}{path}?{query}'))
    window.show();window.raise_();window.activateWindow()
    app.aboutToQuit.connect(cancel)
    QTimer.singleShot((args.seconds+8)*1000,app.quit)
    try:
        app.exec()
    finally:
        cancel()
        server.shutdown();server.server_close();server_thread.join(timeout=2)
    if outcome is None:
        # An early window close/load timeout is a failed test, even without a worker report.
        result={'game':args.game,'inputs':0,'reason':'test window closed or startup timed out'}
        result.update(evaluate(result,game=args.game,min_steps=args.min_steps,min_score=args.min_score))
        report.parent.mkdir(parents=True,exist_ok=True);report.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result),flush=True)
        return 1
    return 0 if outcome['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
