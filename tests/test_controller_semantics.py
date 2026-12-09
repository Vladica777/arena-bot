"""Semantic changes must reach the production planner even without player motion."""
import unittest
from dataclasses import replace
from unittest.mock import patch
from arena_bot.controller import Controller
from arena_bot.maze import MazeObservation,MazeState
from arena_bot.model import Direction,Plan


class Tracker:
    def observe(self,frame,timestamp=None): return MazeObservation(frame,'ok')
    def reset(self): pass


class ControllerSemanticsTests(unittest.TestCase):
    def test_replan_uses_current_semantics_without_second_vision_observation(self):
        tracker=Tracker()
        state=MazeState(7,7,(3,3),powerups=frozenset({(3,4)}))
        bot=Controller(None,kind='maze',tracker=tracker)
        with patch.object(tracker,'observe',wraps=tracker.observe) as observe:
            with patch.object(bot,'_choose_maze',return_value=Plan(Direction.DOWN,((3,4),))) as choose:
                bot.process(state,now=1)
                decision=bot.replan_current(now=1)
        self.assertEqual(observe.call_count,1)
        self.assertEqual(choose.call_count,2)
        self.assertEqual(choose.call_args.args[0].powerups,state.powerups)
        self.assertEqual(decision.plan.direction,Direction.DOWN)

    def test_freeze_and_pickup_changes_trigger_parked_replanning(self):
        state=MazeState(7,7,(3,3),pellets=frozenset({(1,1)}),
                        enemies=frozenset({(3,1)}))
        for changed in (replace(state,frozen_enemies=state.enemies),
                        replace(state,powerups=frozenset({(3,4)})),
                        replace(state,bonuses=frozenset({(3,4)})),
                        replace(state,hazards=frozenset({(5,5)})),
                        replace(state,enemy_predictions=frozenset({(3,2)}))):
            with self.subTest(changed=changed):
                bot=Controller(None,kind='maze',tracker=Tracker())
                plans=(Plan(Direction.LEFT,((2,3),)),Plan(Direction.DOWN,((3,4),)))
                with patch.object(bot,'_choose_maze',side_effect=plans) as choose:
                    bot.process(state,now=0)
                    decision=bot.process(changed,now=.3)
                self.assertEqual(choose.call_count,2)
                self.assertIsNotNone(decision.plan)
                self.assertEqual(decision.plan.direction,Direction.DOWN)

    def test_retry_cannot_step_into_hazard_or_predicted_flame(self):
        for field in ('hazards','enemy_predictions'):
            state=MazeState(7,7,(3,3),**{field:frozenset({(3,4)})})
            bot=Controller(None,kind='maze',tracker=Tracker())
            with patch.object(bot,'_choose_maze',return_value=Plan(Direction.DOWN,((3,4),))):
                plan,reason,fatal=bot._maze_plan(state)
            self.assertIsNone(plan)
            self.assertIn('flame threat',reason)

    def test_planned_retry_consumes_budget_only_when_dispatch_is_reported(self):
        state=MazeState(7,7,(3,3))
        bot=Controller(None,kind='maze',tracker=Tracker())
        bot.state=state
        bot._issue(Plan(Direction.DOWN,((3,4),)),'fresh retry',True,retry=True)
        self.assertEqual(bot.retry_budget,1)
        bot.command_sent(Direction.DOWN,now=1)
        self.assertEqual(bot.retry_budget,0)

    def test_frozen_flame_can_be_passed_but_not_touched(self):
        state=MazeState(7,7,(3,3),enemies=frozenset({(3,5)}),frozen_enemies=frozenset({(3,5)}))
        bot=Controller(None,kind='maze',tracker=Tracker())
        with patch.object(bot,'_choose_maze',return_value=Plan(Direction.DOWN,((3,4),))):
            self.assertEqual(bot._maze_plan(state)[1],'')
            self.assertIn('enemy reach',bot._maze_plan(replace(state,frozen_enemies=frozenset()))[1])
        with patch.object(bot,'_choose_maze',return_value=Plan(Direction.DOWN,((3,4),))):
            contact=replace(state,enemies=frozenset({(3,4)}),frozen_enemies=frozenset({(3,4)}))
            self.assertIn('enemy reach',bot._maze_plan(contact)[1])
