from openpilot.cereal import log
from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.auto_overtake import AutoOvertakeController, OvertakePlanResult
from openpilot.selfdrive.controls.lib.turn_by_turn import NavPlanResult, TurnByTurnController, _FROM_PARAMS

LaneChangeState = log.LaneChangeState
LaneChangeDirection = log.LaneChangeDirection

LANE_CHANGE_SPEED_MIN = 20 * CV.MPH_TO_MS
LANE_CHANGE_TIME_MAX = 10.
LANE_CHANGE_START_TIME = 0.5

_DESIRE_STR_TO_ENUM = {
  "none": log.Desire.none,
  "laneChangeLeft": log.Desire.laneChangeLeft,
  "laneChangeRight": log.Desire.laneChangeRight,
  "turnLeft": log.Desire.turnLeft,
  "turnRight": log.Desire.turnRight,
}


class DesireHelper:
  def __init__(self, params=None):
    self.lane_change_state = LaneChangeState.off
    self.lane_change_direction = LaneChangeDirection.none
    self.lane_change_timer = 0.0
    self.prev_one_blinker = False
    self.desire = log.Desire.none
    self.params = params
    if self.params is None:
      try:
        self.params = Params()
      except Exception:
        self.params = None
    self.auto_overtake = AutoOvertakeController(dt=DT_MDL, params=self.params)
    self.turn_by_turn = TurnByTurnController(dt=DT_MDL, params=self.params)
    self.last_overtake_plan: OvertakePlanResult | None = None
    self.last_nav_plan: NavPlanResult | None = None
    self._auto_overtake_active: bool = False
    self._auto_overtake_completed_for_window: bool = False

  @staticmethod
  def get_lane_change_direction(CS):
    return LaneChangeDirection.left if CS.leftBlinker else LaneChangeDirection.right

  def update(self, carstate, lateral_active, lane_change_prob,
             v_cruise=None, has_lead=False, v_lead=0.0, d_lead=100.0,
             left_lane_safe=True, right_lane_safe=True, nav_maneuver=_FROM_PARAMS, rhd=False, maneuver_ready=True):
    lateral_active = lateral_active and maneuver_ready
    v_ego = carstate.vEgo
    one_blinker = carstate.leftBlinker != carstate.rightBlinker
    below_lane_change_speed = v_ego < LANE_CHANGE_SPEED_MIN

    v_cruise_ms = float(v_cruise) if v_cruise is not None else float(getattr(carstate, "vCruise", 0.0) * CV.KPH_TO_MS)

    overtake_res = self.auto_overtake.update(
      v_ego=v_ego,
      v_cruise=v_cruise_ms,
      has_lead=has_lead,
      v_lead=v_lead,
      d_lead=d_lead,
      left_blinker=bool(carstate.leftBlinker),
      right_blinker=bool(carstate.rightBlinker),
      left_blindspot=bool(carstate.leftBlindspot),
      right_blindspot=bool(carstate.rightBlindspot),
      left_lane_safe=left_lane_safe,
      right_lane_safe=right_lane_safe,
      lateral_active=lateral_active,
      steering_pressed=bool(carstate.steeringPressed),
      brake_pressed=bool(carstate.brakePressed),
      rhd=rhd,
    )
    self.last_overtake_plan = overtake_res

    nav_res = self.turn_by_turn.update(
      v_ego=v_ego,
      left_blindspot=bool(carstate.leftBlindspot),
      right_blindspot=bool(carstate.rightBlindspot),
      steering_pressed=bool(carstate.steeringPressed),
      maneuver=nav_maneuver,
      maneuver_ready=maneuver_ready,
    )
    self.last_nav_plan = nav_res

    if overtake_res.state != "executing":
      self._auto_overtake_completed_for_window = False

    # Immediately cancel an active auto-overtake if controller exits executing or driver intervenes
    if self._auto_overtake_active and (
      not lateral_active
      or overtake_res.state != "executing"
      or carstate.brakePressed
      or carstate.steeringPressed
      or one_blinker
    ):
      self.lane_change_state = LaneChangeState.off
      self.lane_change_direction = LaneChangeDirection.none
      self.lane_change_timer = 0.0
      self.desire = log.Desire.none
      self._auto_overtake_active = False
      self.prev_one_blinker = one_blinker and lateral_active
      return

    if not lateral_active or carstate.brakePressed or self.lane_change_timer > LANE_CHANGE_TIME_MAX:
      if (self._auto_overtake_active and not carstate.brakePressed
          and self.lane_change_timer > LANE_CHANGE_TIME_MAX and overtake_res.state == "executing"):
        self._auto_overtake_completed_for_window = True
      self.lane_change_state = LaneChangeState.off
      self.lane_change_direction = LaneChangeDirection.none
      self.lane_change_timer = 0.0
      self._auto_overtake_active = False
    else:
      if self.lane_change_state == LaneChangeState.off and one_blinker and not self.prev_one_blinker and not below_lane_change_speed:
        self.lane_change_state = LaneChangeState.preLaneChange
        self.lane_change_timer = 0.0
        # Initialize lane change direction to prevent UI alert flicker
        self.lane_change_direction = self.get_lane_change_direction(carstate)

      elif self.lane_change_state == LaneChangeState.preLaneChange:
        # Update lane change direction
        self.lane_change_direction = self.get_lane_change_direction(carstate)

        torque_applied = carstate.steeringPressed and \
                         ((carstate.steeringTorque > 0 and self.lane_change_direction == LaneChangeDirection.left) or
                          (carstate.steeringTorque < 0 and self.lane_change_direction == LaneChangeDirection.right))

        blindspot_detected = ((carstate.leftBlindspot and self.lane_change_direction == LaneChangeDirection.left) or
                              (carstate.rightBlindspot and self.lane_change_direction == LaneChangeDirection.right))
        vision_safe = left_lane_safe if self.lane_change_direction == LaneChangeDirection.left else right_lane_safe
        nudgeless_ready = (
          overtake_res.state == "executing"
          and ((overtake_res.desire == "laneChangeLeft" and self.lane_change_direction == LaneChangeDirection.left)
               or (overtake_res.desire == "laneChangeRight" and self.lane_change_direction == LaneChangeDirection.right))
        )

        if not one_blinker or below_lane_change_speed:
          self.lane_change_state = LaneChangeState.off
          self.lane_change_direction = LaneChangeDirection.none
          self.lane_change_timer = 0.0
        elif (torque_applied or nudgeless_ready) and not blindspot_detected and vision_safe:
          self.lane_change_state = LaneChangeState.laneChangeStarting
          self.lane_change_timer = 0.0

      elif self.lane_change_state == LaneChangeState.laneChangeStarting:
        self.lane_change_timer += DT_MDL
        blindspot_detected = ((carstate.leftBlindspot and self.lane_change_direction == LaneChangeDirection.left) or
                              (carstate.rightBlindspot and self.lane_change_direction == LaneChangeDirection.right))
        vision_safe = left_lane_safe if self.lane_change_direction == LaneChangeDirection.left else right_lane_safe

        if blindspot_detected or not vision_safe:
          self.lane_change_state = LaneChangeState.preLaneChange if one_blinker else LaneChangeState.off
          self.lane_change_direction = self.get_lane_change_direction(carstate) if one_blinker else LaneChangeDirection.none
          self.lane_change_timer = 0.0
          self._auto_overtake_active = False
        elif lane_change_prob < 0.02 and self.lane_change_timer >= LANE_CHANGE_START_TIME:
          self.lane_change_timer = 0.0
          if one_blinker:
            self.lane_change_state = LaneChangeState.preLaneChange
            self.lane_change_direction = self.get_lane_change_direction(carstate)
          else:
            self.lane_change_state = LaneChangeState.off
            self.lane_change_direction = LaneChangeDirection.none
            if self._auto_overtake_active:
              self._auto_overtake_active = False
              self._auto_overtake_completed_for_window = True

    self.prev_one_blinker = one_blinker and lateral_active

    self.desire = log.Desire.none
    if self.lane_change_state == LaneChangeState.laneChangeStarting:
      if self.lane_change_direction == LaneChangeDirection.left:
        self.desire = log.Desire.laneChangeLeft
      elif self.lane_change_direction == LaneChangeDirection.right:
        self.desire = log.Desire.laneChangeRight
    elif (lateral_active
          and not one_blinker
          and not carstate.brakePressed
          and not carstate.steeringPressed
          and not self._auto_overtake_completed_for_window
          and overtake_res.state == "executing"
          and overtake_res.desire != "none"):
      self.desire = _DESIRE_STR_TO_ENUM.get(overtake_res.desire, log.Desire.none)
      if self.desire == log.Desire.laneChangeLeft:
        self.lane_change_state = LaneChangeState.laneChangeStarting
        self.lane_change_direction = LaneChangeDirection.left
        self.lane_change_timer = 0.0
        self._auto_overtake_active = True
      elif self.desire == log.Desire.laneChangeRight:
        self.lane_change_state = LaneChangeState.laneChangeStarting
        self.lane_change_direction = LaneChangeDirection.right
        self.lane_change_timer = 0.0
        self._auto_overtake_active = True
    elif lateral_active and not one_blinker and not carstate.brakePressed and nav_res.desire != "none":
      self.desire = _DESIRE_STR_TO_ENUM.get(nav_res.desire, log.Desire.none)
