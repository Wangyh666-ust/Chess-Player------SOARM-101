"""Guarded startup and feedback checks for powered placement."""
import math
import time
from robot_calibration.records import JOINTS

ELBOW = 'elbow_flex'
ACTIVE = ('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex')
TRACKING_TICKS = 26
OTHER_DRIFT_TICKS = 2
MOTION_TEMPERATURE_MAX = 45
TEMPERATURE_RESUME_MAX = 42
COOL_POLLS_REQUIRED = 3


class ConfirmedWarmMotor(RuntimeError):
    """A single motor crossed the software ceiling on both bus reads."""

    def __init__(self, joint, temperature):
        super().__init__(f'{joint} temperature ceiling confirmed: {temperature} °C')
        self.joint = joint
        self.temperature = temperature

class ExpiredTapFeedback(RuntimeError):
    """Feedback expired before dispatch. No motor write has been attempted."""


class FeedbackPending(RuntimeError):
    """The owner must poll stop and retry a read before permitting a write."""


def _convert_positions(bus, values, convert):
    ids = {joint: bus.calibration[joint].id for joint in values}
    converted = convert({ids[joint]: value for joint, value in values.items()})
    return {joint: converted[motor_id] for joint, motor_id in ids.items()}


def raw_positions(bus, values):
    return _convert_positions(bus, values, bus._unnormalize)


def normalized_positions(bus, values):
    return _convert_positions(bus, values, bus._normalize)


def encode_raw(arm, requested):
    """Return normalized goals that the pinned SDK encodes to these exact ticks."""
    target = arm.normalized_positions(requested)
    for joint, encoded in arm.raw_positions(target).items():
        if encoded != requested[joint]:
            record = arm.bus.calibration[joint]
            scale = 100 / (record.range_max - record.range_min) if joint == 'gripper' else 360 / 4095
            target[joint] += .25 * scale  # Move inside the tick bin before SDK truncation.
    if arm.raw_positions(target) != requested:
        raise ValueError('Goal cannot be encoded by the calibrated adapter')
    return target


def validate_temperatures(temperatures, read_temperature, *, maximum=MOTION_TEMPERATURE_MAX,
                          deadline_s=.15, clock=time.monotonic, sleep=time.sleep):
    if set(temperatures) != set(JOINTS) or any(type(v) is not int or v < 0 for v in temperatures.values()):
        raise RuntimeError('Invalid temperature feedback')
    hot = {joint: value for joint, value in temperatures.items() if value >= maximum}
    if not hot:
        return
    if len(hot) > 1 or max(hot.values()) >= 60:
        raise RuntimeError(f'Motor temperature high; immediate stop: {hot}')
    joint = next(iter(hot))
    begun = clock()
    for _ in range(3):
        sleep(.02)  # No goal writes while corroborating the sensor value.
        value = read_temperature(joint)
        if type(value) is not int or value < 0:
            raise RuntimeError(f'{joint} invalid temperature feedback: {value!r}')
        if value >= 60:
            raise RuntimeError(f'{joint} temperature high; immediate stop: {value}')
        if value >= maximum:
            raise ConfirmedWarmMotor(joint, value)
        if deadline_s is not None and clock() - begun > deadline_s:
            raise RuntimeError('Temperature corroboration deadline exceeded')


def validate_motion_temperatures(temperatures, bus, evidence, clock=time.monotonic, sleep=time.sleep):
    begun = clock()

    def read_temperature(joint):
        value = bus.read('Present_Temperature', joint, normalize=False, num_retry=0)
        evidence.append({'elapsed_s': clock() - begun, 'joint': joint, 'temperature': value})
        return value

    validate_temperatures(temperatures, read_temperature, deadline_s=None, clock=clock, sleep=sleep)


class MissingTorqueReply(ConnectionError):
    """A motor did not report its torque flag in this sample."""


def read_torque(bus, joints):
    flags = bus.sync_read('Torque_Enable', normalize=False, num_retry=0)
    if set(flags) < set(joints):
        raise MissingTorqueReply(f'Missing torque replies from {sorted(set(joints) - set(flags))}')
    if set(flags) != set(joints) or any(type(v) is not int or v not in (0, 1) for v in flags.values()):
        raise RuntimeError('Invalid torque feedback')
    return flags


def torque_reply_missing(exc):
    return isinstance(exc, (MissingTorqueReply, TimeoutError)) or 'operation timed out' in str(exc).lower()


class CheckedPathDeparture(RuntimeError):
    def __init__(self, measured, goal, *, history=()):
        super().__init__('Measured or commanded pose left the checked path')
        self.history = tuple(p.copy() for p in history)
        self.measured = measured.copy()
        self.goal = goal.copy()


def check_feedback(bus, start, expected, bounds, emit=None, tracking_ticks=TRACKING_TICKS, active=ACTIVE,
                   gripper_from=None, arm_from=None, *, shoulder_lift_tracking_ticks=8, path_contains=None,
                   on_path_miss=None, previous_position=None, on_warm_motor=None, reread_jaw=False):
    begun = time.monotonic()
    checked_jaw = reread_jaw and path_contains is not None and set(active) == set(JOINTS)
    def sample():
        return _feedback_sample(bus, start, expected, bounds, emit, tracking_ticks, active, gripper_from,
                                arm_from, shoulder_lift_tracking_ticks, path_contains, begun, on_warm_motor,
                                review_jaw=checked_jaw)

    for attempt in range(2):
        try:
            row = sample()
            break
        except CheckedPathDeparture as miss:
            if attempt or (previous_position is not None
                           and previous_position['gripper'] != miss.measured['gripper']):
                raise
            if on_path_miss:
                on_path_miss(miss.measured, miss.goal)

    first = row['Present_Position']
    if not checked_jaw or abs(first['gripper'] - expected['gripper']) <= 8:
        return row
    # A path-recovery poll is read-only. Its enclosing phase must still
    # prove the whole observed span and obtain fresh feedback before dispatch.
    if getattr(path_contains, 'read_only', False):
        return row
    history = (first,) if previous_position is None else (previous_position, first)
    try:
        row = sample()  # Includes torque, goal, faults, temperature and joint bounds again.
    except CheckedPathDeparture as miss:
        raise CheckedPathDeparture(miss.measured, expected, history=history) from miss
    fresh = row['Present_Position']
    if not path_contains(*history, fresh, expected):
        raise CheckedPathDeparture(fresh, expected, history=history)
    if abs(fresh['gripper'] - expected['gripper']) > 8:
        if fresh['gripper'] != first['gripper']:
            raise FeedbackPending('Jaw is still moving. Holding goals for another encoder reading')
        row['Jaw_Tracking_Confirmed'] = True
    return row


def _feedback_sample(bus, start, expected, bounds, emit, tracking_ticks, active, gripper_from,
                     arm_from, shoulder_lift_tracking_ticks, path_contains, begun, on_warm_motor, *, review_jaw=False):
    while True:
        try:
            torque = read_torque(bus, JOINTS)
            break
        except (ConnectionError, TimeoutError) as exc:
            if not torque_reply_missing(exc) or time.monotonic() - begun >= .5:
                raise
            time.sleep(.02)
    registers = {'Torque_Enable': torque}
    try:
        for name in ('Goal_Position', 'Status', 'Present_Temperature', 'Present_Load',
                     'Present_Current', 'Present_Position'):
            registers[name] = bus.sync_read(name, normalize=False)
    except (TimeoutError, ConnectionError):
        # A later missing reply cannot erase an already reported hardware problem.
        if any(v != 1 for v in torque.values()) or any(registers.get('Status', {}).values()):
            raise RuntimeError('Torque changed or motor fault during incomplete feedback')
        if any(expected.get(j) != v for j, v in registers.get('Goal_Position', {}).items()):
            raise RuntimeError('Goal readback changed unexpectedly')
        if any(type(v) is not int or not 0 <= v < MOTION_TEMPERATURE_MAX
               for v in registers.get('Present_Temperature', {}).values()):
            raise RuntimeError('Elevated or invalid temperature during incomplete feedback')
        raise
    if any(set(values) != set(JOINTS) or any(type(v) is not int for v in values.values())
           for values in registers.values()):
        raise RuntimeError('Incomplete or invalid raw feedback')
    if emit:
        emit(registers)  # Preserve even the observation that trips a guard.
    actual = registers['Present_Position']
    if registers['Goal_Position'] != expected:
        raise RuntimeError('Goal readback changed unexpectedly')
    if any(v != 1 for v in registers['Torque_Enable'].values()) or any(registers['Status'].values()):
        raise RuntimeError('Torque changed or motor fault')
    confirmation=[]
    try:
        validate_motion_temperatures(registers['Present_Temperature'], bus, confirmation)
    except ConfirmedWarmMotor as warm:
        if on_warm_motor is None:
            raise
        on_warm_motor(warm)
    except (TimeoutError, ConnectionError) as exc:
        # The sample already contains a high temperature. Its required
        # addressed confirmations cannot be replaced by a later routine sample.
        raise RuntimeError('Elevated motor temperature could not be corroborated') from exc
    finally:
        if confirmation:
            registers['Temperature_Confirmation']=confirmation
            if emit:emit(registers)
    if any(not bounds[j][0] <= actual[j] <= bounds[j][1] for j in JOINTS):
        raise RuntimeError('Actual-position envelope exceeded')
    if any(abs(actual[j] - start[j]) > OTHER_DRIFT_TICKS for j in JOINTS if j not in active):
        raise RuntimeError('Non-elbow joint drift')
    # During a manual command's first feedback period, a moving shaft can
    # still be between the preceding and new goals. Keep the same tolerance.
    def tracking_error(j):
        previous = (arm_from or {}).get(j, expected[j])
        lo, hi = sorted((previous, expected[j]))
        return max(lo - actual[j], actual[j] - hi, 0)

    spatial = path_contains is not None and set(active) == set(JOINTS)
    if not spatial and tracking_ticks is not None and tracking_error(ELBOW) > tracking_ticks:
        raise RuntimeError(f'{tracking_ticks}-tick elbow tracking guard exceeded')
    if gripper_from is not None and not review_jaw:
        lo, hi = sorted((gripper_from, expected['gripper']))
        if not lo - 8 <= actual['gripper'] <= hi + 8:
            raise RuntimeError('Gripper outside commanded settling path')
    for joint in active:
        if joint == ELBOW or (spatial and joint != 'gripper') or (joint == 'gripper' and (gripper_from is not None or review_jaw)):
            continue
        limit = shoulder_lift_tracking_ticks if joint == 'shoulder_lift' else 8
        if limit is not None and tracking_error(joint) > limit:
            raise RuntimeError(f'{limit}-tick active non-elbow tracking guard exceeded for {joint}: '
                               f'measured {actual[joint]}, goal {expected[joint]}')
    if spatial and not path_contains(actual, expected):
        raise CheckedPathDeparture(actual, expected)
    return registers


def build_commands(start, targets):
    commands=[(dict(start),False)]*5
    previous=dict(start)
    for target in targets:
        steps=math.ceil(max(abs(target[j]-previous[j]) for j in JOINTS)/.025)
        if steps:
            commands.extend(({j:previous[j]+(target[j]-previous[j])*i/steps for j in JOINTS},False) for i in range(1,steps+1))
        commands.extend([(dict(target),False)]*9+[(dict(target),True)])
        previous=dict(target)
    return commands

class StartupTorqueTimeout(RuntimeError):
    """The supported arm did not establish a stable powered hold in time."""


def seed_and_verify(arm, initial, joints, log, *, enable_if_all_off=False, poll=None):
    bus = arm.bus
    def read(name):
        values = bus.sync_read(name, normalize=False, num_retry=0)
        if set(values) != set(joints) or any(type(x) is not int for x in values.values()):
            raise RuntimeError(f'Incomplete {name} feedback')
        return values
    def read_goals(expected=None):
        values = {}
        for joint in joints:
            value = bus.read('Goal_Position', joint, normalize=False, num_retry=0)
            if type(value) is not int:
                raise RuntimeError(f'Invalid goal read from {joint}')
            if expected is not None and value != expected[joint]:
                raise RuntimeError(f'Goal changed during seed for {joint}')
            values[joint] = value
        return values
    if getattr(arm, 'motion_cancelled', False) or getattr(arm, 'recovery', None) is None:
        raise RuntimeError('Supervised recovery must be ready')
    if any(read('Torque_Enable').values()) or any(read('Operating_Mode').values()):
        raise RuntimeError('Expected torque off and position mode')
    log('passive_goal_readback', read_goals())
    for joint in joints:
        bus.write('Lock',joint,1,normalize=False,num_retry=0)
        if bus.read('Lock',joint,normalize=False,num_retry=0)!=1:
            raise RuntimeError(f'Lock verification failed for {joint}')
    pos=read('Present_Position')
    initial_raw = raw_positions(bus, {joint: initial[joint] for joint in joints})
    if any(abs(pos[j]-initial_raw[j])>2 for j in joints) or any(read('Status').values()) or any(read('Torque_Enable').values()):
        raise RuntimeError('Start pose, fault or torque changed before seed')
    # Confirm a stationary, fully responsive bus before the single energizing write.
    # These samples precede the write. The first post-write torque read is immediate.
    for sample_index in range(3):
        pos = read('Present_Position')
        if (any(abs(pos[j] - initial_raw[j]) > 2 for j in joints)
                or any(read('Torque_Enable').values())
                or any(read('Status').values())
                or any(read('Operating_Mode').values())
                or any(value != 1 for value in read('Lock').values())):
            raise RuntimeError('Unstable passive startup state')
        log('passive_start_verified', pos)
        if sample_index < 2:
            time.sleep(.02)
    # Use the same quantized initial goals expected by the ramp.
    log('before_seed',pos)
    arm.enabled=True
    deadline = time.monotonic() + .5
    bus.sync_write('Goal_Position',initial_raw,normalize=False,num_retry=0)
    previous_all_on = False
    previous_all_off = False
    stayed_off = True
    repeated_read = False
    previous_torque = None
    while True:
        if poll is not None:
            poll()
        register = 'Torque_Enable'
        try:
            torque = read_torque(bus, joints)
            log('torque_readback_after_seed', torque)
            if any(value not in (0, 1) for value in torque.values()):
                raise RuntimeError('Invalid startup torque flag')
            if len(set(torque.values())) != 1:
                log('mixed_torque_pending', torque)
            if not all(torque.values()):
                # Keep the immediate torque sample for diagnosis. Give the bus
                # one polling interval to settle before addressed goal reads.
                time.sleep(.02)
            register = 'Goal_Position'
            read_goals(expected=initial_raw)
        except (ConnectionError, TimeoutError) as exc:
            message = str(exc).lower()
            retryable = (('checksum error' in message and register in ('Torque_Enable', 'Goal_Position'))
                         or (register == 'Goal_Position' and 'operation timed out' in message))
            missing_torque = register == 'Torque_Enable' and torque_reply_missing(exc)
            if not missing_torque:
                if repeated_read or not retryable:
                    raise
                repeated_read = True
            previous_all_on = previous_all_off = False
            stayed_off = False
            log('startup_read_discarded', {'register': register, 'error': str(exc)})
            time.sleep(.02)
            if poll is None and time.monotonic() >= deadline:
                raise StartupTorqueTimeout('Startup deadline exceeded after failed read') from exc
            if any(read('Status').values()) or any(v != 1 for v in read('Lock').values()):
                raise RuntimeError('Fault or lock changed after failed startup read') from exc
            position = read('Present_Position')
            if any(abs(position[j] - pos[j]) > 2 for j in joints):
                raise RuntimeError('Drift after failed startup read') from exc
            continue
        if any(read('Status').values()) or any(v!=1 for v in read('Lock').values()):
            raise RuntimeError('Lock or status changed during seed')
        actual=read('Present_Position')
        if any(abs(actual[j]-pos[j])>2 for j in joints):
            raise RuntimeError('Drift during seed')
        temperatures = read('Present_Temperature')
        confirmation = []
        try:
            validate_motion_temperatures(temperatures, bus, confirmation)
        finally:
            log('startup_checks', dict(positions=actual, temperatures=temperatures,
                                       temperature_confirmation=confirmation))
        all_off = not any(torque.values())
        stayed_off = stayed_off and all_off
        if enable_if_all_off and stayed_off and previous_all_off:
            if time.monotonic() >= deadline:
                raise StartupTorqueTimeout('Startup deadline exceeded before torque enable')
            log('explicit_torque_enable', torque)
            bus.enable_torque()
            stayed_off = False
        previous_all_off = all_off
        all_on = all(torque.values())
        if all_on and previous_all_on:
            if not all(v==1 for v in read('Lock').values()):
                raise RuntimeError('Final lock verification failed')
            log('all_powered_verified',actual)
            return
        # A late healthy reply can always qualify. Repeated contrary torque
        # flags after the seed are a power-state fault, even with fresh reads.
        if not all_on and torque == previous_torque and time.monotonic() >= deadline:
            break
        previous_torque = torque.copy()
        previous_all_on = all_on
        time.sleep(.02)
    raise StartupTorqueTimeout('Torque did not stabilize within the startup deadline')

class PowerOperator:
    def __init__(self, wrapped):
        self.wrapped = wrapped
    def event(self, timeout):
        event = self.wrapped.event(timeout)
        if event == 'supported-release':
            self.notify('Software release disabled. Operator controls power; confirm power-off-supported only after support and physical power removal.')
            return None
        return event
    def notify(self, message):
        self.wrapped.notify(message.replace('Then type supported-release to disable torque.', 'Software torque release is disabled.'))
    def close(self):
        self.wrapped.close()
