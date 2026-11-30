"""
===============================================================================
 SE 310 - Project II : ROBOT EMOTIONS BY DESIGN
 Position and velocity analysis of the Reachy Mini head (6-DoF Stewart platform)
-------------------------------------------------------------------------------
 The head of Reachy Mini sits on SIX legs.  Each leg is
	   motor  ->  ARM (40 mm, turned by the motor)  ->  ROD (85 mm)  ->  head
 Six motors together set the six freedoms of the head:
	   x, y, z (move)   and   roll, pitch, yaw (rotate).

 YOU design the head path (keyframes).  THIS CODE then finds
   * POSITION analysis : the angle of each of the 6 motors  (inverse kinematics)
   * VELOCITY analysis : the velocity of the joint T between each arm and its rod
   * 3 CHECKS          : RANGE, ANGLE, VELOCITY  ->  PASS or FAIL

 UNITS USED THROUGHOUT:  length = mm ,  angle = deg ,  time = s ,  velocity = mm/s

 AXES (same as the real robot):   x = forward ,  y = to the robot's left ,  z = up
   roll  (about x) :  + tilts the head toward its RIGHT shoulder
   pitch (about y) :  + looks DOWN            ( - looks up )
   yaw   (about z) :  + turns to its LEFT

 NOT CHECKED: the head cover touching the body.  Keep your motions moderate.

 WHAT YOU HAVE TO EDIT:  only the block marked  "1. YOUR DESIGN".
===============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt

# =============================================================================
#  1. YOUR DESIGN   <-- THIS IS THE ONLY BLOCK YOU NEED TO CHANGE
# =============================================================================
#  One row = one KEYFRAME = "at this time, the head is here".
#  The head starts at rest in the neutral pose (all zeros).
#  Between keyframes the head moves smoothly, exactly like the real robot.
#
#
EMOTION = "Curious"

KEYFRAMES = [
	# time    x     y     z    roll  pitch   yaw
	#  (s)  (mm)  (mm)  (mm)  (deg)  (deg)  (deg)
	[0.0,    0,    0,    -7,     0,     10,      0],   # start: neutral pose
	[0.9,    0,    0,    15,    0,      0,       5],   # bounce up, tilt right, look up
	[1.3,    0,    0,    12,     7,     -6,     10],   # come down, tilt left
	[1.6,    0,    0,    8,     14,     -10,    15],   # second bounce
	[1.9,    0,    0,    4,     21,     -11,    20],   # come down again
	   # finish: head up, looking up
]

# =============================================================================
#  2. ROBOT DATA  (real Reachy Mini dimensions - DO NOT CHANGE)
# =============================================================================
#  Top view of the body (looking down).  Three PAIRS of motors, 120 deg apart:
#
#                      x (forward)
#                      ^
#              M1      |      M6           each motor shaft points toward the
#          M2          |          M5       centre, so each ARM swings up and down
#       y (left) <-----+
#                   M3   M4                (M3 and M4 are at the back)
#
ARM      = 40.0           # mm  - arm length (motor shaft to arm tip)
ROD      = 85.0           # mm  - rod length (arm tip to head joint)
H_HEAD   = 177.0          # mm  - height of the head platform in the neutral pose
Z_MOTOR  = 76.63          # mm  - height of the six motor shafts
R_MOTOR  = 36.66          # mm  - motor position: distance out from the centre
D_MOTOR  = 10.0           # mm  - motor position: sideways offset inside its pair
R_JOINT  = 29.17          # mm  - head joint position: distance out from the centre
D_JOINT  = 7.0            # mm  - head joint position: sideways offset inside its pair
PAIRS    = [60, 60, 180, 180, 300, 300]   # deg - direction of the pair of each motor
SIDES    = [-1, +1, -1, +1, -1, +1]       # [-]  - which side of the pair it sits on

# ---- Limits (the three checks)
#              x     y     z   roll  pitch  yaw
POSE_MIN  = [-20,  -20,  -20,  -30,  -30,  -45]   # mm, deg - lowest  head pose allowed
POSE_MAX  = [ 20,   20,   20,   30,   30,   45]   # mm, deg - highest head pose allowed
ANGLE_MIN = -48.0         # deg - lowest  arm angle the real joint allows
ANGLE_MAX =  80.0         # deg - highest arm angle the real joint allows
SPEED_MAX = 335.0         # mm/s - highest velocity allowed at joint T (end of the arm)
#                                 = motor limit 80 rpm (8.38 rad/s)  x  ARM (40 mm)
DT        =  0.01         # s   - time step of the analysis

# ---- Build the six legs from the numbers above
MOTOR, ARM_DIR, JOINT = [], [], []              # one entry per leg
for pair, side in zip(PAIRS, SIDES):
	c, s = np.cos(np.radians(pair)), np.sin(np.radians(pair))
	out  = np.array([c, s, 0.0])                # unit vector: centre -> pair
	tang = np.array([-s, c, 0.0])               # unit vector: sideways
	MOTOR.append(R_MOTOR*out + side*D_MOTOR*tang + [0, 0, Z_MOTOR])   # motor shaft (fixed)
	JOINT.append(R_JOINT*out + side*D_JOINT*tang)                     # rod joint (on the head)
	ARM_DIR.append(side*tang)                   # where the arm points when its angle is 0
UP = np.array([0.0, 0.0, 1.0])                  # unit vector: up

# =============================================================================
#  3. HEAD PATH : keyframes -> smooth motion
# =============================================================================
KEY  = np.array(KEYFRAMES, dtype=float)         # table of keyframes as numbers
time = np.arange(0.0, KEY[-1, 0] + DT, DT)      # all time steps, start to end


def head_pose(t):
	"""Return the head pose [x, y, z, roll, pitch, yaw] at time t."""
	k = np.searchsorted(KEY[:, 0], t, side="right") - 1     # which move are we in?
	k = min(max(k, 0), len(KEY) - 2)                        # keep k inside the table
	t0, t1 = KEY[k, 0], KEY[k + 1, 0]                       # start / end time of this move
	s = min((t - t0) / (t1 - t0), 1.0)                      # fraction of the time used, 0..1
	s = 10*s**3 - 15*s**4 + 6*s**5                          # smooth start and stop (min-jerk)
	return KEY[k, 1:] + s * (KEY[k + 1, 1:] - KEY[k, 1:])   # blend the two keyframes


def rotation(roll, pitch, yaw):
	"""Rotation matrix of the head (same convention as the Reachy Mini SDK)."""
	r, p, w = np.radians([roll, pitch, yaw])               # deg -> rad
	Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])   # roll
	Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])   # pitch
	Rz = np.array([[np.cos(w), -np.sin(w), 0], [np.sin(w), np.cos(w), 0], [0, 0, 1]])   # yaw
	return Rz @ Ry @ Rx                                    # roll first, then pitch, then yaw

# =============================================================================
#  4. POSITION ANALYSIS : head pose -> six motor angles  (inverse kinematics)
# =============================================================================
#  Side view of ONE leg:
#
#                  J   <- rod joint on the head (we know it from the head pose)
#                 /
#          ROD   /             Unknown: the arm angle "a".
#               /              The arm tip T is on a circle around the motor M.
#              T               The rod forces |J - T| = ROD.
#        ARM  /  ) a           Write d = J - M and solve
#            M------            d_h*cos(a) + d_v*sin(a) = (|d|^2 + ARM^2 - ROD^2)/(2*ARM)
#
def leg_angle(i, pose):
	"""Arm angle (deg) of leg i for a head pose.  Returns nan if the rod cannot reach."""
	x, y, z, roll, pitch, yaw = pose
	centre = np.array([x, y, z + H_HEAD])                 # centre of the head platform
	J = centre + rotation(roll, pitch, yaw) @ JOINT[i]    # rod joint, moved with the head
	d = J - MOTOR[i]                                      # vector: motor -> joint
	d_h = d @ ARM_DIR[i]                                  # part of d along the arm's zero direction
	d_v = d @ UP                                          # part of d pointing up
	K = (d @ d + ARM**2 - ROD**2) / (2 * ARM)             # right-hand side of the equation
	biggest = np.hypot(d_h, d_v)                          # largest value the left side can take
	if abs(K) > biggest:                                  # no solution: the rod cannot reach
		return np.nan
	return np.degrees(np.arctan2(d_v, d_h) - np.arccos(K / biggest))   # arm angle a


pose  = np.array([head_pose(t) for t in time])                          # head pose, every step
angle = np.array([[leg_angle(i, p) for i in range(6)] for p in pose])   # 6 arm angles, every step

# =============================================================================
#  5. VELOCITY ANALYSIS : arm angles -> velocity of the middle joint T
# =============================================================================
#  T is the joint in the middle of each leg, where the arm meets the rod.
#  The arm turns about the fixed motor M, so T moves on a circle of radius ARM:
#
#              T ---> v           v = omega * ARM     (v is perpendicular to the arm)
#        ARM  /
#            M  ) omega          omega = how fast the arm angle "a" changes
#
omega = np.gradient(np.radians(angle), DT, axis=0)   # rad/s - angular velocity of each arm
speed = omega * ARM                                  # mm/s  - velocity of each joint T

# =============================================================================
#  6. CHECKS AND SUMMARY
# =============================================================================
reach    = not np.isnan(angle).any()                                 # can every rod connect?
ok_range = bool(((pose >= POSE_MIN) & (pose <= POSE_MAX)).all())     # head pose inside its range
ok_angle = reach and angle.min() >= ANGLE_MIN and angle.max() <= ANGLE_MAX   # arm angle limits
ok_speed = reach and np.abs(speed).max() <= SPEED_MAX                        # joint T velocity limit
word = {True: "PASS", False: "FAIL"}

print("=" * 62)
print(f" SE 310 Project II - emotion: {EMOTION}   (duration {KEY[-1, 0]:.2f} s)")
print("=" * 62)
print(" Motor    min angle   max angle   peak velocity of its joint T")
for i in range(6):
	print(f"   M{i+1}    {np.nanmin(angle[:, i]):7.1f} deg {np.nanmax(angle[:, i]):7.1f} deg"
		  f" {np.nanmax(np.abs(speed[:, i])):8.1f} mm/s")
print("-" * 62)
print(f" CHECK 1  RANGE : head pose stays inside its range         {word[ok_range]}")
print(f" CHECK 2  ANGLE : rods reach, {ANGLE_MIN:.0f} <= arm angle <= {ANGLE_MAX:.0f} deg    {word[ok_angle]}")
print(f" CHECK 3  SPEED : velocity of joint T <= {SPEED_MAX:.0f} mm/s          {word[ok_speed]}")
print("=" * 62)

# ---- Figure : head path, arm angles, joint velocities --------------------------
fig, ax = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
for j, name in enumerate(["x (mm)", "y (mm)", "z (mm)", "roll (deg)", "pitch (deg)", "yaw (deg)"]):
	ax[0].plot(time, pose[:, j], label=name)                # the path you designed
ax[0].plot(KEY[:, 0], KEY[:, 1:], "k.")                     # your keyframes
ax[0].set_ylabel("head pose")
ax[0].set_title(f"{EMOTION}:  RANGE {word[ok_range]}   ANGLE {word[ok_angle]}   SPEED {word[ok_speed]}")
for i in range(6):
	ax[1].plot(time, angle[:, i], label=f"M{i+1}")          # position analysis
	ax[2].plot(time, speed[:, i], label=f"T{i+1}")          # velocity analysis
for lim in (ANGLE_MIN, ANGLE_MAX):
	ax[1].axhline(lim, color="r", ls="--")                  # angle limits
for lim in (-SPEED_MAX, SPEED_MAX):
	ax[2].axhline(lim, color="r", ls="--")                  # velocity limits
ax[1].set_ylabel("arm angle (deg)")
ax[2].set_ylabel("velocity of joint T (mm/s)")
ax[2].set_xlabel("time (s)")
for a in ax:
	a.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)   # legend on the right
	a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"{EMOTION}.png", dpi=150)                      # saved next to this file
plt.show(block=False)

# =============================================================================
#  7. OPTIONAL : play your emotion on the real Reachy Mini
# =============================================================================
#  Remove the three quote marks above and below this block to use it.

from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose

with ReachyMini(media_backend="no_media") as mini:
	print(f"Connected to {mini.host}:{mini.port}")
	while True:
		for k in range(1, len(KEY)):
			t, x, y, z, roll, pitch, yaw = KEY[k]
			target = create_head_pose(x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw, mm=True, degrees=True)
			antenna = np.array([0, 0])
			mini.goto_target(head=target, antennas=antenna, duration=t - KEY[k - 1, 0], method="linear")
