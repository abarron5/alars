import rclpy
from rclpy.serialization import deserialize_message
from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions

from nav_msgs.msg import Odometry
from psdk_interfaces.msg import EscData
from std_msgs.msg import Float32

import matplotlib.pyplot as plt
import numpy as np

#BAG_PATH = '/home/alexa/colcon_ws/src/smarc2/rosbags/dual_cam_with_sam_quick_recovery'
BAG_PATH = '/home/alexa/colcon_ws/src/smarc2/rosbags/full_alars_successful_tape'



def get_msg_type(topic):
    if "odom" in topic:
        return Odometry
    if "esc_data" in topic:
        return EscData
    if "load_cell_weight" in topic:
        return Float32
    return None


reader = SequentialReader()
reader.open(
    StorageOptions(uri=BAG_PATH, storage_id="sqlite3"),
    ConverterOptions("cdr", "cdr")
)

t_rpm, rpm_front, rpm_back = [], [], []
t_odom, vel_mag, vy_list = [], [], []
x_list, y_list, z_list = [], [], []
t_load, load = [], []

start = None

# ---------------- READ BAG ----------------
while reader.has_next():
    topic, data, ts = reader.read_next()
    msg_type = get_msg_type(topic)
    if msg_type is None:
        continue

    msg = deserialize_message(data, msg_type)

    if start is None:
        start = ts
    t = (ts - start) * 1e-9

    if isinstance(msg, EscData):
        esc = msg.esc
        if len(esc) >= 4:
            f = (esc[0].speed + esc[1].speed) / 2
            b = (esc[2].speed + esc[3].speed) / 2
            t_rpm.append(t)
            rpm_front.append(f)
            rpm_back.append(b)

    elif isinstance(msg, Odometry):
        vx = msg.twist.twist.linear.x
        vy = msg.twist.twist.linear.y  # UP
        vz = msg.twist.twist.linear.z

        horiz = np.sqrt(vx**2 + vz**2)

        t_odom.append(t)
        vel_mag.append(horiz) 

        x_list.append(msg.pose.pose.position.x)
        y_list.append(msg.pose.pose.position.y)
        z_list.append(msg.pose.pose.position.z)

        vy_list.append(vy) # + = up

    elif isinstance(msg, Float32):
        t_load.append(t)
        load.append(msg.data)


# ---------------- ALIGN TO RPM TIME ----------------
t = np.array(t_rpm)
rpm_front = np.array(rpm_front)
rpm_back = np.array(rpm_back)
rpm_mean = 0.5 * (rpm_front + rpm_back)
rpm_diff = rpm_back - rpm_front

horiz_vel = np.interp(t, t_odom, vel_mag)
vert_vel = np.interp(t, t_odom, vy_list)
x = np.interp(t, t_odom, x_list)
y = np.interp(t, t_odom, y_list)
z = np.interp(t, t_odom, z_list)
load = np.interp(t, t_load, load)


# ---------------- SIMPLE THRESHOLDS (we will tune)
alpha_load = 0.30   # 30% from min toward max (tune this)
alpha_h_vel = 0.35
alpha_v_vel = 0.35
Lmin = load.min()
Lmax = load.max()
Hmin = 0
Hmax = horiz_vel.max()
Vmin = 0
Vmax_pos = abs(vert_vel).max()
Vmax_neg = -vert_vel.min()


LOAD_THRESH = Lmin + alpha_load * (Lmax - Lmin)
print("LOAD_THRESH:", LOAD_THRESH)
HVEL_LOW = Hmin + alpha_h_vel * (Hmax - Hmin)
print("H_Vel:", HVEL_LOW)
VVEL_THRESH_POS = Vmin + alpha_v_vel * (Vmax_pos - Vmin)
print("Positive V_Vel:", VVEL_THRESH_POS)
VVEL_THRESH_NEG = Vmin - alpha_v_vel * (Vmax_neg - Vmin)
print("Negative V_Vel:", VVEL_THRESH_NEG)

RPM_HIGH = np.percentile(rpm_mean, 80)
#LOAD_THRESH = np.percentile(load, 32)
#HVEL_LOW = np.percentile(horiz_vel, 50)
#VVEL_THRESH = np.percentile(np.abs(vert_vel), 30)

states = []
events = []
prev = None

for i in range(len(t)):

    hv = horiz_vel[i]
    vv = vert_vel[i]
    vv_mag = abs(vv)
    rm = rpm_mean[i]
    w = load[i]

    prev_w = load[i-1] if i > 0 else 0


    if w > LOAD_THRESH and prev_w <= LOAD_THRESH: #load is detected in negative direction
        l = "hook_event"
        print("Load Detected")
    else:
        l = None

    if w > LOAD_THRESH:
        s = "loaded" # hovering with load
        
        if vv > VVEL_THRESH_POS:
            s = "lifting"
        elif hv > HVEL_LOW:
            s = "moving_load"
    else:
        s = "unloaded" # hovering with no load

        if vv < VVEL_THRESH_NEG:
            s = "lowering"
        elif hv > HVEL_LOW:
            s = "moving_no_load"


    states.append(s)
    events.append(l)
    prev = s


color_map = {
    "moving_no_load": "green",
    "moving_load": "blue",
    "lowering": "orange",
    "lifting": "red",
    "unloaded": "gray",
    "loaded": "black", 
    "unknown": "black",
}


# ------------------------ PLOTS --------------------------
fig, axs = plt.subplots(5, 1, figsize=(14, 12), sharex=True)

for ax in axs:
    for i in range(len(t)-1):
        ax.axvspan(t[i], t[i+1],
                   color=color_map[states[i]],
                   alpha=0.07)

axs[0].plot(t, rpm_front, label="Front RPM")
axs[0].plot(t, rpm_back, label="Rear RPM")
axs[0].set_ylabel("RPM")
axs[0].legend()

#axs[1].plot(t, rpm_diff)
#axs[1].set_ylabel("Rear-Front RPM")

axs[1].plot(t, vert_vel)
axs[1].set_ylabel("Vertical speed (y)")
axs[1].axhline(VVEL_THRESH_POS, linestyle='--', linewidth=2, label='Positive Vertical velocity thresh')
axs[1].axhline(VVEL_THRESH_NEG, linestyle='-.', linewidth=2, label='Negative Vertical velocity thresh')
axs[1].legend()

axs[2].plot(t, horiz_vel)
axs[2].set_ylabel("Horizontal speed (x,z)")
axs[2].axhline(HVEL_LOW, linestyle='--', linewidth=2, label='Horizontal velocity thresh')
axs[2].legend()

axs[3].plot(t, load)
axs[3].set_ylabel("Load cell")
axs[3].axhline(LOAD_THRESH, linestyle='--', linewidth=2, label='Load thresh')
axs[3].legend()
# vertical line when hook catches
#plt.axvline(l, color='red', linestyle='--', label='Loaded')

axs[4].plot(t, z, label="Z")
axs[4].plot(t, x, label="X")
axs[4].plot(t, y, label="Y (UP)")
axs[4].legend()
axs[4].set_ylabel("Position")
axs[4].set_xlabel("Time (s)")

plt.tight_layout()
plt.show()
