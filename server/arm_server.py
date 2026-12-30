# -*- coding: utf-8 -*-
"""
Jetson Nano 机械臂服务端（Dofbot 控制 + 实时视频推流）

核心功能：
  1. TCP 视频推流：4 字节大端长度头 + JPEG 字节流稳定分帧发送；
  2. 增量 JSON 指令解析：累积缓冲区按完整对象解码，解决 TCP 粘包与半包；
  3. 手势动作映射：连续 3 帧一致确认防抖，驱动 Dofbot 舵机执行预置动作并回发状态；
  4. 手动关节控制：接收 jog / reset / stop 指令并执行关节角度硬限幅保护，同步回传运动状态。

运行位置：Jetson Nano（支持 python3 直接运行或板载 JupyterLab 执行）
"""

import json
import socket
import threading
import time

import cv2
from Arm_Lib import Arm_Device

# ==================== 可调参数 ====================
PORT = 1234                # 与客户端 config.py 里的 SERVER_PORT 一致

# Dofbot 舵机角度：ID1~4 范围 0~180，ID5 范围 0~270，ID6 是夹爪 0~180
BASE_CENTER = 90           # 底座朝正前方
MOVE_TIME = 500            # 舵机转动耗时（毫秒），越大越慢越稳

# ---- 手动控制（客户端按钮驱动机械臂）----
# 各舵机的角度范围，超出会被截断，防止指令把舵机顶到极限
JOINT_LIMIT = {1: (0, 180), 2: (0, 180), 3: (0, 180),
               4: (0, 180), 5: (0, 270), 6: (0, 180)}
JOINT_NAME = {1: "底座", 2: "大臂", 3: "小臂",
              4: "手腕旋转", 5: "手腕俯仰", 6: "夹爪"}

# ---- 手势动作（客户端 YOLO 识别出手势后驱动机械臂）----
ENABLE_GESTURE_ACTION = True
GESTURE_CONFIRM_FRAMES = 3    # 连续几帧识别到同一手势才触发（防抖）
# 类别 id -> 手势名，顺序必须和 gesture/dataset/data.yaml 里的 names 完全一致，
# 否则会把「点赞」认成别的动作
GESTURE_NAMES = {0: "thumbs_up", 1: "ok", 2: "pray",
                 3: "heart_single", 4: "five"}
# 手势名 -> 中文描述，只用于界面和日志提示
GESTURE_LABEL = {"thumbs_up": "点赞", "ok": "OK", "pray": "祈祷",
                 "heart_single": "单手比心", "five": "数字5"}

# 预置动作角度：数值来自对实物的实测标定。
# 注意：换臂或重新调零之后这些角度要对着实物重新标定，否则会撞限位
LOOK_AT = [90, 164, 18, 0, 90, 90]
P_PRAYER = [90, 90, 0, 180, 90, 180]
P_HEART_SINGLE = [90, 0, 180, 0, 90, 90]
# ================================================

# 创建服务端套接字
server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # 重启后能立刻复用端口
server_socket.bind(('0.0.0.0', PORT))
server_socket.listen(4)
print("等待客户端连接...")

client_socket, client_address = server_socket.accept()
client_socket.settimeout(1.0)   # 让接收线程每秒醒一次，好检查是否该退出
print("客户端 %s 已连接." % (client_address,))

# 创建摄像头对象
cap = cv2.VideoCapture(0)

arm = Arm_Device()
time.sleep(0.2)

# 共享状态：接收线程写，发送线程读
state = {"running": True}

# 视频帧和文本消息走同一个 socket，必须加锁串行发送，
# 否则两条消息的字节互相插队，客户端解析就错位了
send_lock = threading.Lock()
# 手势动作线程和接收线程（手动控制）都会驱动舵机，避免同时下发指令
arm_lock = threading.Lock()
# 手动控制的基准角度：启动时读一次实际角度，之后按增量累加
joint_angles = {}

# 手势防抖状态：同一手势要连续出现 GESTURE_CONFIRM_FRAMES 帧才触发，
# 触发后要等手势变了才会再触发（手一直比着不会不停重复动作）
gesture_state = {"name": None, "count": 0, "fired": False}
# 手势动作正在执行标志：一个动作要跑好几秒，期间不再接受新的手势触发
gesture_busy = {"flag": False}


def read_joint_angles():
    """读一遍六个舵机的当前角度"""
    angles = {}
    for i in range(1, 7):
        try:
            a = arm.Arm_serial_servo_read(i)
        except Exception:
            a = -1
        if not isinstance(a, int) or a < 0:
            a = BASE_CENTER      # 读不到就按中位算
        angles[i] = a
    return angles


def send_text(msg):
    """
    向客户端回发一条文本消息：4 字节大端长度头 + UTF-8 文本。
    客户端会先看数据是不是 JPEG（JPEG 以 0xFF 0xD8 开头），
    不是 JPEG 就当成机械臂状态消息处理。
    """
    data = msg.encode("utf-8")
    with send_lock:
        client_socket.sendall(len(data).to_bytes(4, byteorder='big'))
        client_socket.sendall(data)


def handle_manual_command(obj):
    """处理客户端按钮发来的手动控制指令"""
    cmd = obj.get("cmd")

    if cmd == "jog":
        # 单个关节转动 delta 度（客户端每点一次方向按钮发一条）
        joint = int(obj.get("joint", 1))
        delta = int(obj.get("delta", 0))
        if joint not in JOINT_LIMIT:
            return
        lo, hi = JOINT_LIMIT[joint]
        target = max(lo, min(hi, joint_angles.get(joint, BASE_CENTER) + delta))
        joint_angles[joint] = target
        print("[手动] %s -> %d 度" % (JOINT_NAME[joint], target))
        send_text("MOVING|%s 转到 %d 度" % (JOINT_NAME[joint], target))
        with arm_lock:
            arm.Arm_serial_servo_write(joint, target, MOVE_TIME)
        send_text("IDLE")

    elif cmd == "reset":
        # 六个舵机全部回中
        send_text("MOVING|全部舵机归中")
        with arm_lock:
            arm_reset()
            joint_angles.update({i: BASE_CENTER for i in range(1, 7)})
        send_text("IDLE")

    elif cmd == "stop":
        # 结束运动：让舵机立刻停在当前记录的角度上
        with arm_lock:
            for i in range(1, 7):
                arm.Arm_serial_servo_write(i, joint_angles.get(i, BASE_CENTER), 0)
        send_text("IDLE")


def arm_reset():
    """六个舵机全部回到中间位置"""
    for i in range(1, 7):
        arm.Arm_serial_servo_write(i, BASE_CENTER, MOVE_TIME)
        time.sleep(0.1)


def pick_gesture(targets):
    """从一帧的目标里挑出置信度最高的那个，返回手势名；没识别到返回 None"""
    top = None
    for t in targets:
        if top is None or t["conf"] > top["conf"]:
            top = t
    if top is None:
        return None
    return GESTURE_NAMES.get(int(top["cls"]))


def feed_gesture(targets):
    """
    每收到一帧坐标调用一次：统计连续帧数，够了就启动一次手势动作。
    """
    if not ENABLE_GESTURE_ACTION or gesture_busy["flag"]:
        return

    name = pick_gesture(targets)

    if name != gesture_state["name"]:
        # 换手势了（或这一帧没识别到），重新计数并解锁
        gesture_state["name"] = name
        gesture_state["count"] = 0
        gesture_state["fired"] = False

    if name is None:
        return

    gesture_state["count"] += 1
    if gesture_state["count"] >= GESTURE_CONFIRM_FRAMES and not gesture_state["fired"]:
        gesture_state["fired"] = True
        start_gesture_action(name)


def start_gesture_action(name):
    """开一个线程跑动作，避免把接收线程卡住好几秒"""
    gesture_busy["flag"] = True
    tid = threading.Thread(target=run_gesture_action, args=(name,))
    tid.setDaemon(True)
    tid.start()


def run_gesture_action(name):
    """执行一次手势动作，并把「运动/静止」状态回发给客户端"""
    label = GESTURE_LABEL.get(name, name)
    print("[手势] 识别到 %s，执行对应动作" % label)
    send_text("MOVING|手势 %s" % label)
    try:
        with arm_lock:
            gesture_action(name)
        # 动作改过舵机角度，同步一次实际值，免得接着手动控制时舵机跳
        joint_angles.update(read_joint_angles())
        send_text("DONE")
    except Exception as e:
        print("手势动作出错: %s" % e)
        send_text("IDLE")
    finally:
        gesture_busy["flag"] = False


def gesture_action(name):
    """
    手势对应的机械臂动作。
    这些角度都是实测标定出来的，换臂或重新调零后要重新标定。
    """
    if name == "pray":
        # 祈祷：摆出合十姿态，做完回待机位
        arm.Arm_serial_servo_write6_array(P_PRAYER, 1000)
        time.sleep(1.5)
        arm.Arm_serial_servo_write6_array(LOOK_AT, 1000)
        time.sleep(1.0)

    elif name == "thumbs_up":
        # 点赞：夹爪开合两下
        for _ in range(2):
            arm.Arm_serial_servo_write(6, 180, 500)
            time.sleep(0.5)
            arm.Arm_serial_servo_write(6, 90, 500)
            time.sleep(0.5)

    elif name == "ok":
        # OK：手腕小幅摆动两下
        for _ in range(2):
            arm.Arm_serial_servo_write(4, 10, 300)
            time.sleep(0.3)
            arm.Arm_serial_servo_write(4, 0, 300)
            time.sleep(0.3)

    elif name == "heart_single":
        # 单手比心：先张开夹爪，再摆成比心姿态
        arm.Arm_serial_servo_write6_array([90, 90, 90, 90, 90, 30], 800)
        time.sleep(1.5)
        arm.Arm_serial_servo_write6_array([90, 90, 90, 90, 90, 90], 800)
        time.sleep(1.0)
        arm.Arm_serial_servo_write6_array(P_HEART_SINGLE, 1000)
        time.sleep(1.0)

    elif name == "five":
        # 数字5：回待机位
        arm.Arm_serial_servo_write6_array(LOOK_AT, 1000)
        time.sleep(0.5)


def send_video_stream():
    """发送视频流：4 字节大端长度头 + JPEG（沿用原框架的协议）"""
    while state["running"]:
        ret, frame = cap.read()
        if not ret:
            print("打开失败")
            break

        # 将图像压缩为 JPEG 格式
        ret, jpeg = cv2.imencode('.jpg', frame)
        if not ret:
            continue

        data = jpeg.tobytes()

        try:
            # 先发送数据的长度，再发送视频数据
            # 加锁：接收线程可能同时在下发文本消息，不串行会让客户端解析错位
            with send_lock:
                client_socket.sendall(len(data).to_bytes(4, byteorder='big'))
                client_socket.sendall(data)
        except OSError as e:
            print("发送视频流失败: %s" % e)
            break

        # 每秒发送一定帧数，避免过多数据累积
        time.sleep(0.1)

    state["running"] = False


def handle_control_commands():
    """
    接收客户端回传的坐标。

    原框架是 recv(1024) 后直接和 "move_forward" 这类字符串做全等比较，
    对 JSON 不适用：一次 recv 可能只拿到半个 JSON，也可能一次拿到好几个。
    所以这里改成「缓冲区累积 + 边收边解析」。
    """
    decoder = json.JSONDecoder()
    buf = ""

    while state["running"]:
        try:
            data = client_socket.recv(1024)
        except socket.timeout:
            continue        # 这一秒没数据，继续等
        except OSError as e:
            print("接收坐标出错: %s" % e)
            break

        if not data:
            print("客户端已断开")
            break

        buf += data.decode("utf-8", "ignore")

        # 尽量把缓冲区里完整的 JSON 对象都切出来
        while True:
            text = buf.lstrip()
            if not text:
                buf = ""
                break
            try:
                obj, idx = decoder.raw_decode(text)
            except ValueError:
                buf = text   # 数据还不完整，等下一批
                break
            buf = text[idx:]
            if "cmd" in obj:
                # 客户端按钮发来的手动控制指令
                handle_manual_command(obj)
            elif "targets" in obj:
                # 每帧都喂一次，由它自己统计连续帧数决定要不要动手
                feed_gesture(obj["targets"])
                print("收到坐标: %s" % obj)

        # 防止异常数据把缓冲区撑爆
        if len(buf) > 65536:
            buf = buf[-4096:]

    state["running"] = False


# 启动时读一次舵机角度，作为手动控制的基准
joint_angles.update(read_joint_angles())
print("启动时舵机角度: %s" % joint_angles)

if ENABLE_GESTURE_ACTION:
    print("手势动作已启用：连续 %d 帧识别到同一手势才触发，可触发的手势 %s"
          % (GESTURE_CONFIRM_FRAMES, list(GESTURE_LABEL.values())))

# 在一个线程中同时发送视频流和处理控制命令
video_thread = threading.Thread(target=send_video_stream)
control_thread = threading.Thread(target=handle_control_commands)
video_thread.start()
control_thread.start()

# 卡住主线程，方便用 JupyterLab 工具栏的 ■ 中断
try:
    while video_thread.is_alive() or control_thread.is_alive():
        video_thread.join(0.5)
        control_thread.join(0.5)
except KeyboardInterrupt:
    print("收到中断，正在停止...")
    state["running"] = False
    video_thread.join(5)
    control_thread.join(5)
finally:
    cap.release()
    client_socket.close()
    server_socket.close()
    print("服务端已停止")
