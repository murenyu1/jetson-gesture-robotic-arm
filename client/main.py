# -*- coding: utf-8 -*-
# 成员 C 教学注释：本文件负责上位机界面、工作线程调度、结果回传与手动交互。
# 每个有效代码行前都有【作用】与【原因】；空行、旧注释和原有文档字符串保留。
# self 表示当前对象；def 定义函数；槽函数是信号触发后调用的处理函数。
# QThread.start 启动后台 run；send_command 由 GUI 调用时仍在 GUI 线程发送。
# 教学注释说明现有实现和边界，不表示这些边界问题已经修复。
"""
客户端主程序（Qt 上位机界面）

功能：
1. 连接机械臂（服务端），接收视频流
2. 对视频流做 Yolov5 目标检测
3. 把检测到的目标坐标回传给服务端
4. 在界面上显示视频、检测结果和运行状态
"""

# 【作用】导入 sys，获取启动参数并返回程序退出码。
# 【原因】Qt 应用要接收命令行参数，退出时也需要把事件循环的结果交给系统。
import sys
# 【作用】导入 json，用于把检测结果和手动命令转换为 JSON 文本。
# 【原因】客户端与现有服务端采用 JSON 约定，不能直接发送 Python 字典。
import json
# 【作用】导入 socket，后面识别网络超时异常。
# 【原因】只捕获超时继续等待，与连接断开等真正的运行错误分开处理。
import socket

# 【作用】导入 OpenCV，提供图片解码、缩放、颜色转换和画框。
# 【原因】网络收到的是 JPEG 字节，推理和显示需要图像数组。
import cv2
# 【作用】导入 NumPy 并简称 np，把负载字节解释成数组。
# 【原因】cv2.imdecode 接收字节数组，不能直接把普通 bytes 当作解码输入。
import numpy as np
# 【作用】导入 Qt 控件、核心机制和图像相关类。
# 【原因】QtWidgets 建界面，QtCore 提供线程与信号，QtGui 负责 QImage 和 QPixmap。
from PyQt5 import QtWidgets, QtCore, QtGui

# 【作用】从配置模块导入地址、端口和处理图像尺寸，开始括号内的多行导入。
# 【原因】集中管理参数，界面与后台使用同一组连接和尺寸配置。
from config import (SERVER_HOST, SERVER_PORT, FRAME_WIDTH, FRAME_HEIGHT,
                    # 【作用】继续导入回传格式和手动步长，并结束多行导入。
                    # 【原因】格式决定序列化方式，步长决定按钮每次发多少角度增量；括号允许换行。
                    COORD_FORMAT, MANUAL_STEP)
# 【作用】导入客户端通信封装类 TcpClient。
# 【原因】后台调用其连接、收包、发送方法，不重复实现底层 socket 操作。
from tcp_client import TcpClient
# 【作用】导入成员 B 的推理封装 YoloDetector。
# 【原因】成员 C 负责接入和调度这个接口，模型训练与内部检测封装属于协作模块。
from yolo_detector import YoloDetector


# 【作用】定义将 OpenCV 图像转成 Qt 图像的辅助函数。
# 【原因】推理使用 NumPy 数组，界面需要 QImage，转换集中到一处便于理解和复用。
def numpy_to_qimage(frame):
    """把 OpenCV 的 BGR 图像转换成 Qt 的 QImage"""
    # 【作用】将 OpenCV 的 BGR 通道顺序转换成 RGB。
    # 【原因】后面使用 Format_RGB888；不转换会导致显示颜色不正确。
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # 【作用】取图像数组的高、宽和通道数。
    # 【原因】NumPy 图像维度按高、宽、通道排列，QImage 构造需要这些尺寸。
    h, w, ch = rgb.shape
    # 【作用】计算一行图像所占的字节数。
    # 【原因】当前 RGB 图像每通道为一字节，行跨度是宽度乘通道数，供 QImage 正确定位各行。
    bytes_per_line = ch * w
    # 【作用】用 RGB 数组的内存、尺寸和行跨度构造 QImage。
    # 【原因】显式给出 Format_RGB888，Qt 才知道怎样解释这些像素；此时依赖 NumPy 的内存。
    qimg = QtGui.QImage(rgb.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
    # 【作用】返回 QImage 的数据副本。
    # 【原因】局部 rgb 数组会离开函数，copy 让返回图像拥有独立内存，避免继续依赖临时数组。
    return qimg.copy()


# 【作用】定义继承 QThread 的后台工作线程类。
# 【原因】将持续收包与推理安排在后台，避免占住 GUI 事件循环；覆盖 run 定义后台任务。
class WorkerThread(QtCore.QThread):
    """后台工作线程：负责通信 + 检测，避免阻塞界面"""

    # 【作用】声明携带图像对象的帧信号。
    # 【原因】NumPy 数组用 object 传递，主窗口收到信号后才在主线程更新画面。
    frame_signal = QtCore.pyqtSignal(object)   # 一帧解码后的图像（numpy 数组）
    # 【作用】声明携带检测结果字符串的信号。
    # 【原因】后台只产生结果，具体 QLabel 更新交由主线程的 on_result 完成。
    result_signal = QtCore.pyqtSignal(str)     # 检测结果文本
    # 【作用】声明携带连接和运行状态字符串的信号。
    # 【原因】后台建立或关闭连接时，用信号通知界面，避免直接跨线程操作控件。
    status_signal = QtCore.pyqtSignal(str)     # 状态信息
    # 【作用】声明携带错误文本的信号。
    # 【原因】后台异常需要交给主窗口展示，并恢复相应按钮状态。
    error_signal = QtCore.pyqtSignal(str)      # 错误信息
    # 【作用】声明携带机械臂状态文本的信号。
    # 【原因】把服务端动作消息与客户端连接状态分开，避免两个状态标签混用。
    arm_signal = QtCore.pyqtSignal(str)        # 服务端发来的机械臂动作/状态消息

    # JPEG 文件头，用来区分「视频帧」和「服务端发来的文本消息」
    # 【作用】保存 JPEG 的两个起始字节 FF D8。
    # 【原因】服务端负载可能是图片或文本，收完整后用这个标记做简单类型判断。
    JPEG_MAGIC = b"\xff\xd8"

    # 画检测框用的颜色（BGR），按类别号取，方便一眼看出是哪个手势
    # 【作用】开始定义按类别号索引的检测框颜色列表。
    # 【原因】不同手势使用不同颜色，便于操作员观察识别结果和误检。
    CLASS_COLORS = [
        # 【作用】列出五组 OpenCV 的 BGR 颜色值。
        # 【原因】顺序与类别编号取色相对应，颜色只用于显示，不决定机械臂执行动作。
        (0, 200, 0), (230, 120, 0), (0, 140, 255), (200, 0, 200), (0, 220, 220),
    # 【作用】结束颜色列表。
    # 【原因】方括号必须成对，分行书写可以清楚列出整组颜色。
    ]

    # 【作用】定义线程对象构造函数，接收检测器和连接参数。
    # 【原因】检测器由主窗口先加载，再传给后台使用，避免每帧重复加载模型。
    def __init__(self, detector, host, port):
        # 【作用】调用 QThread 父类构造函数。
        # 【原因】super 初始化 Qt 的线程对象和信号机制，否则继承的线程功能不能正常工作。
        super().__init__()
        # 【作用】保存传入的检测器到当前线程对象。
        # 【原因】run 中持续处理视频时，需要访问同一个已加载模型。
        self.detector = detector
        # 【作用】为本工作线程创建 TCP 客户端对象。
        # 【原因】后台负责连接与接收，界面手动发送也通过这个对象共享同一 socket。
        self.client = TcpClient(host, port)
        # 【作用】把运行标志初始设为 False。
        # 【原因】创建线程对象还不等于启动任务，run 开始时再设置为运行状态。
        self._running = False

    # 【作用】定义 QThread 的后台执行入口 run。
    # 【原因】worker.start 会安排它在线程中运行，直接调用 run 则不会自动切换到后台。
    def run(self):
        """线程主循环"""
        # 【作用】将运行标志设为 True。
        # 【原因】后面的 while 根据此标志持续工作，stop 会将它设回 False 请求退出。
        self._running = True
        # 【作用】开始整个连接与处理流程的异常保护。
        # 【原因】连接、推理、发送等可能失败，需要统一报告错误并最终清理连接。
        try:
            # 【作用】发送包含目标地址和端口的连接提示。
            # 【原因】emit 触发 Qt 信号，让主窗口展示正在尝试连接的位置。
            self.status_signal.emit("正在连接服务端 %s:%d ..." % (self.client.host, self.client.port))
            # 【作用】建立与机械臂的 TCP 连接。
            # 【原因】收取视频前必须连接；操作在后台执行，但成功不等于应用协议已确认。
            self.client.connect()
            # 【作用】发送已连接的状态提示。
            # 【原因】向操作员报告 socket 连接完成，随后才开始接收和处理服务端负载。
            self.status_signal.emit("已连接，开始接收视频流")

            # 【作用】在运行标志为 True 时循环处理消息。
            # 【原因】持续视频需要不断收包，而退出请求只需改变这个循环条件。
            while self._running:
                # 【作用】单独保护一次收包操作。
                # 【原因】可以针对 socket.timeout 继续等待，其他异常仍由外层处理。
                try:
                    # 1. 接收一帧数据
                    # 【作用】按长度头协议读取一份完整负载。
                    # 【原因】recv_frame 返回的可能是 JPEG 或状态文本，单次 socket.recv 不能替代完整收包。
                    payload = self.client.recv_frame()
                # 【作用】捕获网络读取超时。
                # 【原因】超时并不总是断线，可以让循环重新检查退出标志；半包超时后缓冲不保留仍是现有限制。
                except socket.timeout:
                    # 超时只是没收到数据，继续循环（顺便检查是否要停止）
                    # 【作用】超时后回到循环起点。
                    # 【原因】在下一轮重新检查 _running；若此前已读取部分消息，直接重新收头可能错位，当前尚未修复。
                    continue

                # 2. 不是 JPEG，就是服务端发来的机械臂状态消息
                # 【作用】判断负载是否不是 JPEG 起始格式。
                # 【原因】同一连接混合发送视频与文本，需要先分流；这里其他类型都按状态文本处理。
                if not payload.startswith(self.JPEG_MAGIC):
                    # 【作用】以 UTF-8 解码文本并发出机械臂信号。
                    # 【原因】界面可按 MOVING、IDLE、DONE 更新状态；ignore 会跳过非法字节而不是报解码异常。
                    self.arm_signal.emit(payload.decode("utf-8", "ignore"))
                    # 【作用】文本处理完后开始下一轮。
                    # 【原因】状态消息不应交给图像解码和模型推理，否则类型不匹配。
                    continue

                # 3. 解码成图像
                # 【作用】开始把压缩 JPEG 负载解码成 OpenCV 图像。
                # 【原因】网络字节不能直接做检测，需要恢复像素数组。
                frame = cv2.imdecode(
                    # 【作用】把负载视为 uint8 数组，并要求按彩色方式解码。
                    # 【原因】JPEG 编码数据按字节解释，IMREAD_COLOR 得到常规 BGR 三通道图像。
                    np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR
                # 【作用】结束 imdecode 的多行调用。
                # 【原因】括号内换行列出参数后，需要匹配右括号，得到上面的 frame 结果。
                )
                # 【作用】检查解码结果是否为空。
                # 【原因】损坏或格式错误的图片可能解码失败，不能把 None 继续送给 resize 和模型。
                if frame is None:
                    # 【作用】丢弃当前无法解码的负载，继续下一轮。
                    # 【原因】不让单份无效图片直接参与检测；这里也没有回传该帧结果。
                    continue

                # 4. 缩放到显示尺寸
                # 【作用】把解码后的画面缩放到配置宽高。
                # 【原因】检测框和回传坐标基于同一处理图像；此处不保证服务端原始分辨率也是这个尺寸。
                frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

                # 5. Yolov5 检测，同时拿到检测框和中心点坐标
                # 【作用】调用检测器，对当前帧推理一次。
                # 【原因】模型接口内部负责 BGR 到 RGB 转换；这里一次检测同时供回传和画框使用。
                dets = self.detector.detect(frame)
                # 【作用】把检测框列表转换为中心点、置信度和类别列表。
                # 【原因】to_targets 仅整理 dets，不再次推理，避免同一帧重复计算。
                targets = YoloDetector.to_targets(dets)

                # 6. 回传坐标给服务端
                # 【作用】按配置将目标列表转换为发送文本。
                # 【原因】网络不能直接发送列表；当前联调应使用 JSON，因为服务端未实现 CSV 解析。
                coord_str = self._format_coords(targets)
                # 【作用】通过 TCP 客户端回传结果。
                # 【原因】让服务端知道当前检测；该调用与界面手动发送共用发送锁。
                self.client.send(coord_str)

                # 7. 通过信号更新界面（画面上画出检测框，方便肉眼确认有没有误检）
                # 【作用】在同一检测结果上画框，并通过帧信号发送给界面。
                # 【原因】后台负责图像处理，主线程负责显示；画框没有再运行一次模型。
                self.frame_signal.emit(self._draw_boxes(frame, dets))
                # 【作用】将实际回传文本发送给结果显示槽。
                # 【原因】操作员看到的文本对应本帧发送内容，便于联调核对字段。
                self.result_signal.emit(coord_str)

        # 【作用】捕获外层流程发生的普通异常，并保存为 e。
        # 【原因】异常后结束当前后台流程，由错误信号通知主窗口，不在此自动重连。
        except Exception as e:
            # 【作用】将异常描述格式化为错误信号。
            # 【原因】后台不能直接弹 GUI 对话框，通过主线程槽函数显示更明确。
            self.error_signal.emit("运行出错：%s" % e)
        # 【作用】声明无论正常退出或异常都要执行的清理块。
        # 【原因】网络连接需要统一释放，不能只在无错误路径关闭。
        finally:
            # 【作用】关闭 TCP 客户端连接。
            # 【原因】释放 socket 资源；此处未显式发送机械臂 stop 指令。
            self.client.close()
            # 【作用】向主窗口报告客户端已断开连接。
            # 【原因】让界面知道会话结束；状态信号本身只更新文字，不统一管理全部按钮。
            self.status_signal.emit("已断开连接")

    # 【作用】定义供手动面板调用的控制发送入口。
    # 【原因】手动按钮与后台检测共用同一个 TcpClient，保持一条通信连接。
    def send_command(self, obj):
        """
        给服务端发一条控制指令（手动控制面板调用）。
        和坐标回传共用同一个 socket，TcpClient.send 里有锁保证不串包
        """
        # 【作用】同时检查运行标志和 socket 对象存在性。
        # 【原因】减少未运行时的发送，但 is_connected 不是握手或在线检测，不能保证对端仍可用。
        if self._running and self.client.is_connected():
            # 【作用】将指令字典序列化为 JSON，并通过共享发送函数发送。
            # 【原因】服务端按 JSON 解析 cmd；该函数从界面调用时，发送动作仍在界面线程执行。
            self.client.send(json.dumps(obj))

    # 【作用】定义请求后台停止的方法。
    # 【原因】调用者通过标志通知退出，不强行终止正在执行的 socket 或模型调用。
    def stop(self):
        """请求线程停止"""
        # 【作用】把运行标志设为 False。
        # 【原因】下一次检查 while 条件时退出；不能立即解除 recv 阻塞，也不会停止机械臂动作。
        self._running = False

    # 【作用】定义检测结果序列化方法，接收 targets 列表。
    # 【原因】将业务结果与网络发送分开，便于解释协议和切换客户端输出格式。
    def _format_coords(self, targets):
        """把目标列表格式化成要发送的字符串"""
        # 【作用】判断配置是否选择 JSON 格式。
        # 【原因】本项目现有服务端只接收 JSON，因此这是正常联调应采用的分支。
        if COORD_FORMAT == "json":
            # 【作用】把目标列表包在 targets 字段中并转成 JSON 字符串。
            # 【原因】服务端用字段区分结果与手动命令；没有目标时也会发送空列表。
            return json.dumps({"targets": targets})
        # 【作用】处理配置不是 json 的情况。
        # 【原因】原实现将所有其他取值都走 CSV 分支，未进一步校验配置是否合法。
        else:
            # csv 格式："x,y,conf,cls; x,y,conf,cls; ..."
            # 【作用】开始列表推导式，为每个目标生成一段 CSV 文本。
            # 【原因】先逐目标序列化，再合并，可以兼容一帧多个检测结果的客户端输出。
            parts = [
                # 【作用】按 x、y、conf、cls 的顺序格式化一个目标。
                # 【原因】两端若使用 CSV 必须约定字段顺序；当前服务端未接入这个格式。
                "%s,%s,%s,%s" % (t["x"], t["y"], t["conf"], t["cls"])
                # 【作用】遍历 targets，把每个目标绑定到 t。
                # 【原因】列表推导式的这一行决定上面的格式化表达式为每个目标执行一次。
                for t in targets
            # 【作用】结束列表推导式，得到字符串列表 parts。
            # 【原因】方括号收束完整表达式；无目标时列表为空。
            ]
            # 【作用】用分号和空格连接各目标字符串并返回。
            # 【原因】使客户端 CSV 输出能区分多个目标；该格式仍不能直接被当前服务端处理。
            return "; ".join(parts)

    # 【作用】定义在图像上绘制检测框和标签的方法。
    # 【原因】把显示效果与检测本身分开，画框用于人工观察而非提高识别准确率。
    def _draw_boxes(self, frame, dets):
        """在画面上画出检测框和类别名，方便肉眼确认识别 / 误检"""
        # 【作用】读取模型保存的类别名称映射。
        # 【原因】图中文字采用模型类别语义，避免在界面重复写一套可能不一致的名称。
        names = self.detector.model.names
        # 【作用】遍历每个检测，并拆出两个角点、置信度和类别。
        # 【原因】推理接口每行有六个值，分开变量后便于画框和写标签。
        for x1, y1, x2, y2, conf, cls in dets:
            # 【作用】将类别转换成 Python 整数。
            # 【原因】检测数组可能把类别存为浮点数，列表索引和名称查找需要整数编号。
            cls = int(cls)
            # 【作用】按类别号取颜色，并用取模避免越界。
            # 【原因】显示颜色列表长度固定；取模只保护显示索引，不验证手势语义是否匹配。
            color = self.CLASS_COLORS[cls % len(self.CLASS_COLORS)]
            # 【作用】把左上角像素坐标转为整数二元组。
            # 【原因】OpenCV 绘图位置使用整数坐标，模型输出可能带小数。
            p1 = (int(x1), int(y1))
            # 【作用】把右下角像素坐标转为整数二元组。
            # 【原因】框的两个角点都需转成绘图接口可接受的位置格式。
            p2 = (int(x2), int(y2))
            # 【作用】原地绘制线宽为 2 的矩形框。
            # 【原因】frame 同时作为显示图像，直接画在其上即可，检测结果此前已产生。
            cv2.rectangle(frame, p1, p2, color, 2)
            # 【作用】生成类别名称和保留两位小数的置信度标签。
            # 【原因】names.get 在名称缺失时显示编号，便于排查；当前写法要求 names 支持字典式 get。
            label = "%s %.2f" % (names.get(cls, str(cls)), float(conf))
            # 【作用】开始绘制标签文字，位置在框左上角上方并限制最小纵坐标。
            # 【原因】避免文字基线过靠近图像顶部，max 选择较大的位置值以提高可见性。
            cv2.putText(frame, label, (p1[0], max(p1[1] - 6, 12)),
                        # 【作用】指定字体、字体比例 0.6、类别颜色和线宽 2，结束文字绘制调用。
                        # 【原因】参数决定显示样式，这个 0.6 是文字大小，不是检测置信度阈值。
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        # 【作用】返回已经画好框的图像。
        # 【原因】调用者通过 frame_signal 把这个数组交给主窗口显示。
        return frame


# 【作用】定义继承 QMainWindow 的主窗口类。
# 【原因】成员 C 把界面和交互集中于窗口对象，借用 Qt 的窗口生命周期机制。
class MainWindow(QtWidgets.QMainWindow):
    """上位机主窗口"""

    # 【作用】定义主窗口构造函数。
    # 【原因】创建 MainWindow 时按顺序初始化状态、控件和模型接口。
    def __init__(self):
        # 【作用】调用 QMainWindow 的父类构造。
        # 【原因】让 Qt 原生窗口对象先完成初始化，才能设置标题和中央控件。
        super().__init__()
        # 【作用】设置窗口标题。
        # 【原因】让操作员知道当前打开的是机械臂检测上位机，不影响模型类别或通信协议。
        self.setWindowTitle("机械臂目标检测上位机")
        # 【作用】设置窗口初始大小为 1040×700。
        # 【原因】为视频、侧面控制和底部状态预留空间；resize 不是禁止用户调整大小。
        self.resize(1040, 700)

        # 【作用】把检测器初始设为 None。
        # 【原因】加载失败时仍保持未加载状态，on_connect 可据此拒绝开始检测。
        self.detector = None   # 检测器
        # 【作用】把后台线程初始设为 None。
        # 【原因】窗口创建时任务还没开始，发送和停止之前需要检查线程是否存在。
        self.worker = None     # 工作线程
        # 【作用】创建手动按钮列表。
        # 【原因】所有点动、复位和结束运动按钮加入这里，统一启用或禁用。
        self.ctrl_buttons = [] # 手动控制面板上的所有按钮

        # 【作用】先构建界面。
        # 【原因】模型加载时需要使用状态标签和错误对话框，所以控件必须先存在。
        self._build_ui()
        # 【作用】接着加载检测器。
        # 【原因】连接视频前应准备好推理接口；当前加载在主线程，可能暂时影响界面响应。
        self._load_detector()

    # 【作用】定义创建界面控件和布局的方法。
    # 【原因】将 UI 组装从构造函数拆出，便于阅读和维护；这里直接用代码建界面。
    def _build_ui(self):
        """构建界面"""
        # 【作用】创建中央普通控件容器。
        # 【原因】QMainWindow 使用 centralWidget 承载主要界面内容。
        central = QtWidgets.QWidget()
        # 【作用】把该容器设为窗口的中央控件。
        # 【原因】否则后面的布局和子控件无法作为主窗口主体正常显示。
        self.setCentralWidget(central)
        # 【作用】创建并安装垂直布局到中央容器。
        # 【原因】主界面从上到下安排画面区域、结果、状态和按钮，不手工计算绝对位置。
        layout = QtWidgets.QVBoxLayout(central)

        # 上半部分：左边视频画面，右边手动控制面板
        # 【作用】创建上半部分的水平布局。
        # 【原因】视频和手动面板需要左右排列，与外层垂直布局嵌套使用。
        top = QtWidgets.QHBoxLayout()

        # 【作用】创建带初始文字的视频 QLabel。
        # 【原因】连接前用文字占位，连接后同一标签通过 setPixmap 显示视频。
        self.video_label = QtWidgets.QLabel("视频画面")
        # 【作用】把视频标签最小尺寸设为处理图像尺寸。
        # 【原因】避免窗口布局把图像区域挤得过小，这不等于锁死显示大小。
        self.video_label.setMinimumSize(FRAME_WIDTH, FRAME_HEIGHT)
        # 【作用】设置视频内容在标签中居中。
        # 【原因】按比例缩放时可能留下边缘空白，居中让画面位置更直观。
        self.video_label.setAlignment(QtCore.Qt.AlignCenter)
        # 【作用】设置深色背景和灰色文字。
        # 【原因】让未收流的占位区域与实际图像容易区分；样式只影响显示。
        self.video_label.setStyleSheet("background-color: #222; color: #888;")
        # 【作用】将视频标签加入水平布局。
        # 【原因】使画面区域参与 Qt 的自动排版，而不是仅创建对象不显示。
        top.addWidget(self.video_label)

        # 【作用】创建手动控制面板并加入视频右侧。
        # 【原因】调用独立方法复用面板构建过程，主界面保持清晰。
        top.addWidget(self._build_ctrl_panel())
        # 【作用】将左右布局加入外层垂直布局。
        # 【原因】把上半区域作为整体放进主窗口，从而与下方状态依次排列。
        layout.addLayout(top)

        # 检测结果
        # 【作用】创建显示检测结果的文字标签。
        # 【原因】初始化为暂无，连接后 on_result 显示实际发送的结果文本。
        self.result_label = QtWidgets.QLabel("检测结果：暂无")
        # 【作用】允许鼠标选中结果文字。
        # 【原因】便于复制 JSON 到日志或说明材料中，辅助联调检查。
        self.result_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        # 【作用】将结果标签加入主布局。
        # 【原因】把识别输出放在画面下，便于对照图像理解字段。
        layout.addWidget(self.result_label)

        # 机械臂状态（PPT 要求：显示机械臂相应的操作动作、运动/静止）
        # 【作用】创建机械臂状态标签，默认显示静止。
        # 【原因】这是界面初始提示，未连接时不能当作设备已测得静止。
        self.arm_label = QtWidgets.QLabel("机械臂状态：静止")
        # 【作用】将机械臂状态标签加入主布局。
        # 【原因】动作状态与识别结果分开显示，操作员能观察服务端反馈。
        layout.addWidget(self.arm_label)

        # 状态栏
        # 【作用】创建客户端运行状态标签，默认显示未连接。
        # 【原因】用来报告模型加载、连接、停止和错误，避免与机械臂动作状态混淆。
        self.status_label = QtWidgets.QLabel("状态：未连接")
        # 【作用】将客户端状态标签加入主布局。
        # 【原因】使运行反馈保持在主窗口内可见，便于定位断线或加载问题。
        layout.addWidget(self.status_label)

        # 按钮行
        # 【作用】创建底部按钮的水平布局。
        # 【原因】连接、停止和退出是并列操作，采用一行排布便于使用。
        btn_row = QtWidgets.QHBoxLayout()
        # 【作用】创建连接并开始按钮。
        # 【原因】点击后才启动工作线程，窗口初始化不自动连接机械臂。
        self.connect_btn = QtWidgets.QPushButton("连接并开始")
        # 【作用】创建停止客户端的按钮。
        # 【原因】此按钮结束客户端工作，与面板的机械臂 stop 请求是不同功能。
        self.stop_btn = QtWidgets.QPushButton("停止")
        # 【作用】创建退出按钮。
        # 【原因】给用户一个明确关闭窗口的入口，后面复用 closeEvent 清理流程。
        self.quit_btn = QtWidgets.QPushButton("退出")
        # 【作用】初始禁用停止按钮。
        # 【原因】没有工作线程运行时不能进行停止操作，减少无效交互。
        self.stop_btn.setEnabled(False)

        # 【作用】将连接按钮的 clicked 信号绑定到 on_connect。
        # 【原因】connect 绑定函数而不加调用括号，点击发生时才执行连接逻辑。
        self.connect_btn.clicked.connect(self.on_connect)
        # 【作用】将停止按钮的点击绑定到 on_stop。
        # 【原因】用户点击时请求结束工作线程，并更新客户端按钮状态。
        self.stop_btn.clicked.connect(self.on_stop)
        # 【作用】将退出按钮的点击绑定到窗口 close 方法。
        # 【原因】统一走 Qt 关闭事件，避免退出按钮绕过线程清理。
        self.quit_btn.clicked.connect(self.close)

        # 【作用】把连接按钮放入按钮布局。
        # 【原因】仅绑定信号还不会把按钮排进界面，需要加入布局。
        btn_row.addWidget(self.connect_btn)
        # 【作用】把停止按钮放在连接按钮后面。
        # 【原因】保持开始和停止操作相邻，便于理解运行流程。
        btn_row.addWidget(self.stop_btn)
        # 【作用】把退出按钮放在停止按钮后面。
        # 【原因】三个操作按连接、停止、退出的顺序排列。
        btn_row.addWidget(self.quit_btn)
        # 【作用】将按钮行加入主垂直布局。
        # 【原因】完成底部操作区域的排版，与上方显示区域组合成完整界面。
        layout.addLayout(btn_row)

    # 【作用】定义构建六关节手动控制面板的方法。
    # 【原因】将面板布局和按钮创建集中管理，主界面只需把返回的控件加入布局。
    def _build_ctrl_panel(self):
        """右侧手动控制面板：每个方向按钮给服务端发一条 jog 指令"""
        # 【作用】创建带标题的 QGroupBox 容器。
        # 【原因】把点动和复位等操作归到明确分组，便于与视频及连接按钮区分。
        box = QtWidgets.QGroupBox("机械臂手动控制")
        # 【作用】固定控制面板宽度为 300。
        # 【原因】保留稳定的按钮区域，让右侧面板不随其他内容过度伸缩。
        box.setFixedWidth(300)
        # 【作用】为分组容器安装网格布局。
        # 【原因】每一行一个关节，每列名称、反向按钮、正向按钮，网格最便于对齐。
        grid = QtWidgets.QGridLayout(box)

        # (关节号, 名称, 反向按钮文字, 反向增量, 正向按钮文字, 正向增量)
        # 方向如果和实物相反，把里面的正负号对调即可
        # 【作用】开始定义各关节的配置表。
        # 【原因】用数据描述按钮而非手写十二套逻辑，便于统一生成与修改步长。
        rows = [
            # 【作用】配置 1 号底座的左转负增量和右转正增量。
            # 【原因】joint 对应服务端舵机编号，增量取 MANUAL_STEP，实际方向仍需与实物核对。
            (1, "底座",     "左转", -MANUAL_STEP, "右转", MANUAL_STEP),
            # 【作用】配置 2 号大臂的放下与抬起按钮。
            # 【原因】给这个关节使用统一步长和一致字段格式，循环就能生成按钮。
            (2, "大臂",     "放下", -MANUAL_STEP, "抬起", MANUAL_STEP),
            # 【作用】配置 3 号小臂的放下与抬起按钮。
            # 【原因】小臂拥有独立关节编号，不能只靠按钮文字判断控制对象。
            (3, "小臂",     "放下", -MANUAL_STEP, "抬起", MANUAL_STEP),
            # 【作用】配置 4 号手腕旋转的左右方向按钮。
            # 【原因】方向通过增量正负传递，服务端按编号和增量执行而非解析中文文字。
            (4, "手腕旋转", "左旋", -MANUAL_STEP, "右旋", MANUAL_STEP),
            # 【作用】配置 5 号手腕俯仰的上下方向按钮。
            # 【原因】客户端统一发送角度增量，该关节的特殊限位由服务端负责。
            (5, "手腕俯仰", "下翻", -MANUAL_STEP, "上翻", MANUAL_STEP),
            # 【作用】配置 6 号夹爪的张开与闭合按钮。
            # 【原因】夹爪同样通过舵机角度控制，方向标注应经过实物联调确认。
            (6, "夹爪",     "张开", -MANUAL_STEP, "闭合", MANUAL_STEP),
        # 【作用】结束关节配置列表。
        # 【原因】保持每条配置结构一致，方便下面 enumerate 按行遍历。
        ]
        # 【作用】遍历配置，用 r 取得行号，并将每条六字段配置拆到变量中。
        # 【原因】enumerate 从零生成布局行号；joint、名称和方向参数用于创建这一行。
        for r, (joint, name, t1, d1, t2, d2) in enumerate(rows):
            # 【作用】在本行第 0 列加入关节名称标签。
            # 【原因】先标明控制对象，避免用户仅看方向按钮不知道对应哪个关节。
            grid.addWidget(QtWidgets.QLabel(name), r, 0)
            # 【作用】在本行第 1 列加入反向点动按钮。
            # 【原因】工厂方法接收文字、关节号和负增量，生成带正确回调的按钮。
            grid.addWidget(self._make_jog_btn(t1, joint, d1), r, 1)
            # 【作用】在本行第 2 列加入正向点动按钮。
            # 【原因】与反向共用工厂方法，减少重复代码；按钮创建时保留该关节参数。
            grid.addWidget(self._make_jog_btn(t2, joint, d2), r, 2)

        # 【作用】创建全部归中按钮。
        # 【原因】这是不同于单关节点动的批量操作，服务端接到 reset 后处理六个关节。
        self.reset_btn = QtWidgets.QPushButton("复位（全部归中）")
        # 【作用】创建结束运动按钮。
        # 【原因】此按钮发送机械臂 stop 请求，与主窗口停止客户端的按钮不同。
        self.stop_arm_btn = QtWidgets.QPushButton("结束运动")
        # 【作用】将归中按钮绑定到 on_reset。
        # 【原因】点击才发送 reset JSON，不在建立面板时执行机械臂动作。
        self.reset_btn.clicked.connect(self.on_reset)
        # 【作用】将结束运动按钮绑定到 on_stop_arm。
        # 【原因】客户端通过协议请求停止，不直接调用板端舵机库。
        self.stop_arm_btn.clicked.connect(self.on_stop_arm)
        # 【作用】把归中按钮加入统一控制按钮列表。
        # 【原因】连接、停止或错误时也要一起管理它的可用状态。
        self.ctrl_buttons.append(self.reset_btn)
        # 【作用】把结束运动按钮加入同一列表。
        # 【原因】所有机械臂手动入口都通过 set_ctrl_enabled 统一启用或禁用。
        self.ctrl_buttons.append(self.stop_arm_btn)
        # 【作用】将归中按钮放在关节行之后，横跨三列。
        # 【原因】len(rows) 是六个关节后的下一行，跨度让批量操作按钮更明显。
        grid.addWidget(self.reset_btn, len(rows), 0, 1, 3)
        # 【作用】将结束运动按钮放在归中下一行，也横跨三列。
        # 【原因】结束运动是独立操作，单独成行便于用户找到。
        grid.addWidget(self.stop_arm_btn, len(rows) + 1, 0, 1, 3)

        # 没连上服务端之前不让点，避免点了没反应
        # 【作用】初始禁用全部手动控制按钮。
        # 【原因】没有开始连接时不应允许发送无效命令；后面目前会在尝试连接时提前启用。
        self.set_ctrl_enabled(False)
        # 【作用】返回组装好的面板容器。
        # 【原因】_build_ui 拿到它后加入右侧布局，构建与摆放相互分开。
        return box

    # 【作用】定义点动按钮工厂，接收显示文字、关节号和增量。
    # 【原因】把重复创建和回调绑定集中起来，同时为每个按钮保留独立参数。
    def _make_jog_btn(self, text, joint, delta):
        """生成一个方向按钮，点击后让对应关节转动 delta 度"""
        # 【作用】创建带指定文字的 QPushButton。
        # 【原因】同一工厂可生成左转、抬起等不同操作，显示内容由配置表提供。
        btn = QtWidgets.QPushButton(text)
        # 【作用】将按钮点击绑定到一个调用 on_jog 的 lambda。
        # 【原因】lambda 是延后执行的小函数，点击时传入本次工厂调用的 joint、delta，而非建按钮时就发送。
        btn.clicked.connect(lambda: self.on_jog(joint, delta))
        # 【作用】将按钮加入统一启用禁用列表。
        # 【原因】所有十二个点动按钮可以与复位、结束运动一起切换可用状态。
        self.ctrl_buttons.append(btn)
        # 【作用】返回这个已绑定操作的按钮。
        # 【原因】调用方把它放到正确的网格行列中。
        return btn

    # 【作用】定义统一切换控制面板按钮状态的方法。
    # 【原因】多个生命周期位置都要用它，集中处理比逐个写按钮名更一致。
    def set_ctrl_enabled(self, enabled):
        """统一启用/禁用手动控制面板的所有按钮"""
        # 【作用】遍历存储的所有手动控制按钮。
        # 【原因】列表包含点动、复位和结束运动，不必分别维护三套启用规则。
        for btn in self.ctrl_buttons:
            # 【作用】按 enabled 布尔值设置每个按钮是否可点击。
            # 【原因】False 禁用，True 启用，界面用可用状态提示当前操作条件。
            btn.setEnabled(enabled)

    # 【作用】定义加载模型接口的方法。
    # 【原因】加载只在窗口准备阶段执行，不应每一帧重新读取权重。
    def _load_detector(self):
        """加载 Yolov5 检测器"""
        # 【作用】开始保护模型加载过程。
        # 【原因】路径、依赖和权重格式都可能出错，失败时应给出可理解的提示。
        try:
            # 【作用】读取模型源码目录、权重路径、阈值和设备配置。
            # 【原因】这些属于推理接口参数，与顶层导入的通信和界面参数分开按需获取。
            from config import YOLOV5_DIR, MODEL_PATH, CONF_THRESH, DEVICE
            # 【作用】在状态标签显示模型正在加载。
            # 【原因】加载可能较慢，操作员需要知道程序当前在等待什么。
            self.status_label.setText("状态：正在加载模型，请稍候...")
            # 【作用】让 Qt 处理当前待处理的事件。
            # 【原因】可以刷新刚设置的加载文字，但没有把后续模型加载变成后台操作。
            QtWidgets.QApplication.processEvents()
            # 【作用】根据配置创建并保存检测器对象。
            # 【原因】此处接入成员 B 的封装；模型只加载一次，后面把同一对象传给工作线程。
            self.detector = YoloDetector(YOLOV5_DIR, MODEL_PATH, CONF_THRESH, DEVICE)
            # 【作用】加载成功后显示模型准备完成、尚未连接。
            # 【原因】模型就绪与网络连接是两件事，避免用户误以为此时已经收到视频。
            self.status_label.setText("状态：模型加载完成，未连接")
        # 【作用】捕获模型加载失败异常。
        # 【原因】不让构造窗口直接因缺少模型而崩溃，保留界面用于报告问题。
        except Exception as e:
            # 【作用】把状态标签更新为加载失败。
            # 【原因】长期可见的状态提示与后面的弹窗相互配合。
            self.status_label.setText("状态：模型加载失败")
            # 【作用】开始调用 Qt 的警告对话框。
            # 【原因】需要给操作者具体错误和检查方向，而不是仅显示失败两个字。
            QtWidgets.QMessageBox.warning(
                # 【作用】将当前主窗口作为弹窗父对象。
                # 【原因】弹窗归属于本窗口，显示位置和窗口生命周期关系更明确。
                self,
                # 【作用】设置警告窗口标题为模型加载失败。
                # 【原因】标题直接说明是哪一环出错，便于与网络错误区分。
                "模型加载失败",
                # 【作用】提示检查两个路径，并将异常 e 放入详细文字。
                # 【原因】保留底层原因用于排查；换目录后旧绝对路径不存在是当前已知启动问题。
                "请检查 config.py 里的 YOLOV5_DIR 和 MODEL_PATH 是否正确。\n\n错误信息：%s" % e,
            # 【作用】结束多行警告调用。
            # 【原因】按父窗口、标题、提示文字的顺序完成参数列表。
            )

    # 【作用】定义连接并开始按钮的处理函数。
    # 【原因】GUI 点击后负责检查前提、连接信号并启动后台任务。
    def on_connect(self):
        """点击「连接并开始」"""
        # 【作用】检查检测器是否尚未成功加载。
        # 【原因】没有检测器就不能进行帧推理，需要在启动线程前阻止此路径。
        if self.detector is None:
            # 【作用】弹出检测器未加载的提示。
            # 【原因】让用户知道无法开始的原因，不让按钮无声无息地失效。
            QtWidgets.QMessageBox.warning(self, "提示", "检测器未加载，无法开始")
            # 【作用】提前结束本次连接处理。
            # 【原因】避免模型缺失时仍继续创建并启动后台线程。
            return

        # 【作用】检查已有工作线程是否仍在运行。
        # 【原因】重复点击不能启动多个线程争用网络和检测器，先查询 isRunning。
        if self.worker is not None and self.worker.isRunning():
            # 【作用】已有任务运行时直接返回。
            # 【原因】保留当前会话，不重复建立第二条处理流程。
            return

        # 【作用】创建工作线程，把检测器和服务器参数交给它。
        # 【原因】GUI 负责组装依赖，后台 run 再执行真正的连接、收包和推理。
        self.worker = WorkerThread(self.detector, SERVER_HOST, SERVER_PORT)
        # 【作用】将帧信号绑定到主窗口 on_frame。
        # 【原因】后台处理好的 NumPy 图像通过信号送来，GUI 主线程再转成可显示对象。
        self.worker.frame_signal.connect(self.on_frame)
        # 【作用】将结果信号绑定到 on_result。
        # 【原因】把每帧发送文本放到检测结果标签，方便核对协议数据。
        self.worker.result_signal.connect(self.on_result)
        # 【作用】将连接状态信号绑定到 on_status。
        # 【原因】后台正在连接、已连接、已断开等提示统一进入运行状态标签。
        self.worker.status_signal.connect(self.on_status)
        # 【作用】将错误信号绑定到 on_error。
        # 【原因】发生后台异常时主线程可显示原因并恢复按钮状态。
        self.worker.error_signal.connect(self.on_error)
        # 【作用】将机械臂消息信号绑定到 on_arm_msg。
        # 【原因】服务端动作文本使用专门的状态处理，不混进检测结果显示。
        self.worker.arm_signal.connect(self.on_arm_msg)
        # 【作用】调用 start 启动后台线程。
        # 【原因】QThread 在线程中执行 run；直接调用 run 会在当前线程执行。
        self.worker.start()

        # 【作用】禁用连接按钮。
        # 【原因】已有连接尝试或处理任务进行中，避免连续点击重复启动。
        self.connect_btn.setEnabled(False)
        # 【作用】启用停止客户端按钮。
        # 【原因】用户开始任务后需要有请求结束的操作入口。
        self.stop_btn.setEnabled(True)
        # 【作用】启用全部手动控制按钮。
        # 【原因】原实现启动连接尝试后就启用，并未等连接确认；连接未完成时仍可能不能发送。
        self.set_ctrl_enabled(True)

    # 【作用】定义停止客户端流程的 GUI 处理函数。
    # 【原因】停止按钮和关闭窗口复用同一套线程结束与按钮更新逻辑。
    def on_stop(self):
        """点击「停止」"""
        # 【作用】先检查是否创建过工作线程。
        # 【原因】窗口可能从未连接，不能对 None 调用 stop 或 wait。
        if self.worker is not None:
            # 【作用】调用线程对象的 stop，把退出标志设为 False。
            # 【原因】这是合作式退出请求，不会立即打断网络接收或模型计算。
            self.worker.stop()
            # 【作用】在当前 GUI 线程等待后台退出，最多 3000 毫秒。
            # 【原因】减少窗口结束时后台仍运行的情况；返回值未检查，且 socket 超时 5 秒，不能保证退出完成。
            self.worker.wait(3000)
        # 【作用】重新允许点击连接按钮。
        # 【原因】停止流程后提供重新启动入口；实际线程是否退出仍需严谨检查。
        self.connect_btn.setEnabled(True)
        # 【作用】禁用停止按钮。
        # 【原因】界面表示已请求停止，不再重复发送同样的客户端停止请求。
        self.stop_btn.setEnabled(False)
        # 【作用】禁用手动控制面板。
        # 【原因】客户端停止后不应继续向这个旧会话发送机械臂操作。
        self.set_ctrl_enabled(False)
        # 【作用】在状态标签显示已停止。
        # 【原因】这是本地停止流程的提示，不能证明后台已退出或机械臂已物理停止。
        self.status_label.setText("状态：已停止")

    # 【作用】定义单关节点动的界面回调。
    # 【原因】工厂按钮传入 joint、delta，由这里转换为双方约定的指令。
    def on_jog(self, joint, delta):
        """点方向按钮：发一条增量转动指令给服务端"""
        # 【作用】检查工作线程对象是否存在。
        # 【原因】未启动过连接时无需发送；实际发送入口还会检查运行标志与 socket。
        if self.worker is not None:
            # 【作用】发出 jog 指令，包含关节号和角度增量。
            # 【原因】客户端不计算最终舵机角度，服务端基于其记录角度累加并限位。
            self.worker.send_command({"cmd": "jog", "joint": joint, "delta": delta})

    # 【作用】定义全部归中按钮回调。
    # 【原因】批量复位与点动是不同命令，但共用相同发送入口。
    def on_reset(self):
        """点「复位」：让服务端把六个舵机全部归中"""
        # 【作用】确认工作线程对象已创建。
        # 【原因】避免没有通信对象时调用发送方法。
        if self.worker is not None:
            # 【作用】发送只含 cmd 字段的 reset 指令。
            # 【原因】服务端根据 reset 将六关节设到 90 度，具体执行由成员 D 完成。
            self.worker.send_command({"cmd": "reset"})

    # 【作用】定义结束运动按钮的回调。
    # 【原因】与客户端 on_stop 分开，明确这次是向机械臂发送停止请求。
    def on_stop_arm(self):
        """点「结束运动」：让服务端把舵机停在当前角度"""
        # 【作用】检查工作线程对象是否存在。
        # 【原因】发送需要通过该线程对象保存的共享 TcpClient。
        if self.worker is not None:
            # 【作用】发送 stop JSON 指令。
            # 【原因】现有服务端受 arm_lock 和不可取消动作序列影响，不能据此宣称可靠即时急停。
            self.worker.send_command({"cmd": "stop"})

    # 【作用】定义机械臂状态文本的界面处理函数。
    # 【原因】界面依据服务端逻辑消息显示状态，而非直接采集舵机运动传感器。
    def on_arm_msg(self, msg):
        """处理服务端发来的机械臂消息：MOVING|描述 / IDLE / DONE"""
        # 【作用】判断消息是否以 MOVING 开头。
        # 【原因】协议通过此前缀报告动作开始，后面可带动作描述。
        if msg.startswith("MOVING"):
            # 【作用】按第一个竖线切分消息，取后段显示运动描述。
            # 【原因】split 的参数 1 表示最多切一次，保留描述后续内容；这里只展示服务端报告。
            self.arm_label.setText("机械臂状态：运动　（%s）" % msg.split("|", 1)[-1])
        # 【作用】在非 MOVING 分支判断是否为 DONE。
        # 【原因】区分手势动作流程完成与一般静止状态，给用户更明确反馈。
        elif msg == "DONE":
            # 【作用】显示静止和动作完成。
            # 【原因】DONE 表示服务端流程结束，不能当成姿态成功或真实停止的传感器验证。
            self.arm_label.setText("机械臂状态：静止　（动作完成）")
        # 【作用】处理其他消息，按原约定作为 IDLE 分支。
        # 【原因】当前未知文本也会落入静止显示，没有严格列举合法消息类型。
        else:   # IDLE
            # 【作用】将机械臂标签设置为静止。
            # 【原因】忠实于该分支的逻辑提示；手动写指令后的 IDLE 可能早于实际运动结束。
            self.arm_label.setText("机械臂状态：静止")

    # 【作用】定义收到帧信号后的界面更新函数。
    # 【原因】此槽在主窗口所属 GUI 线程执行，负责控件与显示对象操作。
    def on_frame(self, frame):
        """收到一帧图像，更新显示"""
        # 【作用】调用辅助函数把 NumPy 图像转换成拥有副本的 QImage。
        # 【原因】颜色顺序和内存生命周期需要匹配 Qt 显示要求。
        qimg = numpy_to_qimage(frame)
        # 【作用】从 QImage 创建 QPixmap，开始缩放后设置到视频标签。
        # 【原因】QLabel 显示 pixmap，转换和控件操作安排在 GUI 主线程。
        self.video_label.setPixmap(QtGui.QPixmap.fromImage(qimg).scaled(
            # 【作用】指定显示缩放目标宽度为标签当前宽度。
            # 【原因】窗口尺寸变化时，显示图片可以随可用区域调整。
            self.video_label.width(),
            # 【作用】指定目标高度为标签当前高度。
            # 【原因】缩放使用控件当前大小，不重新改变已经回传的检测坐标。
            self.video_label.height(),
            # 【作用】要求保持原图宽高比。
            # 【原因】避免为了铺满标签把手势图像拉扁或拉长，必要时留空白。
            QtCore.Qt.KeepAspectRatio,
            # 【作用】选择平滑缩放方式。
            # 【原因】提高缩放后的显示质量；这只影响显示，不改变推理输入或结果。
            QtCore.Qt.SmoothTransformation,
        # 【作用】结束 scaled 和 setPixmap 两层调用。
        # 【原因】双右括号分别匹配缩放与设置图片，让处理后的帧真正显示出来。
        ))

    # 【作用】定义收到检测结果文本后的显示函数。
    # 【原因】结果信号与帧信号分开，文字和图片可各自更新。
    def on_result(self, text):
        """收到检测结果"""
        # 【作用】给结果文字加上检测结果前缀并显示。
        # 【原因】展示的是本帧回传文本，方便老师或操作员核对实际字段。
        self.result_label.setText("检测结果：%s" % text)

    # 【作用】定义收到客户端运行状态后的处理函数。
    # 【原因】不同后台阶段都可通过同一信号更新运行提示。
    def on_status(self, text):
        """收到状态更新"""
        # 【作用】给状态文本加前缀并设置标签。
        # 【原因】这里只修改文字，不自动判断连接真实可用性或机械臂是否静止。
        self.status_label.setText("状态：%s" % text)

    # 【作用】定义后台错误的主窗口处理函数。
    # 【原因】将异常反馈与按钮恢复放在 GUI 线程集中完成。
    def on_error(self, text):
        """收到错误信息"""
        # 【作用】将客户端运行状态显示为出错。
        # 【原因】让用户看到会话异常，避免界面仍显示正常连接。
        self.status_label.setText("状态：出错")
        # 【作用】在结果区域显示具体错误描述。
        # 【原因】错误原因可能很长，用文字标签提供排查依据。
        self.result_label.setText("错误：%s" % text)
        # 【作用】重新启用连接按钮。
        # 【原因】异常后允许操作者检查条件再尝试，当前没有自动重连。
        self.connect_btn.setEnabled(True)
        # 【作用】禁用停止按钮。
        # 【原因】工作线程异常路径会进入清理，界面不再鼓励对该任务重复停止。
        self.stop_btn.setEnabled(False)
        # 【作用】禁用全部机械臂手动按钮。
        # 【原因】异常会话下不能可靠发送指令，禁用比点击后无反应更清晰。
        self.set_ctrl_enabled(False)

    # 【作用】覆盖 Qt 的关闭事件处理方法。
    # 【原因】标题栏关闭和退出按钮都会触发这里，统一进行后台清理。
    def closeEvent(self, event):
        """关闭窗口时停止线程"""
        # 【作用】调用客户端停止流程。
        # 【原因】先请求后台退出再关闭窗口；因等待有上限，现有实现仍不能保证线程已结束。
        self.on_stop()
        # 【作用】接受关闭事件，允许窗口关闭。
        # 【原因】结束 Qt 关闭流程；当前没有根据线程是否仍运行决定延后关闭。
        event.accept()


# 【作用】定义程序启动入口函数。
# 【原因】将应用创建和窗口显示放在清晰入口，模块导入时不自动执行。
def main():
    # 【作用】创建 QApplication 并传入命令行参数。
    # 【原因】Qt 控件需要一个应用对象与事件循环，sys.argv 可携带 Qt 启动参数。
    app = QtWidgets.QApplication(sys.argv)
    # 【作用】创建主窗口实例，构建界面并加载检测器。
    # 【原因】窗口对象持有线程、模型和控件，是客户端的交互入口。
    win = MainWindow()
    # 【作用】显示主窗口。
    # 【原因】创建对象不等于显示窗口，需要显式 show 让界面可见。
    win.show()
    # 【作用】启动 Qt 事件循环，并以其返回值退出 Python 程序。
    # 【原因】exec_ 持续处理点击、重绘和信号，关闭后将退出码交给 sys.exit。
    sys.exit(app.exec_())


# 【作用】判断当前文件是否作为程序直接运行。
# 【原因】避免其他模块导入 main 时立即启动 GUI，遵循 Python 常见入口约定。
if __name__ == "__main__":
    # 【作用】调用启动函数。
    # 【原因】只有直接运行本文件时才创建 Qt 应用并显示上位机。
    main()
