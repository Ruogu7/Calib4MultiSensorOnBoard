"""Create an editable Word design/code report using an actual completed run."""
import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


def run_math(text):
    node = OxmlElement("m:r")
    prop = OxmlElement("w:rPr")
    fonts = OxmlElement("w:rFonts")
    fonts.set(qn("w:ascii"), "Cambria Math")
    fonts.set(qn("w:hAnsi"), "Cambria Math")
    prop.append(fonts)
    node.append(prop)
    t = OxmlElement("m:t")
    t.set(qn("xml:space"), "preserve")
    t.text = text
    node.append(t)
    return node


def math_base(text):
    nfd = unicodedata.normalize("NFD", text)
    if len(nfd) >= 2 and unicodedata.combining(nfd[-1]):
        accent = OxmlElement("m:acc")
        prop = OxmlElement("m:accPr")
        char = OxmlElement("m:chr")
        char.set(qn("m:val"), nfd[-1])
        prop.append(char)
        accent.append(prop)
        body = OxmlElement("m:e")
        body.append(run_math(nfd[:-1]))
        accent.append(body)
        return accent
    return run_math(text)


def math(text):
    out = OxmlElement("m:oMath")
    token = re.compile(r"([A-Za-zΑ-ω]+[\u0300-\u036f]?)(?:_\{([^{}]*)\})?(?:\^\{([^{}]*)\})?")
    i = 0
    while i < len(text):
        match = token.match(text, i)
        if match is None:
            out.append(run_math(text[i]))
            i += 1
            continue
        base, sub, sup = match.groups()
        i = match.end()
        if sub is None and sup is None:
            out.append(math_base(base))
            continue
        tag = "m:sSubSup" if sub is not None and sup is not None else ("m:sSub" if sub is not None else "m:sSup")
        script = OxmlElement(tag)
        body = OxmlElement("m:e")
        body.append(math_base(base))
        script.append(body)
        if sub is not None:
            node = OxmlElement("m:sub")
            node.append(run_math(sub))
            script.append(node)
        if sup is not None:
            node = OxmlElement("m:sup")
            node.append(run_math(sup))
            script.append(node)
        out.append(script)
    return out


def rich(paragraph, text):
    for i, part in enumerate(re.split(r"\[\[(.*?)\]\]", text)):
        if i % 2:
            paragraph._p.append(math(part))
        elif part:
            paragraph.add_run(part)


class Report:
    def __init__(self):
        self.doc = Document()
        section = self.doc.sections[0]
        section.page_width, section.page_height = Cm(21), Cm(29.7)
        section.left_margin = section.right_margin = Cm(2.4)
        section.top_margin = section.bottom_margin = Cm(2.3)
        normal = self.doc.styles["Normal"]
        normal.font.name = "Times New Roman"
        normal.font.size = Pt(10.5)
        normal.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "宋体")
        normal.paragraph_format.line_spacing = 1.25
        normal.paragraph_format.space_after = Pt(5)
        for level, size in [(1, 16), (2, 13), (3, 11)]:
            style = self.doc.styles[f"Heading {level}"]
            style.font.size = Pt(size)
            style.font.color.rgb = RGBColor(0, 0, 0)
            style.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "黑体")
        footer = section.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        self.field(footer, "PAGE")
        self.eq_count = 0

    def field(self, paragraph, instruction):
        r = paragraph.add_run()
        begin = OxmlElement("w:fldChar")
        begin.set(qn("w:fldCharType"), "begin")
        r._r.append(begin)
        r = paragraph.add_run()
        instr = OxmlElement("w:instrText")
        instr.text = instruction
        r._r.append(instr)
        r = paragraph.add_run()
        end = OxmlElement("w:fldChar")
        end.set(qn("w:fldCharType"), "end")
        r._r.append(end)

    def paragraph(self, text):
        p = self.doc.add_paragraph()
        rich(p, text)
        return p

    def heading(self, text, level=1):
        self.doc.add_heading(text, level)

    def bullets(self, items):
        for item in items:
            rich(self.doc.add_paragraph(style="List Bullet"), item)

    def code(self, text):
        for line in text.strip().splitlines():
            p = self.doc.add_paragraph()
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            run = p.add_run(line or " ")
            run.font.name = "Consolas"
            run.font.size = Pt(8)
        self.doc.add_paragraph()

    def equation(self, text):
        self.eq_count += 1
        table = self.doc.add_table(rows=1, cols=3)
        table.autofit = False
        for k, (col, width) in enumerate(zip(table.columns, (1.0, 13.2, 2.0))):
            col.width = Cm(width)
            table.cell(0, k).width = Cm(width)
        p = table.cell(0, 1).paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        display = OxmlElement("m:oMathPara")
        display.append(math(text))
        p._p.append(display)
        p = table.cell(0, 2).paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p.add_run(f"({self.eq_count})").font.size = Pt(9)

    def table(self, rows, widths):
        table = self.doc.add_table(rows=len(rows), cols=len(rows[0]))
        table.style = "Table Grid"
        table.autofit = False
        for column, width in zip(table.columns, widths):
            column.width = Cm(width)
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                table.cell(i, j).width = Cm(widths[j])
                p = table.cell(i, j).paragraphs[0]
                p.paragraph_format.space_after = Pt(2)
                rich(p, str(value))
                for run in p.runs:
                    run.font.size = Pt(9)
                    run.bold = i == 0
            if i == 0:
                flag = OxmlElement("w:tblHeader")
                table.rows[0]._tr.get_or_add_trPr().append(flag)
        self.doc.add_paragraph()

    def picture(self, path, caption):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(path), width=Cm(16))
        p = self.doc.add_paragraph(caption)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tests", type=int, default=23)
    args = parser.parse_args()
    folder = Path(args.results)
    with open(folder / "calibration.json", encoding="utf-8") as f:
        calibration = json.load(f)
    with open(folder / "validation.json", encoding="utf-8") as f:
        validation = json.load(f)
    with open(folder / "truth_evaluation.json", encoding="utf-8") as f:
        truth = json.load(f)
    trajectory = np.load(folder / "trajectory.npz")
    r = Report()
    title = r.doc.add_paragraph("车载多传感器联合标定\n算法详细设计与程序代码说明")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in title.runs:
        run.bold = True
        run.font.size = Pt(23)
    r.paragraph("Python 参考实现 v0.1.0；IMU + 7V + 4 鱼眼 + 6 LiDAR + 单天线 RTK。")
    r.paragraph("交付物：可运行源代码、标定候选结果、验证报告、本文档。仅合成数据已实测，不能作为实车精度认证。")
    r.paragraph("特别提醒：相机弱解、缺少共视/视差、匹配漂移和模型误差必须如实标记；不能把较小拟合残差或条件协方差当作绝对精度。")
    r.doc.add_page_break()
    p = r.paragraph("目录")
    p.runs[0].bold = True
    r.field(r.doc.add_paragraph(), 'TOC \\o "1-2" \\h \\z \\u')
    r.doc.add_page_break()

    r.heading("1  目标、交付与实现边界")
    r.paragraph("目标是在无专用标定板的自然道路场景中，将原始 IMU、GNSS、相机和 LiDAR 观测统一到测量平差问题。输入是一个 ROS1 bag 和不可缺少的传感器元数据；程序可以自动读取 bag 同目录的 sensors.yaml，使已配置示例只需给出 bag 路径。没有内参和时间字段约定时，不能仅靠未知 bag 正确标定。")
    r.table([
        ["交付", "实际内容"],
        ["多传感器结果", "17 台设备的 IMU 参考外参/时差，尺度固定 1，右扰动局部协方差，候选/弱解；GNSS 杆臂和时差"],
        ["验证结果", "留出 GNSS、留出像素预测、两两几何、失锁传播、白化残差和独立合成真值误差；附中文 Word 验证报告"],
        ["设计与代码说明", "本文、README、配置示例、模块函数对应、数学与误差假设、测试、已知限制"],
        ["源代码", "mscalib 包、tools 脚本、tests、pyproject.toml；不依赖 ROS 运行环境"],
    ], [3.0, 13.2])
    r.paragraph("原设计采用 C++/Ceres 的开发栈。本机无 C++ 编译器，因此按已确认选择实现 Python/NumPy/SciPy/OpenCV/rosbags 参考版。不是 C++ 骨架，也没有把未经编译的代码宣称已验证。")
    r.bullets([
        "连续时间三次 B 样条是已实现主轨迹；预积分替代路线未实现。",
        "批量求解已实现；在线 EKF/滑窗、双天线、NHC 未实现，开关不能伪装为可用。",
        "平面在外循环重建，LM 中不作为独立未知参数；因此协方差条件于固定平面图。",
        "相机通过共享 IMU 轨迹及 Camera–LiDAR 平面约束参与联合问题，未自动合并跨相机共视路标。",
        "所有结果 production_approved=false；单次一分钟数据不保证所有方向可观。",
    ])

    r.heading("2  坐标、时间、状态与单位")
    r.equation("x^{I}=R_{IS}x^{S}+p_{IS}")
    r.equation("t_{I}=t_{S}+Δt_{S}")
    r.equation("R_{IS,new}=R_{IS}Exp(δφ), p_{IS,new}=p_{IS}+δp")
    r.table([
        ["符号/代码", "含义", "维数/单位"],
        ["[[I]], [[W]], [[S]], [[V]]", "IMU、ENU 世界、外部传感器、前左上车体系", "坐标系标签"],
        ["[[R_{IS}]], Extrinsic.R", "S 轴转到 I 轴；相机使用右下前光学轴", "3×3，SO(3)"],
        ["[[p_{IS}]], Extrinsic.p", "传感器原点在 IMU 系中的坐标", "3，m"],
        ["[[Δt_{S}]], Extrinsic.dt", "加到传感器采集时间上的偏移", "1，s"],
        ["[[δφ]], [[δp]]", "右旋转局部增量、IMU 系平移增量", "3，rad；3，m"],
        ["[[R_{WI}(t)]], [[p_{I}^{W}(t)]]", "IMU 到世界的时变旋转、IMU 原点世界坐标", "3×3；3，m"],
        ["[[b_{g}]], [[b_{a}]]", "本版采用一组常值陀螺/加计偏置", "3，rad/s；3，m/s²"],
        ["[[l_{IG}]], [[Δt_{G}]]", "GNSS 天线相位中心杆臂、时差", "3，m；1，s"],
        ["[[X^{W}]]", "世界系静态视觉路标", "3，m"],
        ["[[n]], [[c]]", "平面单位法向、平面质心", "3，无量纲；3，m"],
        ["[[r]], [[A]], [[δ]]", "残差堆叠、局部参数雅可比、局部更新向量", "按对应观测/状态决定"],
    ], [4.8, 8.4, 3.0])
    r.paragraph("Hamilton 四元数 wxyz。显示用 yaw/pitch/roll 为 ZYX 欧拉角，不是协方差的旋转局部坐标。17×7+4=123 个主参数；一台设备 3 旋转+3 平移+1 时差。GNSS 单天线没有完整姿态，rotation=null。外参尺度不估计，scale=1。")
    r.paragraph("结果 run 元数据保存 ENU 原点经纬度/椭球高和共同时间 epoch。纳秒 epoch 使用十进制字符串，避免 JSON 接收方转为浮点时丢失精度；trajectory.npz 的时间是相对 epoch 的秒。")
    r.paragraph(f"本次轨迹控制点数为 {len(trajectory['positions'])}。状态顺序为各设备 7 参数、GNSS 4 参数、偏置 6 参数、各轨迹旋转/平移控制点、各视觉路标 3 参数。边界控制点固定；每个残差只连接其局部 4 个轨迹结点，形成稀疏结构。")

    r.heading("3  S0：bag 接入、采集时间与质量门控")
    r.table([
        ["数据", "读取代码及约定"],
        ["IMU", "io.bag.read_bag：Imu.angular_velocity / linear_acceleration；不用 orientation 字段提供真实轨迹"],
        ["RTK", "NavSatFix 的 WGS84 经纬度、椭球高、协方差和驱动状态；LocalENU 转局部 ENU"],
        ["速度", "TwistWithCovarianceStamped；明确为 ENU 线速度及 3×3 协方差；可缺省，不作为重复位置差分因子"],
        ["相机", "JPEG/PNG CompressedImage 或 mono8/rgb8/bgr8 Image；原始图像处理行填充"],
        ["LiDAR", "PointCloud2 自描述偏移、大小端、行跨度；标量 x/y/z 及逐点时间，s/ms/us/ns、相对/绝对时标"],
    ], [2.5, 13.7])
    r.paragraph("时间由 header.stamp 的整数纳秒建立共同 epoch 后转换为相对秒。接收时间只用于 bag 排序，不替代采集时间。零、重复、倒序采集时刻、未知 GNSS 协方差、话题缺失、尺寸不匹配、非法点时间均应报错。")
    r.paragraph("默认 IMU 每两样本平均，使用平均时间并相应转换噪声密度；关键帧选择允许 1 μs 时间戳量化容差，防止标称 5 Hz 的帧因 epoch 浮点精度而被错误隔帧抽稀。")
    r.paragraph("quality.py 检查 RTK 固定比例、采样间隔、全段/分窗角速度激励，并划分每第五个 GNSS 时刻及其匹配速度为留出。NavSatStatus 的 2 并不普遍代表 RTK fixed，配置必须与真实驱动对应。")
    r.paragraph("初始化要求开头约一秒静止：检查角速度、比力波动、重力模长和 GNSS 速度，并需要后续运动确定初始航向。尚未实现任意动态起始的初始化，用户应选择适当窗口。")

    r.heading("4  S1—S2：前端、初值与运动学预拟合")
    r.heading("4.1  图像和点云前端", 2)
    r.paragraph("vision.py：灰度解码、镜头边界掩膜、角点检测/亚像素定位、KLT 金字塔、前后向 <0.8 px 一致性、单位球八点 RANSAC。相机帧最后 20% 不进入标定，另建验证轨迹。RANSAC 几何退化时记录警告，仅保留 KLT 检查，不宣称通过几何认证。")
    r.paragraph("针孔前向射线可用 OpenCV essential/recoverPose 初始化旋转；鱼眼最终残差支持光学后半球，不能直接以针孔 z>0 的投影代替。LiDAR 体素抽稀，并将每第五个扫描留出；deskew 保留每点时刻。")
    r.heading("4.2  IMU/GNSS 初值", 2)
    r.paragraph("静止段估计陀螺偏置和重力方向。角速度积分形成旋转初值，GNSS 移动速度仅用于初始车身前向航向对准。安装方向来自清单；航迹角不被无条件视作姿态观测。")
    r.paragraph("先按名义杆臂扣除 GNSS 天线位置，以轨迹 B 样条的二阶导数和比力约束线性拟合位置控制点及加计偏置。随后仅以 GNSS/IMU 原始观测联合优化轨迹、偏置、GNSS 杆臂和时差，避免错误视觉/地图关联先污染共同运动。预拟合结果只是初值，不把同一测量作为额外独立先验重复加入。")
    r.heading("4.3  外参初始化", 2)
    r.paragraph("相机相对旋转、LiDAR ICP 相对运动与 IMU 轨迹运动配对。extrinsics.py 用正则化运动残差直接拟合旋转、平移和时差，替代互相关粗时差的单独实现。ICP 先由惯性/CAD 去畸变、预测当前到上一帧的运动，再做鲁棒点面配准。")
    r.paragraph("运动残差过大、结果超出先验范围或样本不足时明确标记 CAD_prior。没有生成貌似真实的独立标定值。平面车辆运动仍可能不能确定沿旋转轴的平移；先验不等于地面真值。")
    r.equation("(ΔR_{I}-I_{3})p_{IS}=R_{IS}Δp_{S}-Δp_{I}")
    r.paragraph("上式中 [[ΔR_{I}]]、[[Δp_{I}]] 为时间配对的 IMU 相对运动，[[Δp_{S}]] 为传感器相对平移，[[I_{3}]] 为 3×3 单位阵。单目相对位移有未知公制尺度，故本版不直接用单目位移手眼方程估计米制平移，而在已定尺度的共同轨迹上做路标重投影求解。")

    r.heading("5  S3—S4：计算模型、残差与白化")
    r.heading("5.1  轨迹和 IMU", 2)
    r.paragraph("geometry.bspline.SplineTrajectory 在 SO(3)×R³ 分离表示上使用均匀累积三次样条。控制点时距由配置决定；本次示例使用 0.075 s，比 0.1 s 减小悬架运动离散化偏差。basis 提供位置/速度/加速度权重；evaluate 提供旋转、速度、加速度、角速度及控制点雅可比。")
    r.equation("ω^{I}=vee(R_{WI}^{T}Ṙ_{WI})")
    r.equation("r_{g}=ω^{I}+b_{g}-ω̃")
    r.equation("r_{a}=R_{WI}^{T}(p̈_{I}^{W}-g^{W})+b_{a}-ã")
    r.paragraph("[[ω̃]] 为陀螺观测，[[ã]] 为比力观测；[[g^{W}]] 为 ENU 的 [0,0,−9.80665] m/s²；点/双点表示时间一/二阶导数；vee 还原反对称矩阵三维向量。IMU 偏置先验为宽松零均值模型，本版不做偏置节点随机游走。")
    r.heading("5.2  GNSS 位置与速度", 2)
    r.equation("r_{G,p}=p_{I}^{W}+R_{WI}l_{IG}-p̃_{G}^{W}")
    r.equation("r_{G,v}=ṗ_{I}^{W}+R_{WI}(ω^{I}×l_{IG})-ṽ_{G}^{W}")
    r.paragraph("预测量在 [[t=t_{G}+Δt_{G}]] 求值。[[p̃_{G}^{W}]]、[[ṽ_{G}^{W}]] 是接收机天线位置/独立 Doppler 速度观测，残差单位 m、m/s；叉积是天线杆臂的转动速度。不能直接把 RTK 天线路线与 IMU 原点路线作差而忽略杆臂。")
    r.heading("5.3  针孔、鱼眼与路标", 2)
    r.equation("X^{C}=R_{IS}^{T}(R_{WI}^{T}(X^{W}-p_{I}^{W})-p_{IS})")
    r.equation("r_{C}=π(X^{C};K,d)-ũ")
    r.paragraph("[[K]] 为内参矩阵，[[d]] 为畸变参数，[[ũ]] 为观测像素；π 按具体镜头模型投影。针孔采用 radtan，鱼眼采用已标定 Kannala–Brandt 模型，不参与本版内参重标定。")
    r.equation("t_{I}=t_{C}+Δt_{C}+(v-v_{ref})t_{row}")
    r.paragraph("逐行时间 [[t_{row}]] 单位 s/行，[[v]] 为像素行；本版帧时间约定在中间参考行 [[v_{ref}=H/2]]，[[H]] 为图像高度。若设备采用首行/曝光起点，必须先统一时间参考；全局快门逐行项为 0。")
    r.paragraph("鱼眼像素反投影为观测单位射线，预测点归一化为预测射线，使用球面夹角与观测切平面二维残差。夹角趋零取极限，接近反向射线则拒绝。像素协方差通过反投影雅可比及切平面投影传播成 2×2 角度协方差后白化，不能把固定像素噪声直接当成固定角度噪声。")
    r.heading("5.4  LiDAR 和跨模态", 2)
    r.equation("q_{k}^{W}=R_{WI}(t_{k}+Δt_{L})(R_{IL}p_{k}^{L}+p_{IL})+p_{I}^{W}(t_{k}+Δt_{L})")
    r.equation("r_{L,k}=n_{j}^{T}(q_{k}^{W}-c_{j})")
    r.equation("r_{CL}=n_{j}^{T}(X^{W}-c_{j})")
    r.paragraph("[[p_{k}^{L}]] 为原始点，[[t_{k}]] 为逐点采集时刻，[[q_{k}^{W}]] 为世界点；[[n_{j}]] 和 [[c_{j}]] 为关联面元单位法向及质心，k/j 分别为点/面索引；距离残差单位 m。")
    r.paragraph("多扫描点云按体素 PCA 拟合面元，需要足够点数、至少三个来源扫描和厚度门限。用于地图建面的扫描不再作为点面拟合点；验证扫描始终留出。每个外循环重新去畸变、构图及关联，内循环关联固定。面误差的共享相关性未完整进入权阵，是条件协方差的重要限制。")
    r.heading("5.5  白化与鲁棒核", 2)
    r.equation("Σ_{k}=L_{k}L_{k}^{T}, r̄_{k}=L_{k}^{-1}r_{k}")
    r.paragraph("[[Σ_{k}]] 为测量残差协方差；[[L_{k}]] 为 Cholesky 因子；[[r̄_{k}]] 无量纲。将像素、米、角度和比力直接相加是错误的。接收机协方差、像素噪声、点面噪声及 IMU 噪声密度均由配置/数据提供。")
    r.paragraph("Assembler 对同一残差块的平方范数施加 Huber/Cauchy；等价权用于局部 IRLS 线性系统。目标值使用真实鲁棒损失评价试探步，不把更新权后的旧二次目标作为 LM 成功标准。")

    r.heading("6  S5：参数布局、稀疏 Jacobian、Schur 与 LM")
    r.paragraph("旋转控制点、传感器外参和 GNSS 等主要链式雅可比为解析形式。投影点雅可比和角速度控制点雅可比采用向量化中心有限差分。tests/test_factors.py 将各种参数列与独立中心差分比较。")
    r.equation("r(Plus(x,δ))≈r(x)+Aδ")
    r.equation("(A_{w}^{T}A_{w}+μD)δ=-A_{w}^{T}r_{w}")
    r.paragraph("[[x]] 为状态，[[δ]] 为局部增量，Plus 表示相应流形更新；[[A_{w}]]、[[r_{w}]] 已白化并带当前鲁棒权，因此不再重复乘权阵；[[μ]] 为 LM 阻尼，[[D]] 为受保护的法矩阵对角缩放。")
    r.equation("H_{red}=H_{gg}-H_{gz}H_{zz}^{-1}H_{zg}")
    r.paragraph("g 为保留的全局参数，z 为独立三维路标；[[H]] 是局部法矩阵及相应分块。每个观测只连接一个路标，[[H_{zz}]] 为 3×3 块对角；若新增跨路标因子，程序会拒绝此 Schur 假设，不能继续沿用错误消元。全局矩阵由稀疏 LU 分解求解。")
    r.table([
        ["阶段", "释放内容", "实际处理"],
        ["运动学预拟合", "轨迹、偏置、GNSS", "先统一共同 IMU/GNSS 运动；不加入图像/地图误差"],
        ["A", "旋转、时差、路标", "平移固定；地图外循环重建"],
        ["B", "另加平移和 GNSS", "保持共同轨迹稳定，估计杆臂"],
        ["C", "所有主参数、轨迹、偏置和路标", "完整共同平差；每次外循环重关联"],
        ["D", "所有参数", "受限近似 VCE、最后求解与条件协方差"],
    ], [2.3, 6.2, 7.7])
    r.paragraph("LM 用实际/预测下降比接受步长，接受后减小阻尼；非法深度、越界时间或目标不下降则拒绝并增加阻尼。达到尝试上限且从无接受步时失败；已有接受步但后续失败则保留已接受候选并在日志警告，不称为认证成功。")
    r.paragraph("收敛检查参考增量 0.01°、1 mm、0.1 ms，加线性预测变化比例；迭代上限、目标变动和关联改变仍需阅读日志。单凭达到迭代上限不能称精度达标。")
    r.heading("6.1  近似 VCE 与不确定度", 2)
    r.paragraph("本版用固定线性化/IRLS 权下的随机迹探针估计组冗余，按组残差能量更新方差分量；低冗余跳过，更新夹紧在 [0.25,4]。这不是鲁棒非线性情况下严格无偏的 Helmert 方差分量估计。")
    r.paragraph("最后通过路标消元、边缘化其他全局状态得到 123 维外参协方差。去掉外参先验的信息贡献并按示例目标尺度分析特征值；仍条件于偏置先验、边界条件和固定地图。地图相关误差、错误匹配和模型系统偏差可能使实际误差远大于局部标准差。")

    r.heading("7  S6—S7：验证、输出和失败表达")
    r.table([
        ["验证", "与拟合的分离方式/限制"],
        ["GNSS–IMU", "每第五个固定解/匹配速度未参与拟合；计算天线预测残差，不是独立路线认证"],
        ["相机", "最后 20% 图像另建 KLT 轨迹，前半段只估深度，后半段检验预测；拒绝无效深度/视差并报告数量"],
        ["Camera–LiDAR", "留出图像三角化路标与训练面元比较；关联门限和覆盖率同时报告，不能只报筛后距离"],
        ["LiDAR–IMU", "留出逐点时间扫描到训练地图的点面误差；关联条件统计"],
        ["LiDAR–LiDAR", "固定标定结果下的留出重叠点面距离，不在验证中再拟合两云刚体变换"],
        ["Camera–Camera", "图像描述子及图像几何筛选后，评估固定标定/轨迹预测的射线对极代理量；无共视不算通过"],
        ["模拟失锁", "从估计初始状态作无 GNSS 更新 IMU 传播，与留出 RTK 比较；不是独立导航性能认证"],
        ["统计诊断", "白化残差/阈值超限比例，不伪称严格 Baarda 或全局卡方认证"],
    ], [3.2, 13.0])
    r.paragraph("calibration.yaml/json 包含每台外参、时差、固定尺度、局部 7×7 协方差及 weak_parameter_indices。GNSS 为 4×4 杆臂/时差协方差。状态 candidate/weak 都不是 production approved；每个输出都明确 production_approved=false。")
    r.paragraph("S7 默认通过 output/word_report.py 自动生成中文 Word 验证报告，包含原生可编辑公式、变量定义、数据质量、留出与两两验证、求解诊断和配图。生成不依赖 Microsoft Word；目录域可在 Word 中更新。output.write_word_report=false 可关闭自动生成。")
    r.paragraph("已诊断输入/数值错误返回退出码 2 并写 failure.json；已有 calibration.json 的目录会在写日志前拒绝覆盖。其他未捕获异常会给出 traceback 和失败退出，而不是默认零结果。")

    r.heading("8  模块、代码入口与运行")
    r.table([
        ["文件", "主要符号", "职责"],
        ["mscalib/cli.py", "main / run", "命令行、S0—S7 编排与输出状态"],
        ["config.py", "load_setup / load_params", "话题、内参、先验、参数校验"],
        ["geometry/so3.py", "exp / log / jr / jr_inv", "旋转、四元数、右扰动"],
        ["geometry/bspline.py", "SplineTrajectory", "轨迹、导数、局部控制点雅可比"],
        ["io/bag.py", "read_bag / decode_points", "ROS1/ROS2 接口，实际只验证 ROS1"],
        ["frontend/vision.py", "extract_camera_tracks / bearing_inliers", "视觉观测和相对运动"],
        ["frontend/lidar.py", "deskew / icp_relative", "抽稀、去畸变、ICP 初值"],
        ["init/trajectory.py", "initial_trajectory", "静止对准、轨迹与偏置初值"],
        ["init/extrinsics.py", "initialise_extrinsics", "运动/CAD 初始化及明确回退"],
        ["backend/state.py", "Layout / CalibrationState", "列索引、冻结/释放、流形更新"],
        ["backend/associations.py", "build_plane_map / initialise_landmarks", "静态结构和分离的几何关联"],
        ["backend/factors.py", "FactorProblem / Assembler", "观测方程、白化、鲁棒权与稀疏矩阵"],
        ["backend/solver.py", "SchurSystem / solve_lm", "数值求解、VCE、后验"],
        ["validation/checks.py", "validate", "留出与交叉验证"],
        ["output/results.py", "export_all", "结果、元数据、图表和报告"],
        ["output/word_report.py", "write_word_report / main", "独立或自动生成 Word 验证报告"],
        ["output/report_content.py", "build_document / evaluate", "报告正文、门限与判定；排版、配图和 OMML 分模块实现"],
        ["tools", "make_synthetic_bag / evaluate_truth", "只用于示例生成与求解后的真值评估"],
    ], [4.9, 5.6, 5.7])
    r.code(r"""Set-Location D:\codexEdit\mscalib
& .\.venv\Scripts\python.exe -m mscalib data\synthetic_1min\synthetic.bag `
  --params config\solver_demo.yaml --output output\my_new_run
& .\.venv\Scripts\python.exe -m pytest -q
& .\.venv\Scripts\python.exe tools\evaluate_truth.py `
  --calibration output\my_new_run\calibration.json `
  --truth data\synthetic_1min\truth.yaml `
  --output output\my_new_run\truth_evaluation.json""")
    r.code(r"""& .\.venv\Scripts\python.exe -m mscalib.output.word_report `
  --results output\my_new_run --overwrite""")
    r.paragraph("在别的机器可创建虚拟环境并 pip install -e \".[dev]\"。pyproject.toml 提供依赖及 mscalib-calibrate、mscalib-report 控制台入口。生成真值评估或 tests.xml 后可单独重生成 Word 报告，无须重跑标定；已有报告必须显式允许覆盖。项目不要求 ROS 安装，读取由 rosbags 完成。当前实际环境为 Windows / Python 3.14；其他版本须重跑测试。")
    r.paragraph("真实设备必须修改 sensors.yaml。相机分辨率改变时要使用对应内参，不能只缩放图像后沿用旧焦距；LiDAR 时间单位/参考必须核实；旋转轴的 CAD 默认值不能替代可观性。")

    r.heading("9  本次运行：证据与未达标项")
    r.paragraph(f"实际运行目录：{folder}。bag 时长 {calibration['run']['duration_s']:.2f} s，共 "
                f"{sum(calibration['run']['messages'].values())} 条配置话题消息。示例 IMU 200 Hz、GNSS 10 Hz、"
                "相机/LiDAR 5 Hz；针孔 320×200、鱼眼 320×320。")
    r.paragraph("下面全部真值误差是生成器合成真值的求解后比较；真值文件不进入标定器。没有提供真实 bag，所以不能声称达到实车标定性能。")
    rows = [["设备", "旋转误差 °", "平移/杆臂 cm", "|时差误差| ms", "质量/示例门限"]]
    for name, value in truth["sensors"].items():
        if name == "gnss":
            rows.append([name, "不定义", f"{value['lever_error_m'] * 100:.3f}",
                         f"{abs(value['time_error_ms']):.3f}", "单天线杆臂/时差"])
        else:
            rows.append([name, f"{value['rotation_error_deg']:.4f}",
                         f"{value['translation_error_m'] * 100:.3f}",
                         f"{abs(value['time_error_ms']):.3f}",
                         value["candidate_status"] + (" / 达示例限" if value["meets_example_thresholds"] else " / 未达示例限")])
    r.table(rows, [5.0, 2.4, 2.9, 2.5, 3.4])
    r.paragraph("示例门限：旋转 0.1°、外参平移 2 cm、时间 1 ms；GNSS 杆臂目标 3 cm。这是开发测试目标，不是合同承诺。相机在本次数据中仍可为弱解，需加强特征关联、视差/多轴激励、跨相机共视约束及真实数据验证，不能隐藏未达标项。")
    quadratic = [v["local_conditional_nees"] for v in truth["sensors"].values()
                 if "local_conditional_nees" in v]
    r.paragraph(f"真值误差对局部条件协方差的七维二次型范围为 {min(quadratic):.1f}—{max(quadratic):.1f}。"
                "数值偏大进一步表明此条件协方差并不能代表包含地图相关误差和模型偏差的真实精度；"
                "不得将其当作完整 NEES/置信区间覆盖认证。")
    r.paragraph(f"留出 GNSS 三维位置 RMSE：{validation['gnss_imu']['position_m']['rmse'] * 100:.3f} cm。"
                "它是路线观测预测误差，不能与外参绝对位置误差混为一谈。")
    r.picture(folder / "gnss_holdout.png", "图1  实际运行的留出 GNSS 残差")
    r.picture(folder / "solver_cost.png", "图2  接受的 LM 步目标值；不同外循环关联/权变化，不是同一固定目标的全程曲线")
    r.picture(folder / "trajectory.png", "图3  估计 IMU 路线（ENU）")

    r.heading("10  测试、调试与后续开发")
    r.paragraph(f"当前测试集通过 {args.tests} 项。包括 SO(3)/四元数、样条值/导数/雅可比、针孔/鱼眼反投影、"
                "ENU、ROS 大小端/行填充/逐点时间、零时间拒绝、投影和惯性因子导数、Schur 与全法方程一致性、"
                "已有结果不覆盖、纳秒量化下的 5 Hz 抽样、Word 原生公式、报告配置和自动输出阶段。")
    r.paragraph("已知几何的控制实验同时验证针孔、鱼眼和 LiDAR，要求旋转误差 <0.01°、平移 <3 mm、时差 <0.5 ms，并实际检查阈值。该实验使用已知几何检验数学和求解器，不能代替渲染图像前端或实车精度测试。")
    r.table([
        ["症状", "检查/处理"],
        ["输入失败", "话题名称、消息类型、采集时间、分辨率/内参、LiDAR 时间单位、RTK 状态映射"],
        ["初始化不可靠", "静止段、位姿配对、驱动时间基准、ICP 退化；看 CAD_prior 和 motion residual 日志"],
        ["GNSS 时差偏差", "先看仅 IMU/GNSS 预拟合；样条频带、比力单位、杆臂和噪声权，不只增加外参迭代"],
        ["相机弱解", "视差、KLT 漂移、动态物体、畸变、曝光参考、跨相机约束；不能用强先验伪装精度"],
        ["地图残差低但外参错", "地图共用误差、过窄关联门限、单平面/旋转轴退化，独立真值或重复路线复验"],
        ["协方差过小", "检查相关性、地图条件、鲁棒线性化和模型误差，做真实独立重复性/覆盖率评估"],
    ], [4.0, 12.2])
    r.bullets([
        "先用真实 IMU+单 LiDAR+RTK 检查单位和时钟，再逐步加入相机与其他 LiDAR。",
        "实现跨相机共视路标/可靠跨模态对应、动态目标分割、更稳健的视觉前端。",
        "补充多次城市/高速独立路线，统计失败率、重复性和置信区间覆盖率。",
        "再扩展分段随机游走偏置、预积分、双天线、NHC 和在线漂移监控，不将未验证开关宣称为已实现。",
        "移植 C++/Ceres 时保持右扰动、参数列顺序、时间正负、噪声密度和留出规则，并逐因子对照本版测试。",
    ])
    r.heading("参考依据")
    for item in [
        "iKalibr（2025），IEEE Transactions on Robotics，DOI: 10.1109/TRO.2025.3532506。连续时间多传感器标定参考，本程序不是其代码复刻。",
        "Furgale P, Rehder J, Siegwart R. Unified temporal and spatial calibration for multi-sensor systems. IROS, 2013. DOI: 10.1109/IROS.2013.6696514。",
        "Kannala J, Brandt S S. A generic camera model and calibration method for conventional, wide-angle, and fish-eye lenses. TPAMI, 2006. DOI: 10.1109/TPAMI.2006.153。",
        "谢国涛，王帅杰，高铭，等. 基于运动约束的激光雷达与车体坐标系旋转参数标定. 中国公路学报，2024，37(3):259–272。DOI:10.19721/j.cnki.1001-7372.2024.03.015。",
        "杨佳佳，张传伟，周李兵，等. 矿用激光雷达与相机的无目标自动标定方法研究. 工矿自动化，2024，50(10):53–61,89。DOI:10.13272/j.issn.1671-251x.2024070056。",
    ]:
        r.paragraph(item)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    r.doc.save(target)
    print("Saved code-design Word report with native equations:", r.eq_count)


if __name__ == "__main__":
    main()
