"""Content of the Chinese Word validation report (chapters, tables, equations, figures)."""
import datetime
from collections import Counter
from pathlib import Path

import numpy as np
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor
from scipy.stats import chi2

from .report_docx import (DIAG, FAIL, FAILED, FILL, NODATA, OK, PARTIAL, PASS, PASSED, WATCH, ReportDocument,
                          aggregate, fmt, judge, span)

STATUS_ZH = {'candidate': '候选', 'weak': '弱解', 'insufficient_observations': '观测不足'}
INIT_ZH = {'motion_rotation_fit': '运动旋转拟合', 'ICP_handeye': 'ICP 手眼', 'CAD_prior': 'CAD 先验'}
PARAMETER_ZH = ('θx', 'θy', 'θz', 'tx', 'ty', 'tz', 'Δt')
KIND_ZH = {'camera': '相机', 'lidar': 'LiDAR'}
PAIR_STATUS_ZH = {
    'measured': '已评估',
    'insufficient_feature_overlap': '共视特征不足（比值检验后少于 15 对匹配）',
    'insufficient_front_facing_matches': '前向射线匹配不足',
    'image_geometry_ransac_failed': '图像本质矩阵 RANSAC 失败',
    'degenerate_baseline': '两相机光心基线小于 2 cm',
    'no_images': '缺少留出图像',
    'no_descriptors': '未提取到描述子',
}
CHI2_7_95 = float(chi2.ppf(0.95, 7))


def _east_asian(run, font='黑体'):
    properties = run._r.get_or_add_rPr()
    fonts = properties.find(qn('w:rFonts'))
    if fonts is None:
        fonts = OxmlElement('w:rFonts')
        properties.insert(0, fonts)
    fonts.set(qn('w:eastAsia'), font)


def _cm(value):
    return fmt(value, 100.0, 2)


def _kind(sensor):
    return '鱼眼相机' if sensor.startswith('fisheye') else '针孔相机'


def evaluate(run):
    """Judgements shared by the summary and the detailed chapters."""
    v, th = run.validation, run.thresholds
    sensors = run.calibration['sensors']
    e = dict(cameras=[n for n, s in sensors.items() if s['kind'] == 'camera'],
             lidars=[n for n, s in sensors.items() if s['kind'] == 'lidar'])
    gnss = v['gnss_imu']['position_m']
    e['gnss'] = judge(gnss.get('rmse'), th['gnss_holdout_rmse_m'])
    reprojection = v.get('camera_reprojection_px', {})
    e['reprojection'] = {n: judge(reprojection.get(n, {}).get('rmse'), th['camera_holdout_rmse_px'])
                         for n in e['cameras']}
    cross = v.get('camera_lidar', {})
    e['camera_lidar'] = {n: judge((cross.get(n, {}).get('landmark_to_plane_m') or {}).get('rmse'),
                                  th['camera_lidar_rmse_m']) for n in e['cameras']}
    lidar_map = v.get('lidar_imu_map_m', {})
    e['lidar_map'] = {n: judge(lidar_map.get(n, {}).get('rmse'), th['lidar_imu_rmse_m']) for n in e['lidars']}
    e['lidar_pairs'] = {k: judge(x.get('rmse'), th['lidar_lidar_rmse_m'])
                        for k, x in v.get('lidar_lidar', {}).items()}
    e['camera_pairs'] = [k for k, x in v.get('camera_camera', {}).items() if x.get('status') == 'measured']
    groups = v.get('fitting_residual_diagnostics', {})
    e['flagged'] = [k for k, x in groups.items()
                    if x['whitened_rmse'] > th['residual_whitened_rms_flag']
                    or x['fraction_abs_over_3_29'] > th['residual_outlier_fraction_flag']]
    e['status'] = Counter(s['status'] for s in sensors.values())
    e['truth'] = None
    if run.truth:
        truth = run.truth['sensors']
        meets = {n: (truth[n]['rotation_error_deg'] <= run.targets['rot_deg']
                     and truth[n]['translation_error_m'] <= run.targets['pos_m']
                     and abs(truth[n]['time_error_ms']) <= 1000 * run.targets['dt_s'])
                 for n in sensors if n in truth}
        gnss_truth = truth.get('gnss')
        gnss_ok = None
        if gnss_truth is not None:
            gnss_ok = (gnss_truth['lever_error_m'] <= run.targets['lever_m']
                       and abs(gnss_truth['time_error_ms']) <= 1000 * run.targets['dt_s'])
        nees = {n: truth[n].get('local_conditional_nees') for n in sensors if n in truth}
        e['truth'] = dict(meets=meets, gnss_ok=gnss_ok,
                          lidar_ok=sum(meets.get(n, False) for n in e['lidars']),
                          camera_ok=sum(meets.get(n, False) for n in e['cameras']),
                          nees_over=[n for n, x in nees.items() if x is not None and x > CHI2_7_95])
    if run.tests:
        cases = run.tests['cases']
        e['tests'] = (sum(c['outcome'] == 'passed' for c in cases), len(cases))
    else:
        e['tests'] = None
    return e


def summary_rows(run, e):
    v, th = run.validation, run.thresholds
    rows = []
    g = v['gnss_imu']['position_m']
    rows.append(['GNSS–IMU 留出路线复现',
                 f"RMSE {_cm(g.get('rmse'))} cm，中位数 {_cm(g.get('median'))} cm，P95 {_cm(g.get('p95'))} cm"
                 f"（{g.get('count', 0)} 个留出 RTK 固定解历元）",
                 f"RMSE ≤ {th['gnss_holdout_rmse_m'] * 100:.1f} cm", e['gnss']])
    rep = v.get('camera_reprojection_px', {})
    passed = sum(j == PASS for j in e['reprojection'].values())
    rows.append(['相机留出重投影',
                 f"RMSE {span([x.get('rmse') for x in rep.values()])} px，中位数 "
                 f"{span([x.get('median') for x in rep.values()])} px；{passed}/{len(e['cameras'])} 台满足",
                 f"每台 RMSE ≤ {th['camera_holdout_rmse_px']:g} px", aggregate(e['reprojection'].values())])
    cross = v.get('camera_lidar', {})
    stats = [x.get('landmark_to_plane_m') or {} for x in cross.values()]
    rows.append(['Camera–LiDAR 路标–平面',
                 f"RMSE {span([s.get('rmse') for s in stats], 100)} cm，中位数 {span([s.get('median') for s in stats], 100)} cm；"
                 f"匹配比例 {span([x.get('matched_fraction') for x in cross.values()], 100, 0)}%",
                 f"每台 RMSE ≤ {th['camera_lidar_rmse_m'] * 100:.1f} cm", aggregate(e['camera_lidar'].values())])
    lm = v.get('lidar_imu_map_m', {})
    rows.append(['LiDAR–IMU 地图一致性',
                 f"RMSE {span([x.get('rmse') for x in lm.values()], 100)} cm，中位数 "
                 f"{span([x.get('median') for x in lm.values()], 100)} cm，P95 {span([x.get('p95') for x in lm.values()], 100)} cm",
                 f"每台 RMSE ≤ {th['lidar_imu_rmse_m'] * 100:.1f} cm", aggregate(e['lidar_map'].values())])
    ll = v.get('lidar_lidar', {})
    measured = [x for x in ll.values() if x.get('rmse') is not None]
    rows.append(['LiDAR–LiDAR 重叠一致性',
                 f"{len(measured)}/{len(ll)} 对有重叠；RMSE {span([x['rmse'] for x in measured], 100)} cm，"
                 f"中位数 {span([x['median'] for x in measured], 100)} cm",
                 f"每对 RMSE ≤ {th['lidar_lidar_rmse_m'] * 100:.1f} cm", aggregate(e['lidar_pairs'].values())])
    cc = v.get('camera_camera', {})
    rows.append(['Camera–Camera 对极一致性',
                 f"{len(e['camera_pairs'])}/{len(cc)} 对可评估；Sampson 代理中位数 "
                 f"{span([cc[k]['median'] for k in e['camera_pairs']], 1000, 1)} mrad", '—', DIAG])
    outage = v.get('imu_outage', {})
    stats = outage.get('position_error_m') or {}
    rows.append([f"IMU 模拟失锁（{fmt(outage.get('duration_s'), 1, 1)} s）",
                 f"RMSE {_cm(stats.get('rmse'))} cm，P95 {_cm(stats.get('p95'))} cm（{stats.get('count', 0)} 个历元）",
                 '—', DIAG])
    groups = v.get('fitting_residual_diagnostics', {})
    rows.append(['拟合残差统计诊断', f"{len(e['flagged'])}/{len(groups)} 组超过关注线",
                 f"$\\mathrm{{RMS}}_{{w}}$ ≤ {th['residual_whitened_rms_flag']:g}，比例 ≤ "
                 f"{th['residual_outlier_fraction_flag'] * 100:g}%", WATCH if e['flagged'] else OK])
    if e['truth']:
        t = e['truth']
        g = run.truth['sensors'].get('gnss', {})
        verdicts = list(t['meets'].values()) + ([t['gnss_ok']] if t['gnss_ok'] is not None else [])
        verdict = PASS if all(verdicts) else (FAIL if not any(verdicts) else PARTIAL)
        rows.append(['合成真值对比（仅仿真）',
                     f"LiDAR {t['lidar_ok']}/{len(e['lidars'])} 台、相机 {t['camera_ok']}/{len(e['cameras'])} 台满足；"
                     f"GNSS 杆臂 {_cm(g.get('lever_error_m'))} cm、时差 {fmt(abs(g.get('time_error_ms', float('nan'))), 1, 2)} ms",
                     f"{run.targets['rot_deg']:g}°/{run.targets['pos_m'] * 100:g} cm/{run.targets['dt_s'] * 1000:g} ms；"
                     f"杆臂 {run.targets['lever_m'] * 100:g} cm", verdict])
    if e['tests']:
        passed, total = e['tests']
        rows.append(['软件单元/集成测试', f'{passed}/{total} 通过', '全部通过', PASSED if passed == total else FAILED])
    return [[str(k + 1)] + row for k, row in enumerate(rows)]


def cover(doc, run, e):
    cal = run.calibration
    meta = cal.get('run', {})
    for _ in range(3):
        doc.doc.add_paragraph()
    for text, size in (('车载多传感器联合标定', 24), ('验 证 报 告', 26)):
        paragraph = doc.doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run_ = paragraph.add_run(text)
        run_.bold = True
        run_.font.size = Pt(size)
        run_.font.color.rgb = RGBColor(0x1F, 0x38, 0x64)
        _east_asian(run_)
    doc.para(f"IMU + {len(e['cameras'])} 台相机（针孔/鱼眼） + {len(e['lidars'])} 台 LiDAR + RTK GNSS",
             'NoteText', align='c', size=11)
    doc.doc.add_paragraph()
    messages = meta.get('messages') or {}
    sha = lambda key: (meta.get(key) or '—')[:16] + ('…' if meta.get(key) else '')
    truth = '已提供（仅合成数据；求解完成后独立比较，未参与标定）' if run.truth else '未提供'
    rows = [
        ['报告对象', f"联合标定候选结果 calibration.json（schema v{cal.get('schema_version', '?')}）"],
        ['输入数据', f"{Path(meta.get('bag', '—')).name}；SHA-256 {sha('bag_sha256')}"],
        ['传感器清单', f"{Path(meta.get('manifest', '—')).name}；SHA-256 {sha('manifest_sha256')}"],
        ['数据时长 / 消息数', f"{fmt(meta.get('duration_s'), 1, 2)} s / {sum(messages.values()) if messages else '—'} 条"],
        ['标定程序', f"mscalib {meta.get('program_version', '?')}（{cal.get('implementation', '')}）"],
        ['标定耗时', f"{fmt(meta.get('elapsed_s'), 1, 1)} s"],
        ['结果目录', str(run.folder)],
        ['参考系与约定', f"{cal.get('reference_frame', 'imu')} 参考系；{cal.get('time_convention', '')}；尺度固定 1"],
        ['合成真值评估', truth],
        ['结果状态', '候选结果，未经生产认证（production_approved = false）'],
        ['报告生成时间', datetime.datetime.now().strftime('%Y-%m-%d %H:%M')],
    ]
    doc.table('报告基本信息', ['项目', '内容'], rows, [4.0, 12.4], align=['c', 'l'])
    doc.note('说明：本报告由程序根据结果目录中的 JSON 文件自动生成。验证使用同一记录中的留出观测和跨传感器几何一致性，'
             '可以发现明显的标定、时间同步和关联错误，但不能替代独立路线、重复采集和实车基准。'
             '全部门限均为可配置的示例值，并非产品精度承诺。')
    doc.page_break()
    doc.para('目  录', 'CaptionText', size=14)
    doc.toc()


def chapter_summary(doc, run, e):
    doc.chapter('1  验证结论摘要', '1')
    doc.section('1.1  总体结论')
    status = e['status']
    nc, nl = len(e['cameras']), len(e['lidars'])
    doc.para(f"本报告验证结果目录 {run.folder.name} 中的联合标定候选结果。标定对象为 {nc + nl} 台外部传感器"
             f"（相机 {nc} 台、LiDAR {nl} 台）相对 IMU 的外参与时间偏移，以及单天线 RTK GNSS 的杆臂与时间偏移；"
             f"外参尺度固定为 1，不参与估计。质量状态：候选 {status.get('candidate', 0)} 台、弱解 {status.get('weak', 0)} 台、"
             f"观测不足 {status.get('insufficient_observations', 0)} 台；全部结果 production_approved = false。")
    rows = summary_rows(run, e)
    verdicts = Counter(row[-1] for row in rows)
    doc.para(f"按门限判定的验证项中，{verdicts.get(PASS, 0) + verdicts.get(PASSED, 0)} 项满足、"
             f"{verdicts.get(PARTIAL, 0)} 项部分满足、{verdicts.get(FAIL, 0) + verdicts.get(FAILED, 0)} 项未满足；"
             f"另有 {verdicts.get(DIAG, 0)} 项仅作诊断，{verdicts.get(WATCH, 0)} 项需关注。"
             "多传感器验证项中，全部设备或设备对满足且覆盖完整才记为“满足”；部分满足或仍有未评估项记为“部分满足”。")
    if e['truth']:
        t = e['truth']
        g = run.truth['sensors'].get('gnss', {})
        doc.para(f"合成真值（仅仿真数据，求解完成后独立比较）显示：LiDAR {t['lidar_ok']}/{nl} 台、相机 {t['camera_ok']}/{nc} 台"
                 f"同时满足旋转 {run.targets['rot_deg']:g}°、平移 {run.targets['pos_m'] * 100:g} cm、时间偏移 "
                 f"{run.targets['dt_s'] * 1000:g} ms 的示例门限；GNSS 杆臂误差 {_cm(g.get('lever_error_m'))} cm、"
                 f"时间偏移误差 {fmt(abs(g.get('time_error_ms', float('nan'))), 1, 2)} ms。")
    good, bad = [], []
    if e['truth'] and e['truth']['lidar_ok'] == nl and nl:
        good.append('LiDAR 外参在仿真真值上达到示例门限')
    elif status.get('candidate', 0):
        good.append(f"{status.get('candidate', 0)} 台设备状态为候选")
    if e['truth'] and e['truth']['gnss_ok']:
        good.append('GNSS 杆臂与时间偏移达到示例门限')
    weak = [n for n, s in run.calibration['sensors'].items() if s['status'] != 'candidate']
    if weak:
        kinds = Counter(KIND_ZH[run.calibration['sensors'][n]['kind']] for n in weak)
        bad.append('、'.join(f'{k} {c} 台' for k, c in kinds.items()) + '为弱解或观测不足，其外参不应使用')
    text = '**结论：**本次结果不能直接用于生产。'
    if good:
        text += '；'.join(good) + '，可作为后续独立实车验证的候选初值。'
    if bad:
        text += '；'.join(bad) + '。'
    text += '在完成第 9 章所列改进、重复采集和独立基准验证之前，不得将任何结果写入生产配置。'
    doc.para(text)
    doc.section('1.2  验证项汇总')
    doc.table('验证项与判定结果', ['序号', '验证项', '主要结果', '判定依据', '判定'], rows,
              [1.0, 3.3, 6.9, 3.3, 1.9], align=['c', 'l', 'l', 'l', 'c'], judge_col=4,
              note='判定统计量统一采用 RMSE：它对关联错误和跟踪漂移形成的长尾敏感，结论偏保守；中位数和 P95 一并列出，'
                   '用于区分整体偏差与少量离群。门限见表 2-2。')
    doc.section('1.3  主要问题与风险')
    issues = []
    v = run.validation
    if aggregate(e['reprojection'].values()) != PASS:
        rep = v.get('camera_reprojection_px', {})
        ratio = [x['rmse'] / x['median'] for x in rep.values() if x.get('rmse') and x.get('median')]
        issues.append(f"相机：{sum(j == PASS for j in e['reprojection'].values())}/{nc} 台满足留出重投影门限；RMSE 约为中位数的 "
                      f"{span(ratio, 1, 1)} 倍，说明误差呈长尾（跟踪漂移、短轨迹三角化误差）。"
                      "相机外参不确定度超出示例目标，状态为弱解时不得使用。")
    lm = v.get('lidar_imu_map_m', {})
    if aggregate(e['lidar_map'].values()) != PASS and lm:
        text = (f"LiDAR：地图点面距离中位数仅 {span([x['median'] for x in lm.values()], 100)} cm，但 RMSE 为 "
                f"{span([x['rmse'] for x in lm.values()], 100)} cm。面元/最近邻关联、面元厚度、测距噪声和轨迹误差均可能形成长尾。")
        if e['truth'] and e['truth']['lidar_ok'] == nl:
            text += '仿真真值表明 LiDAR 外参满足示例门限，但几何验证仍超限，不能将验证 RMSE 直接等同于外参误差。'
        text += '实车数据没有真值时，应先排查关联与环境变化，再判断外参是否异常。'
        issues.append(text)
    if aggregate(e['camera_lidar'].values()) != PASS:
        cross = v.get('camera_lidar', {})
        medians = [(x.get('landmark_to_plane_m') or {}).get('median') for x in cross.values()]
        issues.append(f"Camera–LiDAR：留出路标到面元距离的中位数为 {span(medians, 100)} cm。留出路标来自较短的 KLT 轨迹，"
                      '三角化深度误差可能较大；该项混合了外参、轨迹、路标及面元关联的影响，不能单独区分相机外参误差。'
                      '建议增加图像边缘与投影点云的一致性检验。')
    if len(e['camera_pairs']) < 0.25 * max(1, len(v.get('camera_camera', {}))):
        issues.append(f"Camera–Camera：仅 {len(e['camera_pairs'])}/{len(v.get('camera_camera', {}))} 对相机在同一时刻有足够共视特征，"
                      '多数相机对未评估；“未评估”不等于通过。')
    if e['truth'] and e['truth']['nees_over']:
        issues.append(f"不确定度：{len(e['truth']['nees_over'])}/{nc + nl} 台设备的 NEES 超过 χ²(7) 的 95% 分位 "
                      f"{CHI2_7_95:.2f}，输出的局部条件协方差偏乐观，不能当作真实精度。")
    if e['flagged']:
        cameras = sum(run.calibration['sensors'].get(k, {}).get('kind') == 'camera' for k in e['flagged'])
        issues.append(f"统计诊断：{len(e['flagged'])} 个观测组的白化残差超过关注线（其中相机组 {cameras} 个），"
                      '噪声模型或数据关联仍需改进。')
    issues.append('数据代表性：验证基于单次记录；留出数据与拟合数据来自同一路线，不能证明重复性、跨场景稳健性或实车精度。')
    doc.bullets(issues)


def chapter_methods(doc, run, e):
    th, q = run.thresholds, run.quality or {}
    doc.chapter('2  验证范围、数据划分与方法', '2')
    doc.section('2.1  被验证的参数')
    doc.para('每台外部传感器 S 的外参定义为“传感器系到 IMU 系”的刚体变换，时间偏移定义为传感器时间加偏移得到 IMU 时间：')
    doc.equation(r'\mathbf{x}^{I}=\mathbf{R}_{IS}\mathbf{x}^{S}+\mathbf{p}_{IS},\quad t_{I}=t_{S}+\Delta t_{S}')
    doc.where([(r'\mathbf{x}^{S}', '同一空间点在传感器坐标系 S 中的坐标，m'),
               (r'\mathbf{x}^{I}', '该点在 IMU 坐标系 I 中的坐标，m'),
               (r'\mathbf{R}_{IS}', 'S 系到 I 系的旋转矩阵（输出为 Hamilton 四元数 wxyz）'),
               (r'\mathbf{p}_{IS}', '传感器原点在 IMU 系中的坐标，m'),
               (r't_{S},\ t_{I}', '传感器时间戳及其对应的 IMU 时间，s'),
               (r'\Delta t_{S}', '待验证的传感器时间偏移，s')])
    doc.para(f"{len(e['cameras'])} 台相机与 {len(e['lidars'])} 台 LiDAR 各有 3 个旋转、3 个平移和 1 个时间偏移参数；"
             f"GNSS 另有 3 个杆臂和 1 个时间偏移参数，共 {7 * (len(e['cameras']) + len(e['lidars'])) + 4} 个主参数。"
             '单天线 GNSS 不定义姿态；轨迹控制点、IMU 零偏和视觉路标为辅助参数，不在本报告中逐项验证。')
    doc.section('2.2  数据集与留出划分')
    timing = q.get('timing', {})
    cams = [timing[n]['count'] for n in e['cameras'] if n in timing]
    cam_hold = [c - max(5, int(0.8 * c)) for c in cams]
    gnss_total = timing.get('gnss', {}).get('count')
    gnss_hold = -(-gnss_total // run.holdout_every) if gnss_total else None
    lidar_hold = [run.validation.get('lidar_imu_map_m', {}).get(n, {}).get('heldout_scans') for n in e['lidars']]
    rows = [
        ['GNSS 位置/速度', f"每 {run.holdout_every} 个历元中的其余历元（浮点解按协方差膨胀参与）",
         f"从索引 0 起每隔 {run.holdout_every} 个历元（共 {gnss_hold if gnss_hold else '—'} 个），其中 RTK 固定解 "
         f"{run.validation['gnss_imu']['position_m'].get('count', 0)} 个用于验证", '与留出时刻相邻 10 ms 内的速度观测同时剔除'],
        ['相机图像', f"前 80% 图像（每台 {span([c - h for c, h in zip(cams, cam_hold)], 1, 0)} 帧）",
         f"后 20% 图像（每台 {span(cam_hold, 1, 0)} 帧），重新提取 KLT 轨迹", '留出轨迹不参与路标三角化与平差'],
        ['LiDAR 扫描', '除每第 5 帧外的扫描；其中每第 7 帧只用于构建面元地图', f"每第 5 帧（每台 {span(lidar_hold, 1, 0)} 帧）",
         '建图扫描不再作为点面拟合点；留出扫描只与地图比较'],
        ['IMU', '全部样本（每 2 个样本平均后进入平差）', '模拟失锁时重新积分原始样本', '零偏取平差估计值'],
    ]
    doc.table('拟合数据与留出验证数据的划分', ['数据流', '平差（拟合）使用', '验证（留出）使用', '说明'], rows,
              [2.4, 4.9, 5.0, 4.1], align=['c', 'l', 'l', 'l'])
    doc.section('2.3  验证指标的数学定义')
    doc.section('2.3.1  统计量', 3)
    doc.equation(r'\mathrm{RMSE}=\sqrt{\frac{1}{N}\sum_{i=1}^{N}{e_{i}^{2}}},\quad \mathrm{P95}=Q_{0.95}\left(\left\{e_{i}\right\}_{i=1}^{N}\right)')
    doc.where([(r'e_{i}', '第 i 个验证误差（标量；单位随验证项为 cm、px 或 mrad）'),
               (r'N', '参与统计的误差个数'),
               (r'Q_{0.95}', '样本 95% 分位数（线性插值），即 P95；中位数为 50% 分位数')])
    doc.section('2.3.2  GNSS–IMU 留出路线复现', 3)
    doc.para('用标定得到的连续时间轨迹、GNSS 杆臂和时间偏移，预测留出历元的天线位置，并与 RTK 固定解比较：')
    doc.equation(r'\mathbf{e}_{G,j}=\mathbf{p}_{I}^{W}(\tau_{j})+\mathbf{R}_{WI}(\tau_{j})\,\mathbf{l}_{IG}-\tilde{\mathbf{p}}_{G,j}^{W},\quad \tau_{j}=t_{j}+\Delta t_{G},\quad e_{G,j}=\left\lVert\mathbf{e}_{G,j}\right\rVert')
    doc.where([(r'\mathbf{p}_{I}^{W}(\tau)', 'τ 时刻 IMU 原点在局部 ENU 世界系 W 中的位置，m'),
               (r'\mathbf{R}_{WI}(\tau)', 'τ 时刻 IMU 系到世界系的旋转'),
               (r'\mathbf{l}_{IG}', 'GNSS 天线相位中心在 IMU 系中的杆臂，m'),
               (r't_{j},\ \Delta t_{G}', '第 j 个留出历元的 GNSS 采集时间及 GNSS 时间偏移，s'),
               (r'\tau_{j}', '对应的 IMU 时间，s'),
               (r'\tilde{\mathbf{p}}_{G,j}^{W}', '第 j 个留出历元的 RTK 天线位置观测，m'),
               (r'\mathbf{e}_{G,j},\ e_{G,j}', '三维误差向量及其模，m（报告中换算为 cm）')])
    doc.note('该误差同时包含 RTK 观测噪声和轨迹内插误差，不等同于外参误差；留出历元与拟合历元来自同一路线，不是独立路线测试。')
    doc.section('2.3.3  相机留出重投影', 3)
    doc.para('最后 20% 的图像不参与标定。程序在这些图像上重新提取 KLT 轨迹；每条轨迹用前一半观测和已标定的相机位姿三角化路标，'
             '再预测后一半观测的像素位置。相机位姿由外参、时间偏移和 IMU 轨迹得到：')
    doc.equation(r'\mathbf{R}_{WC}(t)=\mathbf{R}_{WI}(t+\Delta t_{C})\,\mathbf{R}_{IC},\quad \mathbf{o}(t)=\mathbf{p}_{I}^{W}(t+\Delta t_{C})+\mathbf{R}_{WI}(t+\Delta t_{C})\,\mathbf{p}_{IC}')
    doc.equation(r'\mathbf{X}^{W}=\left(\sum_{k=1}^{m}{\mathbf{P}_{k}}\right)^{-1}\sum_{k=1}^{m}{\mathbf{P}_{k}\mathbf{o}_{k}},\quad \mathbf{P}_{k}=\mathbf{I}_{3}-\mathbf{b}_{k}^{W}\left(\mathbf{b}_{k}^{W}\right)^{T},\quad \mathbf{b}_{k}^{W}=\mathbf{R}_{WC}(t_{k})\,\mathbf{b}_{k}')
    doc.equation(r'\mathbf{X}_{k}^{C}=\mathbf{R}_{WC}^{T}(t_{k})\left(\mathbf{X}^{W}-\mathbf{o}_{k}\right),\quad e_{C,k}=\left\lVert\pi\left(\mathbf{X}_{k}^{C};\mathbf{K},\boldsymbol{\kappa}\right)-\tilde{\mathbf{u}}_{k}\right\rVert,\quad k=m+1,\ldots,n')
    doc.where([(r'\mathbf{R}_{IC},\ \mathbf{p}_{IC},\ \Delta t_{C}', '待验证的相机外参（相机系到 IMU 系的旋转、平移，m）与时间偏移，s'),
               (r'\mathbf{R}_{WC}(t),\ \mathbf{o}(t)', r't 时刻相机在世界系中的姿态与光心位置；$\mathbf{o}_{k}=\mathbf{o}(t_{k})$'),
               (r'\mathbf{b}_{k}', '第 k 个观测像素经内参与畸变模型反投影得到的单位射线（相机系）'),
               (r'\mathbf{b}_{k}^{W},\ \mathbf{P}_{k}', r'该射线在世界系中的方向及与之正交的投影矩阵；$\mathbf{I}_{3}$ 为 3×3 单位阵'),
               (r't,\ t_{k}', '相机采集时间及第 k 个关键帧的相机时间戳，s；姿态查询时加相机时间偏移'),
               (r'n,\ m', '轨迹在留出图像中的关键帧观测数，及用于三角化的前一半观测数（至少 2）'),
               (r'\mathbf{X}^{W},\ \mathbf{X}_{k}^{C}', '三角化路标的世界坐标及其在第 k 帧相机系中的坐标，m'),
               (r'\pi(\cdot;\mathbf{K},\boldsymbol{\kappa})', r'针孔 radtan 或 Kannala–Brandt 鱼眼投影；$\mathbf{K}$ 为内参矩阵，$\boldsymbol{\kappa}$ 为畸变系数'),
               (r'\tilde{\mathbf{u}}_{k},\ e_{C,k}', 'KLT 观测像素及其重投影误差，px')])
    doc.note('三角化段深度小于 0.5 m、预测段深度小于 0.2 m 或距离超过 100 m 的轨迹被拒绝，数量列于第 5 章。'
             '像素误差同时包含跟踪噪声和三角化误差。')
    doc.section('2.3.4  Camera–LiDAR 路标–平面一致性', 3)
    doc.equation(r'd_{CL}=\left|\mathbf{n}_{j}^{T}\left(\mathbf{X}^{W}-\mathbf{c}_{j}\right)\right|')
    doc.where([(r'\mathbf{X}^{W}', '2.3.3 节由留出图像三角化得到的路标，m'),
               (r'\mathbf{n}_{j},\ \mathbf{c}_{j}', '训练扫描构建的面元单位法向与质心（世界系），在 0.8 m 关联门限内与路标匹配'),
               (r'd_{CL}', '路标到面元的距离，m')])
    doc.note('该指标依赖路标三角化精度与面元关联，属于条件诊断，不是外参真值误差；同时报告匹配比例。')
    doc.section('2.3.5  LiDAR–IMU 地图一致性', 3)
    doc.equation(r'\mathbf{q}_{k}^{W}=\mathbf{R}_{WI}(\tau_{k})\left(\mathbf{R}_{IL}\mathbf{p}_{k}^{L}+\mathbf{p}_{IL}\right)+\mathbf{p}_{I}^{W}(\tau_{k}),\quad \tau_{k}=t_{k}+\Delta t_{L},\quad d_{k}=\left|\mathbf{n}_{j}^{T}\left(\mathbf{q}_{k}^{W}-\mathbf{c}_{j}\right)\right|')
    doc.where([(r'\mathbf{p}_{k}^{L},\ t_{k}', '留出扫描中第 k 点在 LiDAR 系中的坐标（m）及其逐点采集时间（s）'),
               (r'\mathbf{R}_{IL},\ \mathbf{p}_{IL},\ \Delta t_{L}', '待验证的 LiDAR 外参与时间偏移'),
               (r'\mathbf{q}_{k}^{W}', '按逐点时间去畸变后的世界系坐标，m'),
               (r'\mathbf{n}_{j},\ \mathbf{c}_{j}', '在 0.5 m 关联门限内匹配的训练地图面元法向与质心'),
               (r'd_{k}', '点到面距离，m')])
    doc.note('每帧留出扫描最多取 500 点；距离包含测距噪声、面元厚度和关联误差。')
    doc.section('2.3.6  LiDAR–LiDAR 重叠一致性', 3)
    doc.equation(r'd_{ab,k}=\left|\mathbf{n}_{b,m}^{T}\left(\mathbf{q}_{a,k}^{W}-\mathbf{q}_{b,m}^{W}\right)\right|,\quad m=\arg\,\min_{l}\left\lVert\mathbf{q}_{a,k}^{W}-\mathbf{q}_{b,l}^{W}\right\rVert')
    doc.where([(r'\mathbf{q}_{a,k}^{W}', 'LiDAR a 留出扫描中第 k 点的世界坐标（用 a 的外参和轨迹变换），m'),
               (r'\mathbf{q}_{b,m}^{W}', '时间最近（相差不超过 0.2 s）的 LiDAR b 留出扫描中的最近邻点，需距离小于 0.7 m 且邻域为平面'),
               (r'\mathbf{n}_{b,m}', 'b 点云在该点处由 12 个近邻 PCA 估计的单位法向'),
               (r'd_{ab,k}', '点到局部平面的距离，m')])
    doc.note('两台 LiDAR 均直接用已标定外参变换到世界系，验证时不再拟合两云之间的刚体变换；每台取 3 帧留出扫描、每帧最多 2000 点。')
    doc.section('2.3.7  Camera–Camera 对极一致性', 3)
    doc.equation(r'\mathbf{R}_{ba}=\mathbf{R}_{WC_{b}}^{T}\mathbf{R}_{WC_{a}},\quad \mathbf{t}_{ab}=\mathbf{R}_{WC_{b}}^{T}\left(\mathbf{o}_{a}-\mathbf{o}_{b}\right),\quad \mathbf{E}_{ab}=\left[\mathbf{t}_{ab}\right]_{\times}\mathbf{R}_{ba}')
    doc.equation(r's_{i}=\frac{\left|\mathbf{b}_{b,i}^{T}\mathbf{E}_{ab}\mathbf{b}_{a,i}\right|}{\sqrt{\left\lVert\mathbf{E}_{ab}\mathbf{b}_{a,i}\right\rVert^{2}+\left\lVert\mathbf{E}_{ab}^{T}\mathbf{b}_{b,i}\right\rVert^{2}}}')
    doc.where([(r'\mathbf{R}_{WC_{a}},\ \mathbf{o}_{a}', '相机 a 在其留出图像时刻的姿态与光心（由外参、时间偏移和轨迹计算）；b 同理'),
               (r'\mathbf{R}_{ba},\ \mathbf{t}_{ab}', 'a 系到 b 系的相对旋转，以及 a 光心在 b 系中的位置，m'),
               (r'\left[\cdot\right]_{\times},\ \mathbf{E}_{ab}', '反对称矩阵运算，及由标定结果预测的本质矩阵'),
               (r'\mathbf{b}_{a,i},\ \mathbf{b}_{b,i}', '第 i 对 ORB 匹配点的单位射线'),
               (r's_{i}', '一阶几何（Sampson）距离代理，近似为射线角误差，rad（报告中换算为 mrad）')])
    doc.note('匹配先经描述子比值检验和仅基于图像的本质矩阵 RANSAC 过滤，再用标定结果评估；共视不足的相机对标记为“未评估”，不视为通过。')
    doc.section('2.3.8  IMU 模拟失锁', 3)
    doc.equation(r'\bar{\boldsymbol{\omega}}_{k}=\frac{\tilde{\boldsymbol{\omega}}_{k}+\tilde{\boldsymbol{\omega}}_{k+1}}{2}-\mathbf{b}_{g},\quad \bar{\mathbf{f}}_{k}=\frac{\tilde{\mathbf{f}}_{k}+\tilde{\mathbf{f}}_{k+1}}{2}-\mathbf{b}_{a}')
    doc.equation(r'\mathbf{a}_{k}=\mathbf{R}_{k}\mathrm{Exp}\left(\frac{\bar{\boldsymbol{\omega}}_{k}\Delta t}{2}\right)\bar{\mathbf{f}}_{k}+\mathbf{g}^{W},\quad \mathbf{p}_{k+1}=\mathbf{p}_{k}+\mathbf{v}_{k}\Delta t+\frac{1}{2}\mathbf{a}_{k}\Delta t^{2}')
    doc.equation(r'\mathbf{v}_{k+1}=\mathbf{v}_{k}+\mathbf{a}_{k}\Delta t,\quad \mathbf{R}_{k+1}=\mathbf{R}_{k}\mathrm{Exp}\left(\bar{\boldsymbol{\omega}}_{k}\Delta t\right),\quad e_{O,j}=\left\lVert\mathbf{p}(\tau_{j})+\mathbf{R}(\tau_{j})\,\mathbf{l}_{IG}-\tilde{\mathbf{p}}_{G,j}^{W}\right\rVert')
    doc.where([(r'\tilde{\boldsymbol{\omega}}_{k},\ \tilde{\mathbf{f}}_{k}', '第 k 个 IMU 样本的陀螺角速度（rad/s）与比力（m/s²）'),
               (r'\mathbf{b}_{g},\ \mathbf{b}_{a}', '平差估计的陀螺与加速度计零偏'),
               (r'\Delta t', '相邻 IMU 样本的时间间隔，s'),
               (r'\mathbf{R}_{k},\ \mathbf{v}_{k},\ \mathbf{p}_{k}', '积分得到的姿态、速度（m/s）与位置（m）；初值取估计轨迹在失锁起点的状态'),
               (r'\mathbf{g}^{W}', r'世界系重力加速度 (0, 0, −9.80665) m/s²；$\mathrm{Exp}$ 为 SO(3) 指数映射'),
               (r'e_{O,j}', '失锁窗口内留出 RTK 历元的天线位置误差，m（其余符号同 2.3.2 节）')])
    doc.note('从记录中点开始的 5 s 内不使用任何 GNSS 更新；初始状态与零偏来自同一记录的平差结果，因此只作诊断。')
    doc.section('2.3.9  白化残差诊断', 3)
    doc.equation(r'\bar{\mathbf{r}}=\mathbf{L}^{-1}\mathbf{r},\quad \mathbf{\Sigma}=\mathbf{L}\mathbf{L}^{T},\quad \mathrm{RMS}_{w}=\sqrt{\frac{1}{n}\sum_{i=1}^{n}{\bar{r}_{i}^{2}}},\quad f_{3.29}=\frac{n_{\left|\bar{r}\right|>3.29}}{n}')
    doc.where([(r'\mathbf{r},\ \mathbf{\Sigma}', '某观测组在最终线性化点的原始残差块（拟合数据）及其测量协方差'),
               (r'\mathbf{L}', '协方差的 Cholesky 下三角因子'),
               (r'\bar{\mathbf{r}},\ \bar{r}_{i}', '白化残差及其第 i 个标量分量（无量纲）'),
               (r'n,\ n_{\left|\bar{r}\right|>3.29}', '组内标量分量总数，及绝对值超过 3.29 的分量数'),
               (r'\mathrm{RMS}_{w},\ f_{3.29}', '白化残差 RMS，及超限比例（3.29 为双侧 0.1% 正态分位）')])
    doc.note('若噪声模型正确且无粗差，应有 RMS_w≈1、f≈0.1%。该统计使用拟合数据并受鲁棒核影响，不是严格的 Baarda w 检验。')
    doc.section('2.3.10  合成真值误差与 NEES（仅仿真数据）', 3)
    doc.equation(r'e_{\theta}=\left\lVert\mathrm{Log}\left(\hat{\mathbf{R}}_{IS}^{T}\mathbf{R}_{IS}^{*}\right)\right\rVert,\quad e_{p}=\left\lVert\hat{\mathbf{p}}_{IS}-\mathbf{p}_{IS}^{*}\right\rVert,\quad e_{t}=\left|\Delta\hat{t}_{S}-\Delta t_{S}^{*}\right|')
    doc.equation(r'\boldsymbol{\delta}_{S}=\left(\mathrm{Log}\left(\hat{\mathbf{R}}_{IS}^{T}\mathbf{R}_{IS}^{*}\right),\ \mathbf{p}_{IS}^{*}-\hat{\mathbf{p}}_{IS},\ \Delta t_{S}^{*}-\Delta\hat{t}_{S}\right),\quad \epsilon_{S}=\boldsymbol{\delta}_{S}^{T}\mathbf{\Sigma}_{S}^{-1}\boldsymbol{\delta}_{S}')
    doc.where([(r'\hat{\mathbf{R}}_{IS},\ \hat{\mathbf{p}}_{IS},\ \Delta\hat{t}_{S}', '标定输出的旋转、平移与时间偏移'),
               (r'\mathbf{R}_{IS}^{*},\ \mathbf{p}_{IS}^{*},\ \Delta t_{S}^{*}', '仿真生成器记录的真值（truth.yaml）'),
               (r'\mathrm{Log}', 'SO(3) 对数映射，返回旋转向量，rad'),
               (r'e_{\theta},\ e_{p},\ e_{t}', '旋转角、平移与时间偏移误差；式中使用 rad、m、s，表中换算为 °、cm、ms'),
               (r'\boldsymbol{\delta}_{S}', '7 维列向量：右扰动旋转 3 维（rad）、平移 3 维（m）、时间偏移 1 维（s），与协方差单位一致'),
               (r'\mathbf{\Sigma}_{S},\ \epsilon_{S}', f'输出的 7×7 局部协方差及 NEES；在线性化有效、误差近似零均值高斯且协方差一致时，'
                                                    f'$\\epsilon_{{S}}$ 近似服从 χ²(7)，95% 分位为 {CHI2_7_95:.2f}')])
    doc.note('真值只在求解完成后由 tools/evaluate_truth.py 读取，标定程序不使用真值。')
    doc.section('2.3.11  可观性特征值', 3)
    doc.equation(r'\mathbf{S}=\mathrm{diag}\left(s_{1},\ldots,s_{p}\right),\quad \lambda_{i}=\mathrm{eig}_{i}\left(\mathbf{S}\,\mathbf{H}_{d}\,\mathbf{S}\right),\quad \sigma_{i}\approx\frac{1}{\sqrt{\lambda_{i}}}')
    doc.where([(r'\mathbf{H}_{d}', '边缘化轨迹、路标等辅助参数并去除外参先验后的主参数数据信息矩阵'),
               (r'p,\ s_{i}', f"主参数个数，及第 i 个参数的目标精度（旋转 {run.targets['rot_deg']:g}°、平移 {run.targets['pos_m'] * 100:g} cm、"
                              f"时差 {run.targets['dt_s'] * 1000:g} ms、杆臂 {run.targets['lever_m'] * 100:g} cm）；计算前统一换算为 rad、m、s"),
               (r'\mathbf{S},\ \lambda_{i}', '尺度矩阵，及尺度化信息矩阵的第 i 个特征值'),
               (r'\sigma_{i}', r'沿对应特征向量方向、仅由数据决定的标准差（以目标精度为单位）；$\lambda_{i}<1$ 表示达不到目标精度')])
    doc.section('2.4  判定规则与门限')
    rows = [
        ['GNSS–IMU 留出复现', '三维误差 RMSE', f"≤ {th['gnss_holdout_rmse_m'] * 100:.1f} cm", '设计文档：固定解段 2–3 cm'],
        ['相机留出重投影', '每台相机 RMSE', f"≤ {th['camera_holdout_rmse_px']:g} px", '设计文档：重投影 ≤ 1 px'],
        ['Camera–LiDAR', '每台相机路标–平面 RMSE', f"≤ {th['camera_lidar_rmse_m'] * 100:.1f} cm", '设计文档：约 3 cm'],
        ['LiDAR–IMU', '每台 LiDAR 点面 RMSE', f"≤ {th['lidar_imu_rmse_m'] * 100:.1f} cm", '设计文档：平面厚度约 3 cm'],
        ['LiDAR–LiDAR', '每对 LiDAR 点面 RMSE', f"≤ {th['lidar_lidar_rmse_m'] * 100:.1f} cm", '设计文档：2–3 cm'],
        ['Camera–Camera', 'Sampson 代理', '—', '仅诊断：自然场景中共视有限'],
        ['IMU 模拟失锁', '天线位置误差', '—', '仅诊断：初值来自同一记录'],
        ['白化残差', '$\\mathrm{RMS}_{w}$、$f_{3.29}$',
         f"关注线 {th['residual_whitened_rms_flag']:g} / {th['residual_outlier_fraction_flag'] * 100:g}%", '高斯模型：1 / 0.1%'],
        ['合成真值（仅仿真）', '$e_{\\theta}$、$e_{p}$、$e_{t}$',
         f"{run.targets['rot_deg']:g}°、{run.targets['pos_m'] * 100:g} cm、{run.targets['dt_s'] * 1000:g} ms；"
         f"杆臂 {run.targets['lever_m'] * 100:g} cm", 'validation.targets 示例目标'],
    ]
    doc.table('判定统计量与示例门限', ['验证项', '判定统计量', '示例门限', '来源 / 说明'], rows, [3.4, 4.0, 4.2, 4.8],
              align=['l', 'l', 'c', 'l'],
              note='门限来自算法设计文档验收矩阵的建议起点，可在参数文件 validation.report_thresholds 中修改；'
                   '修改后应在报告中如实说明，不得为“通过”而事后放宽。')
    if not ((run.config or {}).get('validation') or {}).get('report_thresholds'):
        doc.note('本次运行未记录 report_thresholds，本报告采用当前程序的默认示例门限。'
                 '这些门限只用于离线报告判定，没有改动已有标定结果。')


def chapter_quality(doc, run, e, figures):
    q = run.quality
    doc.chapter('3  数据质量检查（S0）', '3')
    if not q:
        doc.para('结果目录中没有 data_quality.json，本章无法生成。')
        return
    doc.section('3.1  采样频率与时间戳连续性')
    rows = []
    for name, item in q['timing'].items():
        rows.append([name, str(item['count']), fmt(item['rate_hz'], 1, 2), fmt(item['median_period_s'], 1000, 1),
                     fmt(item['max_gap_s'], 1000, 1), str(item.get('large_gaps', item.get('gaps_over_3x', 0)))])
    factor = next(iter(q['timing'].values())).get('gap_threshold_factor', run.quality_params['max_gap_factor'])
    doc.table('各数据流的采样统计（采集时间戳）', ['数据流', '消息数', '频率 (Hz)', '中位周期 (ms)', '最大间隔 (ms)', '大间隔次数'],
              rows, [4.2, 2.0, 2.4, 2.7, 2.7, 2.4], align=['l', 'r', 'r', 'r', 'r', 'r'],
              note=f'“大间隔”指相邻采集时间间隔超过中位周期 {factor:g} 倍。全部统计使用消息头采集时间，而非 bag 记录时间。')
    doc.section('3.2  RTK 解状态')
    kappa = run.quality_params['float_inflation']
    doc.para(f"RTK 固定解占全部 GNSS 历元的 {fmt(q['fixed_ratio'], 100, 1)}%（门限 ≥ "
             f"{run.quality_params['min_rtk_fixed_ratio'] * 100:g}%）。浮点解的位置协方差乘以 κ = {kappa:g} 后参与拟合，"
             '但不用于验证；无效解被剔除。')
    doc.section('3.3  运动激励')
    doc.para('旋转激励用去除静止零偏后的陀螺角速度的二阶矩矩阵衡量：')
    doc.equation(r'\mathbf{M}_{\omega}=\frac{1}{K}\sum_{k=1}^{K}{\boldsymbol{\omega}_{k}\boldsymbol{\omega}_{k}^{T}},\quad \lambda_{1}\le\lambda_{2}\le\lambda_{3}')
    doc.where([(r'\mathbf{M}_{\omega}', '去零偏角速度的二阶矩矩阵，反映不同旋转方向的激励能量'),
               (r'\boldsymbol{\omega}_{k}', '第 k 个陀螺样本减去起始静止段中值后的角速度，rad/s'),
               (r'K', '样本数（全段或配置的激励窗口内）'),
               (r'\lambda_{1},\ \lambda_{2},\ \lambda_{3}', '矩阵特征值，(rad/s)²；最小特征值反映最弱旋转方向的激励')])
    eig = q['rotation_excitation_eigenvalues']
    threshold = run.quality_params['min_rotation_excitation']
    windows = q.get('excitation_windows', [])
    weak = sum(w['eigenvalues'][0] < threshold for w in windows)
    doc.para(f"全段特征值为 {eig[0]:.2e}、{eig[1]:.2e}、{eig[2]:.2e} (rad/s)²，最小值"
             f"{'高于' if eig[0] >= threshold else '低于'}门限 {threshold:g}。按 {run.quality_params['excitation_window']:g} s 窗口统计，"
             f"{weak}/{len(windows)} 个窗口的最小特征值低于门限，说明激励主要集中在转弯、起停和颠簸路段；"
             '直线匀速路段对俯仰/横滚相关参数的约束较弱。')
    doc.figure(figures.excitation(windows, threshold),
               f"各 {run.quality_params['excitation_window']:g} s 窗口的旋转激励特征值（对数坐标）")
    doc.section('3.4  质量告警')
    warnings = q.get('warnings') or []
    if warnings:
        doc.bullets(warnings)
    else:
        doc.para('S0 未产生质量告警：无大时间间隔，RTK 固定比例和全段旋转激励满足配置门限。')


def _status_fill(row, column, value):
    return {'候选': 'E2EFDA', '弱解': 'FFF2CC', '观测不足': 'FBE2D5'}.get(str(value))


def chapter_results(doc, run, e):
    sensors = run.calibration['sensors']
    init = run.initialization or {}
    doc.chapter('4  标定结果概览', '4')
    doc.section('4.1  外参与时间偏移')
    rows = []
    for name, s in sensors.items():
        kind = 'LiDAR' if s['kind'] == 'lidar' else _kind(name)
        p, ypr = s['translation_m'], s['display_yaw_pitch_roll_deg']
        rows.append([name, kind, fmt(p[0], 1, 3), fmt(p[1], 1, 3), fmt(p[2], 1, 3),
                     fmt(ypr[0], 1, 2), fmt(ypr[1], 1, 2), fmt(ypr[2], 1, 2), fmt(s['time_offset_s'], 1000, 2)])
    doc.table('各传感器相对 IMU 的外参与时间偏移（传感器系 → IMU 系）',
              ['传感器', '类型', 'x (m)', 'y (m)', 'z (m)', '航向 (°)', '俯仰 (°)', '横滚 (°)', 'Δt (ms)'], rows,
              [3.3, 1.7, 1.45, 1.45, 1.45, 1.7, 1.7, 1.7, 1.75], align=['l', 'c'] + ['r'] * 7,
              note='平移为传感器原点在 IMU 系中的坐标；航向/俯仰/横滚为 ZYX 欧拉角（R = Rz·Ry·Rx），仅用于显示，'
                   '不是协方差的旋转坐标；完整四元数见 calibration.json。尺度字段固定为 1.0（scale_estimated = false）。')
    doc.section('4.2  不确定度与质量状态')
    rows = []
    for name, s in sensors.items():
        std = s['std']
        weak = '，'.join(PARAMETER_ZH[k] for k in s.get('weak_parameter_indices', [])) or '—'
        method = INIT_ZH.get((init.get(name) or {}).get('method'), (init.get(name) or {}).get('method', '—'))
        rows.append([name, fmt(max(std[:3]), 180 / np.pi, 3), fmt(max(std[3:6]), 100, 2), fmt(std[6], 1000, 2),
                     str(s.get('observations', '—')), weak, method, STATUS_ZH.get(s['status'], s['status'])])
    t = run.targets
    doc.table('局部条件标准差、弱参数与质量状态',
              ['传感器', 'σθ (°)', 'σp (cm)', 'σΔt (ms)', '观测数', '弱参数', '初始化', '状态'], rows,
              [3.2, 1.5, 1.5, 1.6, 1.6, 3.2, 2.1, 1.7], align=['l', 'r', 'r', 'r', 'r', 'l', 'c', 'c'],
              fills=lambda r, c, v: _status_fill(r, c, v) if c == 7 else None,
              note=f"σθ、σp 取三个分量中的最大值。标准差来自右扰动局部坐标下的 7×7 条件协方差（条件于固定面元地图和零偏先验），"
                   f"不是绝对精度；“弱参数”指标准差超过示例目标（{t['rot_deg']:g}°、{t['pos_m'] * 100:g} cm、"
                   f"{t['dt_s'] * 1000:g} ms）的分量。")
    doc.section('4.3  GNSS 杆臂、时间偏移与 IMU 零偏')
    g = run.calibration['gnss']
    std = np.sqrt(np.maximum(np.diag(np.asarray(g['covariance_4x4'], float)), 0.0))
    prefit = init.get('kinematic_prefit') or {}
    bias = run.calibration.get('imu_bias', {})
    rows = [[f'杆臂 {axis}', f"{g['lever_arm_m'][k]:.3f} m", f'{std[k] * 100:.2f} cm',
             f"预拟合 {prefit['lever_m'][k]:.3f} m" if prefit.get('lever_m') else '—'] for k, axis in enumerate('xyz')]
    rows.append(['时间偏移 Δt_G', f"{g['time_offset_s'] * 1000:.2f} ms", f'{std[3] * 1000:.3f} ms',
                 f"预拟合 {prefit['time_offset_s'] * 1000:.2f} ms" if 'time_offset_s' in prefit else '—'])
    rows.append(['陀螺零偏', ', '.join(f'{v * 1000:.3f}' for v in bias.get('gyro_rad_s', [])) + ' mrad/s', '—', '常值零偏模型'])
    rows.append(['加速度计零偏', ', '.join(f'{v:.4f}' for v in bias.get('accel_m_s2', [])) + ' m/s²', '—', '常值零偏模型'])
    doc.table('GNSS 与 IMU 辅助参数', ['参数', '估计值', '标准差', '说明'], rows, [3.6, 5.0, 2.6, 5.2],
              align=['l', 'r', 'r', 'l'],
              note='单天线 GNSS 不定义姿态（rotation = null）。“预拟合”为只用 GNSS/IMU 观测得到的初值，联合平差后进一步修正。')


def chapter_validation(doc, run, e, figures):
    v, th = run.validation, run.thresholds
    doc.chapter('5  留出观测与两两验证结果', '5')
    # ---------------------------------------------------------------- 5.1
    doc.section('5.1  GNSS–IMU 留出路线复现')
    gnss = v['gnss_imu']
    stats = gnss['position_m']
    axis = gnss.get('axis_rmse_m') or [None, None, None]
    doc.table('留出 RTK 固定解历元的天线位置预测误差',
              ['历元数', 'RMSE (cm)', '中位数 (cm)', 'P95 (cm)', 'E / N / U RMSE (cm)', '判定'],
              [[str(stats.get('count', 0)), _cm(stats.get('rmse')), _cm(stats.get('median')), _cm(stats.get('p95')),
                ' / '.join(_cm(a) for a in axis), e['gnss']]],
              [1.8, 2.4, 2.4, 2.4, 4.6, 2.2], align=['c'] * 6, judge_col=5)
    doc.figure(figures.route(run.trajectory, gnss, run.calibration['gnss']['lever_arm_m']),
               '估计 IMU 轨迹与留出 RTK 固定解（颜色表示三维预测误差）')
    doc.figure(figures.gnss_residuals(gnss, th['gnss_holdout_rmse_m']), '留出 GNSS 历元的 ENU 分量残差与三维误差')
    if all(a is not None for a in axis):
        largest = ('东向', '北向', '天向')[int(np.argmax(axis))]
        text = (f"三维 RMSE 为 {_cm(stats.get('rmse'))} cm（门限 {th['gnss_holdout_rmse_m'] * 100:.1f} cm），判定为“{e['gnss']}”；"
                f"三个分量中{largest}最大")
        text += '，与 RTK 高程噪声通常大于平面噪声相符。' if largest == '天向' else '。'
        text += ('误差中包含 RTK 观测噪声。判读图 5-2 时：若残差随时间无明显系统漂移，则支持轨迹、杆臂与 GNSS 时间偏移在本记录内自洽；'
                 '与车速相关的趋势提示 GNSS 时间偏移误差，与航向/转弯相关的趋势提示杆臂误差。')
        doc.para(text)
    # ---------------------------------------------------------------- 5.2
    doc.section('5.2  相机留出重投影')
    rep = v.get('camera_reprojection_px', {})
    rows = []
    for name in e['cameras']:
        x = rep.get(name, {})
        tracks = f"{x.get('triangulated_tracks', '—')}/{x.get('candidate_tracks', '—')}"
        rows.append([name, _kind(name), str(x.get('count', 0)), fmt(x.get('median'), 1, 2), fmt(x.get('rmse'), 1, 2),
                     fmt(x.get('p95'), 1, 2), tracks, e['reprojection'][name]])
    doc.table('留出图像的预测像素误差', ['相机', '类型', '样本数', '中位数 (px)', 'RMSE (px)', 'P95 (px)', '有效/候选轨迹', '判定'],
              rows, [3.2, 1.7, 1.5, 1.9, 1.9, 1.9, 2.3, 1.9], align=['l', 'c', 'r', 'r', 'r', 'r', 'c', 'c'], judge_col=7,
              note='有效轨迹指通过深度/距离检查并参与预测的轨迹；候选轨迹为按长度排序的前 150 条。')
    doc.figure(figures.camera_reprojection(rep, th['camera_holdout_rmse_px']), '各相机留出重投影误差（柱色按 RMSE 判定）')
    pinhole = [rep[n]['median'] for n in e['cameras'] if not n.startswith('fisheye') and rep.get(n, {}).get('median')]
    fisheye = [rep[n]['median'] for n in e['cameras'] if n.startswith('fisheye') and rep.get(n, {}).get('median')]
    sigma = float(((run.config or {}).get('noise') or {}).get('pixel_sigma', 0.8))
    medians = {n: rep[n]['median'] for n in e['cameras'] if rep.get(n, {}).get('median') is not None}
    elevated = [n for n, m in medians.items() if m > 1.5 * sigma]
    ratios = [rep[n]['rmse'] / rep[n]['median'] for n in medians if rep[n].get('rmse') and rep[n]['median'] > 0]
    text = (f"针孔相机中位数 {span(pinhole)} px，鱼眼相机中位数 {span(fisheye)} px；"
            f"{sum(j == PASS for j in e['reprojection'].values())}/{len(e['cameras'])} 台满足 RMSE 门限。")
    if ratios and min(ratios) > 1.5:
        text += f"各相机 RMSE 为中位数的 {span(ratios, 1, 1)} 倍，提示长尾；短轨迹三角化、KLT 漂移、轨迹或外参误差均可能贡献。"
    text += (f"配置的单轴跟踪噪声为 {sigma:g} px，{len(elevated)}/{len(medians)} 台相机的中位数超过其 1.5 倍。"
             '这里比较的是二维误差模，且包含三角化和轨迹误差；1.5 倍仅为经验关注线，不是正式验收门限，'
             '不能单凭该比较确认或排除外参、时差的系统误差。')
    doc.para(text)
    # ---------------------------------------------------------------- 5.3
    doc.section('5.3  Camera–LiDAR 路标–平面一致性')
    cross = v.get('camera_lidar', {})
    rows = []
    for name in e['cameras']:
        x = cross.get(name, {})
        s = x.get('landmark_to_plane_m') or {}
        rows.append([name, str(x.get('candidates', '—')), str(s.get('count', 0)), fmt(x.get('matched_fraction'), 100, 0) + '%',
                     _cm(s.get('median')), _cm(s.get('rmse')), _cm(s.get('p95')), e['camera_lidar'][name]])
    doc.table('留出视觉路标到 LiDAR 面元的距离', ['相机', '留出路标', '匹配数', '匹配比例', '中位数 (cm)', 'RMSE (cm)', 'P95 (cm)', '判定'],
              rows, [3.2, 1.7, 1.5, 1.7, 2.0, 2.0, 2.0, 1.9], align=['l', 'r', 'r', 'r', 'r', 'r', 'r', 'c'], judge_col=7,
              note='关联门限 0.8 m；距离同时受路标三角化深度误差和面元关联影响，是条件诊断，不是外参真值误差。')
    medians = [(cross.get(n, {}).get('landmark_to_plane_m') or {}).get('median') for n in e['cameras']]
    medians = [m for m in medians if m is not None]
    fractions = [cross.get(n, {}).get('matched_fraction') for n in e['cameras'] if cross.get(n, {}).get('matched_fraction') is not None]
    text = f"路标到面元距离的中位数为 {span(medians, 100)} cm，匹配比例为 {span(fractions, 100, 0)}%。"
    if medians and min(medians) > 0.1:
        text += ('距离普遍超过 10 cm，应检查路标三角化视差与深度不确定度、非平面结构的错误关联、外参以及轨迹。'
                 '仅由本项统计量无法确定主因，也不能单独量化相机外参误差，需结合 5.2 节与独立基准判断。')
    else:
        text += '该项受路标三角化误差和面元关联共同影响，应与 5.2 节结合判读。'
    doc.para(text)
    # ---------------------------------------------------------------- 5.4
    doc.section('5.4  LiDAR–IMU 地图一致性')
    lm = v.get('lidar_imu_map_m', {})
    rows = []
    for name in e['lidars']:
        x = lm.get(name, {})
        rows.append([name, str(x.get('heldout_scans', '—')), str(x.get('count', 0)), fmt(x.get('matched_fraction'), 100, 1) + '%',
                     _cm(x.get('median')), _cm(x.get('rmse')), _cm(x.get('p95')), e['lidar_map'][name]])
    doc.table('留出扫描到训练面元地图的点面距离', ['LiDAR', '留出扫描', '点数', '匹配比例', '中位数 (cm)', 'RMSE (cm)', 'P95 (cm)', '判定'],
              rows, [3.2, 1.7, 1.6, 1.7, 2.0, 2.0, 2.0, 1.9], align=['l', 'r', 'r', 'r', 'r', 'r', 'r', 'c'], judge_col=7,
              note='关联门限 0.5 m；每帧留出扫描最多 500 点。')
    doc.figure(figures.lidar_map(lm, th['lidar_imu_rmse_m']), '各 LiDAR 留出扫描的点面距离统计')
    present = [n for n in e['lidars'] if lm.get(n, {}).get('rmse') is not None]
    text = (f"中位数为 {span([lm[n]['median'] for n in present], 100)} cm，P95 为 "
            f"{span([lm[n]['p95'] for n in present], 100)} cm，RMSE 为 {span([lm[n]['rmse'] for n in present], 100)} cm。")
    if present and all(lm[n]['p95'] < lm[n]['rmse'] for n in present):
        text += ('各 LiDAR 的 P95 均小于 RMSE，说明长尾明显影响平方误差统计。面元边缘、建筑转角、'
                 '错误关联、测距噪声或轨迹误差均可能贡献，单凭分位数不能确定各因素的贡献。')
    if present and max(lm[n]['median'] for n in present) < 0.01 and max(lm[n]['p95'] for n in present) <= th['lidar_imu_rmse_m']:
        text += '本次中位数和 P95 较低，但平面退化或关联筛选仍可能掩盖部分参数误差，不能据此认定外参通过。'
    else:
        text += '若中位数或 P95 同步偏大，应优先检查对应 LiDAR 的外参、时间偏移和逐点时间戳。'
    doc.para(text)
    # ---------------------------------------------------------------- 5.5
    doc.section('5.5  LiDAR–LiDAR 重叠一致性')
    ll = v.get('lidar_lidar', {})
    rows = []
    for key, x in ll.items():
        a, b = key.split('__')
        rows.append([f'{a} – {b}', str(x.get('count', 0)), _cm(x.get('median')), _cm(x.get('rmse')), _cm(x.get('p95')),
                     e['lidar_pairs'][key]])
    doc.table('LiDAR 两两重叠区域的点到局部平面距离', ['LiDAR 对', '点数', '中位数 (cm)', 'RMSE (cm)', 'P95 (cm)', '判定'], rows,
              [5.6, 1.8, 2.2, 2.2, 2.2, 2.0], align=['l', 'r', 'r', 'r', 'r', 'c'], judge_col=5,
              note='“无数据”表示两台 LiDAR 的留出扫描在 0.7 m 近邻门限内没有可用重叠，不视为通过。')
    doc.figure(figures.lidar_pairs(ll, e['lidars'], th['lidar_lidar_rmse_m']), 'LiDAR 两两重叠点面 RMSE（cm）')
    empty = [k.replace('__', ' – ') for k, x in ll.items() if x.get('rmse') is None]
    measured = [x for x in ll.values() if x.get('rmse') is not None]
    doc.para(f"{len(measured)}/{len(ll)} 对 LiDAR 存在重叠，中位数 {span([x['median'] for x in measured], 100)} cm，"
             f"RMSE {span([x['rmse'] for x in measured], 100)} cm"
             + ('；中位数明显小于 RMSE，同样表现为最近邻关联的长尾分布。' if measured and
                all(x['median'] < 0.5 * x['rmse'] for x in measured) else '。')
             + (f"无重叠的组合：{'、'.join(empty)}。" if empty else ''))
    # ---------------------------------------------------------------- 5.6
    doc.section('5.6  Camera–Camera 对极一致性')
    cc = v.get('camera_camera', {})
    counts = Counter(x.get('status', 'measured') for x in cc.values())
    doc.table('相机对的评估状态', ['状态', '相机对数', '含义'],
              [[k, str(c), PAIR_STATUS_ZH.get(k, k)] for k, c in counts.most_common()], [5.2, 2.0, 9.2], align=['l', 'r', 'l'])
    if e['camera_pairs']:
        rows = [[k.replace('__', ' – '), str(cc[k]['count']), fmt(cc[k]['median'], 1000, 2), fmt(cc[k]['rmse'], 1000, 2),
                 fmt(cc[k]['p95'], 1000, 2)] for k in e['camera_pairs']]
        doc.table('可评估相机对的 Sampson 距离代理', ['相机对', '内点数', '中位数 (mrad)', 'RMSE (mrad)', 'P95 (mrad)'], rows,
                  [6.4, 1.8, 2.6, 2.6, 2.6], align=['l', 'r', 'r', 'r', 'r'])
    doc.figure(figures.camera_pairs(cc, e['cameras']), '相机两两对极一致性（数字为 Sampson 代理中位数，mrad）', 14.0)
    doc.para(f"仅 {len(e['camera_pairs'])}/{len(cc)} 对相机在所选留出时刻有足够共视匹配"
             + (f"（{'、'.join(k.replace('__', ' – ') for k in e['camera_pairs'])}）" if e['camera_pairs'] else '')
             + '。Sampson 代理近似为射线角误差，1 mrad 约对应焦距 f（像素）的 f/1000 个像素。'
             '该项目前只作诊断：共视覆盖不足，且不同相机的采样时刻存在相位差。')
    # ---------------------------------------------------------------- 5.7
    doc.section('5.7  IMU 模拟失锁')
    outage = v.get('imu_outage', {})
    stats = outage.get('position_error_m') or {}
    doc.table('无 GNSS 更新的 IMU 纯惯性推算误差', ['失锁时长 (s)', '比较历元数', 'RMSE (cm)', '中位数 (cm)', 'P95 (cm)', '判定'],
              [[fmt(outage.get('duration_s'), 1, 1), str(stats.get('count', 0)), _cm(stats.get('rmse')),
                _cm(stats.get('median')), _cm(stats.get('p95')), DIAG]], [2.6, 2.4, 2.6, 2.6, 2.6, 2.0], align=['c'] * 6,
              judge_col=5)
    doc.para('推算使用平差估计的零偏和失锁起点的估计状态，误差随时间增长主要反映零偏与姿态误差。由于初始状态来自同一记录，'
             '该结果只用于发现明显的零偏、杆臂或时间偏移错误，不代表导航系统的失锁性能。')
    # ---------------------------------------------------------------- 5.8
    doc.section('5.8  拟合残差统计诊断')
    groups = v.get('fitting_residual_diagnostics', {})
    rows = []
    for name, x in groups.items():
        flagged = name in e['flagged']
        rows.append([name, _group_zh(name, run), str(x['count']), fmt(x['whitened_rmse'], 1, 3),
                     fmt(x['fraction_abs_over_3_29'], 100, 2), WATCH if flagged else OK])
    doc.table('各观测组的白化残差统计（拟合数据，最终线性化点）', ['观测组', '含义', '分量数', 'RMS_w', '超限比例 (%)', '诊断'], rows,
              [3.4, 4.2, 1.8, 1.8, 2.4, 1.8], align=['l', 'l', 'r', 'r', 'r', 'c'], judge_col=5,
              note=f"关注线：RMS_w > {th['residual_whitened_rms_flag']:g} 或超限比例 > {th['residual_outlier_fraction_flag'] * 100:g}%。"
                   '本统计不是严格的 Baarda w 检验。')
    doc.figure(figures.residuals(groups, th['residual_whitened_rms_flag'], th['residual_outlier_fraction_flag']),
               '各观测组白化残差 RMS 与 |r̄|>3.29 的比例')
    low = [k for k, x in groups.items() if x['whitened_rmse'] < 0.7]
    camera_flags = [k for k in e['flagged'] if run.calibration['sensors'].get(k, {}).get('kind') == 'camera']
    text = f"{len(e['flagged'])}/{len(groups)} 组超过关注线"
    text += f"，其中相机组 {len(camera_flags)} 个。" if e['flagged'] else '。'
    if e['flagged']:
        text += '超过关注线说明对应观测的噪声被低估，或仍存在未剔除的错误跟踪/关联。'
    if low:
        text += f"{'、'.join(low)} 的 RMS_w 小于 0.7，说明配置的噪声偏保守。"
    doc.para(text)


def _group_zh(name, run):
    fixed = {'imu_gyro': 'IMU 陀螺角速度', 'imu_accel': 'IMU 比力', 'gnss_position': 'GNSS 天线位置',
             'gnss_velocity': 'GNSS 速度', 'camera_lidar_planes': '视觉路标–LiDAR 面元'}
    if name in fixed:
        return fixed[name]
    sensor = run.calibration['sensors'].get(name)
    if sensor:
        return '点到面元（训练扫描）' if sensor['kind'] == 'lidar' else ('单位球切平面残差' if name.startswith('fisheye') else '像素重投影')
    return '—'


TEST_ZH = {
    'test_pointcloud_padding_endian_and_times': 'PointCloud2 行填充、大小端与逐点时间解码',
    'test_missing_point_time_fails_explicitly': '缺少逐点时间字段时明确报错',
    'test_invalid_zero_stamp_is_not_replaced_by_record_time': '零采集时间戳不被 bag 记录时间替代',
    'test_raw_image_row_padding': '原始图像行填充解码',
    'test_epoch_quantization_does_not_drop_every_other_5hz_scan': '纳秒时间量化下 5 Hz 关键帧不被隔帧丢弃',
    'test_unknown_parameter_is_not_silently_ignored': '未知参数名报错，不被静默忽略',
    'test_invalid_noise_is_rejected': '非法噪声参数报错',
    'test_cli_never_overwrites_existing_results': '命令行不覆盖已有标定结果',
    'test_demo_configuration_loads': '示例参数文件可加载',
    'test_exp_log_roundtrip_including_near_pi': 'SO(3) 指数/对数映射往返（含接近 π）',
    'test_right_jacobian_definitions': 'SO(3) 右雅可比及其逆',
    'test_quaternion_and_ypr': '四元数与欧拉角转换',
    'test_spline_rotation_jacobians_match_finite_differences': 'B 样条旋转控制点雅可比与数值差分一致',
    'test_spline_derivatives_match_finite_differences': 'B 样条角速度、速度、加速度与数值差分一致',
    'test_rate_jacobian_fd_consistent_with_rotation_jacobian': '角速度控制点雅可比数值有效',
    'test_spline_fit_reproduces_smooth_motion': '样条拟合复现平滑运动',
    'test_camera_models_roundtrip': '针孔/鱼眼投影–反投影往返（含大于 180° 视场）',
    'test_sphere_residual_small_angle': '单位球切平面残差的小角度一致性',
    'test_enu_roundtrip': 'WGS-84 与局部 ENU 坐标往返',
    'test_all_factor_jacobians_match_finite_differences': '全部观测因子雅可比与数值差分一致',
    'test_schur_matches_full_damped_normal_equations': 'Schur 消元与完整阻尼法方程解一致',
    'test_antipodal_fisheye_is_not_zero_residual': '鱼眼反向射线被拒绝而非产生零残差',
    'test_known_geometry_recovers_camera_lidar_pose_and_time': '已知几何下恢复相机、鱼眼、LiDAR 外参与时间偏移',
    'test_omml_constructs_are_native_word_math': '公式转换生成原生 Word 公式结构',
    'test_omml_rejects_unsupported_input': '不支持的公式写法明确报错',
    'test_word_report_from_minimal_results': '由最小结果目录生成 Word 验证报告',
    'test_word_report_includes_truth_only_when_present': '仅在提供真值评估时生成真值对比章节',
    'test_word_report_never_overwrites_existing_file': '报告重生成必须显式允许覆盖',
    'test_word_report_requires_calibration_results': '缺少必需结果文件时明确报错',
    'test_read_junit_counts_nested_cases_once': '嵌套测试套件中的用例不重复统计',
    'test_report_judgements_preserve_missing_coverage': '未评估设备或设备对不被算作全部满足',
    'test_cli_word_report_output_stage': '命令行自动生成、关闭输出及报告失败传播',
    'test_invalid_report_limits_are_rejected': '非法报告门限不被接受',
    'test_word_report_output_requires_boolean': 'Word 输出开关必须为布尔值',
}
OUTCOME_ZH = {'passed': PASSED, 'failed': FAILED, 'error': '错误', 'skipped': '跳过'}


def chapter_truth(doc, run, e, figures):
    doc.chapter('6  合成数据真值对比（仅仿真）', '6')
    if not run.truth:
        doc.para('结果目录中没有 truth_evaluation.json。真实数据通常没有外参真值，应通过靶场/全站仪测量、重复采集和独立路线交叉验证'
                 '评估精度；本章不作判定。')
        return
    sensors = run.calibration['sensors']
    truth = run.truth['sensors']
    limits = dict(rotation_deg=run.targets['rot_deg'], translation_m=run.targets['pos_m'],
                  time_ms=run.targets['dt_s'] * 1000, lever_m=run.targets['lever_m'])
    doc.para('真值来自仿真生成器记录的 truth.yaml，只在标定完成后由 tools/evaluate_truth.py 读取并比较；标定程序不使用真值。'
             '本章只说明算法在该仿真场景中的表现，不能外推为实车精度。')
    rows = []
    for name, s in sensors.items():
        t = truth.get(name)
        if t is None:
            continue
        kind = 'LiDAR' if s['kind'] == 'lidar' else _kind(name)
        rows.append([name, kind, fmt(t['rotation_error_deg'], 1, 3), fmt(t['translation_error_m'], 100, 2),
                     fmt(abs(t['time_error_ms']), 1, 2), fmt(t.get('local_conditional_nees'), 1, 1),
                     STATUS_ZH.get(s['status'], s['status']), PASS if e['truth']['meets'][name] else FAIL])
    g = truth.get('gnss')
    if g is not None:
        rows.append(['gnss（杆臂）', 'GNSS', '不定义', fmt(g['lever_error_m'], 100, 2), fmt(abs(g['time_error_ms']), 1, 2), '—',
                     STATUS_ZH.get(run.calibration['gnss'].get('status'), '—'), PASS if e['truth']['gnss_ok'] else FAIL])
    doc.table('标定结果与仿真真值的误差', ['设备', '类型', 'e_θ (°)', 'e_p (cm)', '|e_t| (ms)', 'NEES', '状态', '示例门限'], rows,
              [3.3, 1.7, 1.7, 1.8, 1.8, 1.7, 1.6, 1.9], align=['l', 'c', 'r', 'r', 'r', 'r', 'c', 'c'], judge_col=7,
              fills=lambda r, c, v: ('FFF2CC' if c == 5 and v not in ('—',) and float(v) > CHI2_7_95 else None),
              note=f"示例门限：旋转 {limits['rotation_deg']:g}°、平移 {limits['translation_m'] * 100:g} cm、时间偏移 "
                   f"{limits['time_ms']:g} ms 同时满足；GNSS 杆臂 {limits['lever_m'] * 100:g} cm、时间偏移 {limits['time_ms']:g} ms。"
                   f"NEES 底色为黄表示超过 χ²(7) 的 95% 分位 {CHI2_7_95:.2f}。"
                   '本报告按运行配置的 validation.targets 重新判定，不直接沿用真值评估文件中的历史判定标志。')
    doc.figure(figures.truth(run.truth, limits), '各设备真值误差（对数坐标；虚线为示例门限）')
    t = e['truth']
    nc, nl = len(e['cameras']), len(e['lidars'])
    cams = [truth[n] for n in e['cameras'] if n in truth]
    text = f"LiDAR {t['lidar_ok']}/{nl} 台、相机 {t['camera_ok']}/{nc} 台满足全部示例门限。"
    if cams:
        text += (f"相机旋转误差 {span([c['rotation_error_deg'] for c in cams], 1, 2)}°、平移误差 "
                 f"{span([c['translation_error_m'] for c in cams], 100, 1)} cm、时间偏移误差 "
                 f"{span([abs(c['time_error_ms']) for c in cams], 1, 1)} ms。")
    candidates = [n for n, s in sensors.items() if s['status'] == 'candidate' and n in t['meets']]
    weak = [n for n, s in sensors.items() if s['status'] != 'candidate' and n in t['meets']]
    text += (f"质量状态与真值的一致性：候选设备 {sum(t['meets'][n] for n in candidates)}/{len(candidates)} 台满足门限，"
             f"弱解/观测不足设备 {sum(t['meets'][n] for n in weak)}/{len(weak)} 台满足门限。")
    doc.para(text)
    nees = [truth[n].get('local_conditional_nees') for n in sensors if n in truth and truth[n].get('local_conditional_nees') is not None]
    if nees:
        doc.para(f"NEES 范围为 {span(nees, 1, 1)}，{len(t['nees_over'])}/{len(nees)} 台超过 {CHI2_7_95:.2f}。"
                 '若协方差真实，约 5% 的设备会超过该分位；实际比例远高于 5% 时，说明输出的局部条件协方差偏乐观。'
                 '原因包括：协方差条件于固定面元地图与零偏先验、未建模的关联误差与模型误差、鲁棒权线性化等。'
                 '因此 calibration.json 中的标准差只能用于相对比较，不能作为精度承诺。')


def chapter_solver(doc, run, e, figures):
    doc.chapter('7  求解过程与可观性诊断', '7')
    doc.section('7.1  分阶段 LM 迭代')
    history = (run.solver or {}).get('history', [])
    prefit = ((run.initialization or {}).get('kinematic_prefit') or {}).get('history', [])
    rows = []

    def stage_row(name, items):
        accepted = [h for h in items if h.get('accepted')]
        outer = len({h.get('outer', 0) for h in items})
        last = accepted[-1]['trial_cost'] if accepted else None
        return [name, str(outer), str(len(items)), str(len(accepted)), fmt(items[0]['cost'], 1, 1), fmt(last, 1, 1),
                fmt(sum(h.get('duration_s', 0.0) for h in items), 1, 1)]
    if prefit:
        rows.append(stage_row('预拟合：仅 GNSS/IMU', prefit))
    order = []
    for h in history:
        if h.get('stage') not in order:
            order.append(h.get('stage'))
    for stage in order:
        rows.append(stage_row(stage, [h for h in history if h.get('stage') == stage]))
    if rows:
        doc.table('各求解阶段的迭代统计', ['阶段', '外循环', 'LM 迭代', '接受步', '初始目标', '最终目标', '耗时 (s)'], rows,
                  [4.4, 1.5, 1.7, 1.7, 2.5, 2.5, 2.0], align=['l', 'r', 'r', 'r', 'r', 'r', 'r'],
                  note='每次外循环都会重建面元地图与关联，并可能更新方差分量，目标函数定义随之改变；不同外循环的目标值不能直接比较。')
    rejected = [h for h in history if not h.get('accepted')]
    doc.figure(figures.solver(history, prefit), '接受的 LM 步与鲁棒目标函数')
    tail = []
    for stage in order:
        accepted = [h for h in history if h.get('stage') == stage and h.get('accepted') and h.get('cost')]
        if accepted:
            last = accepted[-1]
            tail.append(100.0 * (last['cost'] - last['trial_cost']) / last['cost'])
    doc.para(f"共 {len(history)} 次 LM 迭代，其中 {len(history) - len(rejected)} 次接受、{len(rejected)} 次未能找到下降步。"
             'LM 只接受使鲁棒目标下降的步长，因此同一外循环内目标单调下降；'
             + (f"各阶段最后一个接受步的相对下降量为 {span(tail, 1, 3)}%。" if tail else '')
             + '达到迭代上限而非收敛判据时，结果仍需结合验证指标判断。')
    doc.section('7.2  方差分量估计')
    vce = (run.solver or {}).get('variance_components', {})
    if vce:
        status = {'robust_approximation': '鲁棒近似估计', 'skipped_low_redundancy': '冗余不足，未更新'}
        rows = [[name, status.get(x.get('status'), x.get('status', '—')), fmt(x.get('variance'), 1, 3),
                 fmt(x.get('redundancy'), 1, 0)] for name, x in vce.items()]
        doc.table('最终阶段的方差分量（相对于配置噪声的方差因子）', ['观测组', '状态', '方差因子', '有效冗余数'], rows,
                  [4.4, 4.6, 3.2, 3.2], align=['l', 'c', 'r', 'r'],
                  note='方差因子 = 组内残差能量 / 有效冗余数，限制在 [0.25, 4]；冗余数用随机迹探针估计。鲁棒权与重关联使其只是近似值，'
                       '不是严格的 Helmert 方差分量估计。')
    else:
        doc.para('本次运行未记录方差分量估计结果。')
    doc.section('7.3  可观性')
    obs = run.calibration.get('observability', {})
    eigenvalues = obs.get('scaled_information_eigenvalues') or []
    if eigenvalues:
        values = np.sort(np.asarray(eigenvalues, float))
        weak = int(np.sum(values < 1.0))
        doc.para(f"按 2.3.11 节的定义，{len(values)} 个主参数方向中有 {weak} 个方向的 λ < 1，最小 λ = {values[0]:.3f}，"
                 f"对应仅由数据决定的标准差约为目标精度的 {1 / np.sqrt(values[0]):.1f} 倍。这些方向依靠外参先验约束；"
                 '它们越多，结果对 CAD 先验越敏感。')
        doc.figure(figures.observability(eigenvalues), '尺度化数据信息矩阵的特征值（升序）')
        vectors = np.asarray(obs.get('weak_eigenvectors') or [], float)
        if vectors.ndim == 2 and vectors.shape[0] == len(values):
            names = []
            for name in run.calibration['sensors']:
                names += [f'{name}.{p}' for p in PARAMETER_ZH]
            names += ['GNSS.杆臂x', 'GNSS.杆臂y', 'GNSS.杆臂z', 'GNSS.Δt']
            rows = []
            for k in range(min(5, vectors.shape[1])):
                weights = vectors[:, k] ** 2
                top = np.argsort(weights)[::-1][:3]
                rows.append([str(k + 1), f'{values[k]:.3f}', '；'.join(f'{names[i]}（{weights[i] * 100:.0f}%）' for i in top)])
            doc.table('最弱的若干方向及其主要参数分量', ['序号', 'λ', '主要参数（特征向量能量占比）'], rows, [1.4, 2.2, 12.8],
                      align=['c', 'r', 'l'],
                      note='特征向量在尺度化坐标中计算；占比为该参数分量平方占特征向量总能量的比例。')
    else:
        doc.para('calibration.json 中没有可观性特征值。')


def chapter_tests(doc, run, e):
    doc.chapter('8  软件测试', '8')
    if not run.tests:
        doc.para('结果目录未附带测试记录。可运行 python -m pytest --junitxml=<结果目录>/tests.xml 后重新生成报告。')
        return
    cases = run.tests['cases']
    passed = sum(c['outcome'] == 'passed' for c in cases)
    doc.para(f"测试记录 tests.xml（{run.tests.get('timestamp') or '时间未知'}）共 {len(cases)} 项，{passed} 项通过。"
             '项目测试围绕坐标与旋转、连续时间样条、镜头模型、ROS 解码、参数校验、因子雅可比、'
             'Schur 消元、已知几何恢复及 Word 报告输出展开；本次实际执行的用例以表中记录为准。'
             '测试记录不能代替实车精度验证。')
    rows = [[str(k + 1), c['name'], TEST_ZH.get(c['name'].split('[', 1)[0], c['module']),
             OUTCOME_ZH.get(c['outcome'], c['outcome'])]
            for k, c in enumerate(cases)]
    doc.table('测试用例与结果', ['序号', '测试名称', '测试内容', '结果'], rows, [1.0, 7.0, 6.6, 1.6],
              align=['c', 'l', 'l', 'c'], judge_col=3, font=8)


def chapter_conclusion(doc, run, e):
    doc.chapter('9  结论与改进建议', '9')
    doc.section('9.1  结论')
    v, status = run.validation, e['status']
    items = [f"GNSS–IMU：留出 RTK 历元预测 RMSE 为 {_cm(v['gnss_imu']['position_m'].get('rmse'))} cm，判定“{e['gnss']}”。"]
    lidar_text = f"LiDAR：{sum(run.calibration['sensors'][n]['status'] == 'candidate' for n in e['lidars'])}/{len(e['lidars'])} 台为候选状态"
    if e['truth']:
        lidar_text += f"，仿真真值 {e['truth']['lidar_ok']}/{len(e['lidars'])} 台满足示例门限"
    items.append(lidar_text + '；地图与重叠一致性的中位数较小，RMSE 受关联长尾影响。')
    camera_text = (f"相机：{sum(run.calibration['sensors'][n]['status'] == 'candidate' for n in e['cameras'])}/{len(e['cameras'])} 台为候选状态，"
                   f"{sum(j == PASS for j in e['reprojection'].values())}/{len(e['cameras'])} 台满足留出重投影门限")
    if e['truth']:
        camera_text += f"，仿真真值 {e['truth']['camera_ok']}/{len(e['cameras'])} 台满足示例门限"
    items.append(camera_text + '。')
    if e['truth'] and e['truth']['nees_over']:
        items.append('输出协方差偏乐观，只能用于设备间的相对比较。')
    items.append(f"综合判定：结果为候选（candidate {status.get('candidate', 0)} 台、weak {status.get('weak', 0)} 台），"
                 '不能直接用于生产；任何设备在写入生产配置前都必须通过独立实车验证。')
    doc.bullets(items)
    doc.section('9.2  改进建议')
    advice = []
    if aggregate(e['reprojection'].values()) != PASS:
        advice.append('相机：用描述子与几何一致性构建更长的特征轨迹，减少逐帧 KLT 漂移；加入相邻相机/鱼眼之间的共享路标约束；'
                      '在采集中增加转弯、起停和俯仰激励；验证时用更多帧三角化路标。')
    if aggregate(e['camera_lidar'].values()) != PASS:
        advice.append('Camera–LiDAR 验证：增加图像边缘与投影点云的距离变换或互信息检验，仅采用多帧、大视差的可靠路标。')
    if aggregate(e['lidar_map'].values()) != PASS or aggregate(e['lidar_pairs'].values()) != PASS:
        advice.append('LiDAR 验证：在面元/最近邻关联中加入法向一致性和厚度门限，并报告剔除比例，使 RMSE 反映几何误差而非关联误差。')
    if e['truth'] and e['truth']['nees_over']:
        advice.append('不确定度：建模面元地图与关联的相关误差，或用重复采集的离散度、bootstrap 统计校准协方差。')
    advice.append('实车验证：至少 3 次城市与 3 次高速独立采集，统计外参和时间偏移的重复性，并与靶场或全站仪测量的独立基准比较。')
    advice.append('数据采集：每段数据保留约 1 s 起始静止段，覆盖左右转弯、起停、坡道和颠簸；记录可靠的 RTK 状态与逐点时间。')
    doc.bullets(advice)
    doc.section('9.3  使用限制')
    doc.bullets([
        '本报告基于单次记录；留出数据与拟合数据同源，不能证明跨场景稳健性和长期稳定性。',
        '“满足”只表示该验证统计量低于可配置的示例门限，不是产品精度承诺；“无数据”“未评估”不等于通过。',
        '真实数据无真值时，第 6 章不可用，应以重复性和独立基准替代。',
        '所有结果 production_approved = false，必须经过实车验收后才能使用。',
    ])


def appendices(doc, run):
    doc.chapter('附录 A  结果目录文件说明', 'A')
    rows = [
        ['calibration.yaml / .json', '各传感器外参、时间偏移、尺度、7×7 局部协方差、弱参数、状态；GNSS 杆臂/时差；IMU 零偏；可观性'],
        ['validation.json', '本报告第 5 章全部验证指标的原始数值'],
        ['data_quality.json', '采样、RTK 状态、旋转激励与质量告警'],
        ['initialization.json', '各设备初值来源与 GNSS/IMU 预拟合过程'],
        ['solver_diagnostics.json', '每次 LM 迭代记录与方差分量'],
        ['run_configuration.json', '本次运行使用的全部算法参数'],
        ['trajectory.npz / external_covariance.npz', '连续时间轨迹控制点、主参数协方差矩阵'],
        ['report.md、*.png', '简要文字报告与快速查看图'],
        ['多传感器联合标定_验证报告.docx', '本报告；配图保存在 report_figures 目录'],
        ['truth_evaluation.json', '（仅仿真）求解后独立生成的真值误差'],
        ['tests.xml', '（可选）pytest JUnit 测试记录'],
        ['run.log、progress.json', '运行日志与阶段进度'],
    ]
    doc.table('结果目录文件', ['文件', '内容'], rows, [5.4, 11.0], align=['l', 'l'])
    doc.chapter('附录 B  状态码说明', 'B')
    rows = [
        ['candidate', '标定状态', '标准差未超过示例目标且观测充足的候选结果（仍需实车验证）'],
        ['weak', '标定状态', '至少一个分量的局部标准差超过示例目标'],
        ['insufficient_observations', '标定状态', '有效观测少于 30 个'],
        ['measured', '验证状态', '已计算统计量'],
        ['no_data', '验证状态', '没有可用数据（如 LiDAR 无重叠），不视为通过'],
        ['insufficient_feature_overlap', '验证状态', '相机对共视匹配不足 15 对'],
        ['insufficient_front_facing_matches', '验证状态', '可用于本质矩阵检验的前向射线不足'],
        ['robust_approximation', '方差分量', '按鲁棒线性化近似估计'],
        ['skipped_low_redundancy', '方差分量', '有效冗余不足，未更新'],
        ['production_approved = false', '输出标志', '未经生产认证，禁止直接写入生产配置'],
    ]
    doc.table('状态码', ['状态码', '类别', '含义'], rows, [5.6, 2.2, 8.6], align=['l', 'c', 'l'])


def build_document(run, figures):
    e = evaluate(run)
    doc = ReportDocument('车载多传感器联合标定 · 验证报告')
    cover(doc, run, e)
    chapter_summary(doc, run, e)
    chapter_methods(doc, run, e)
    chapter_quality(doc, run, e, figures)
    chapter_results(doc, run, e)
    chapter_validation(doc, run, e, figures)
    chapter_truth(doc, run, e, figures)
    chapter_solver(doc, run, e, figures)
    chapter_tests(doc, run, e)
    chapter_conclusion(doc, run, e)
    appendices(doc, run)
    return doc
